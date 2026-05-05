"""
inference.py — Multi-pass confidence-weighted VQA inference
Usage: python inference.py --test_dir <absolute_path_to_test_dir>
Outputs: submission.csv in the current working directory
"""

import argparse
import os

# Prevent CUDA memory fragmentation on Kaggle GPUs
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import re
import sys
import time
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from collections import defaultdict
from transformers import Qwen2_5_VLForConditionalGeneration, AutoTokenizer, AutoProcessor
from qwen_vl_utils import process_vision_info

# ─────────────────────────── Config ───────────────────────────────────────────

MODEL_PATH        = "./model_cache"         # Downloaded by setup.bash
NUM_PASSES        = 4                       # Number of inference passes per question
MAX_NEW_TOKENS    = 512                     # Sufficient for structured analysis output
TEMPERATURE       = 0.6                     # Diversity for multi-pass voting
TOP_P             = 0.75

# Vision resolution caps — prevents OOM on high-res images
# These MCQ images are text-heavy, so 512×512 to 1280×1280 is more than enough
MIN_PIXELS = 256 * 28 * 28    # ~200K pixels
MAX_PIXELS = 1280 * 28 * 28   # ~1M pixels (~1280×1280 max)

# Voting thresholds — strict to skip uncertain questions
CONFIDENCE_THRESHOLD  = 0.50  # Top option needs >50% of weighted votes
MARGIN_THRESHOLD      = 0.26  # Top-2 gap must be >26% to commit (skips 2-2 and 2-1-1 splits)

# Confidence string → numeric
CONFIDENCE_MAP = {
    "very high": 1.0,
    "high":      0.85,
    "medium":    0.50,
    "low":       0.20,
    "very low":  0.05,
}

VALID_OPTIONS = {1, 2, 3, 4}

# ─────────────────────────── Prompt ───────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are a deep learning expert with deep knowledge of neural network architectures, "
    "optimization, PyTorch APIs, and theoretical ML concepts, along with Image understanding. "
    "You will be shown an image containing a multiple-choice question. "
    "Think carefully and systematically before answering."
)

USER_PROMPT = (
    "Carefully read the question and ALL answer options shown in the image.\n\n"

    "1. Identify the concept being tested "
    "(e.g. architecture differences, parameter/shape math, PyTorch API behavior, "
    "training dynamics, loss functions, gradient flow).\n"

    "2. Judge each option TRUE or FALSE with a concise reason. "
    "CRITICAL RULES:\n"
    "- If math/shapes are required, write the formula and compute explicitly.\n"
    "- If an option says 'X because Y', Y must be true AND cause X.\n"
    "- Check for reversed definitions (e.g. underflow vs overflow, encode vs decode, CBOW vs Skip-Gram).\n"
    "- If you mark MULTIPLE options as True, you must re-evaluate them. Usually, only ONE is the primary intended answer.\n"
    "Do NOT skip any option.\n"


    "3. If any option is composite "
    "('Both A and B', 'I and III only', 'All of the above', 'None of the above', etc.), "
    "treat it as a single candidate. "
    "If Step 2 shows two individual options are TRUE, the 'Both X and Y' option is the correct answer.\n"

    "4. State your final choice and confirm it answers the question.\n\n"

    "ANSWER RULE: Output the POSITION of the correct option — "
    "1st=1, 2nd=2, 3rd=3, 4th=4. "
    "Ignore how options are labeled in the image (A/B/C/D, i/ii/iii/iv, 1/2/3/4). "
    "NEVER output a number that appears inside an option's text. "
    "Example: the 2nd option says 'Fix 3 is best' → ANSWER: 2, not 3.\n\n"

    "Output EXACTLY this structure (do not skip any option):\n"
    "ANALYSIS:\n"
    "- Opt 1: [True/False] - <concise reason>\n"
    "- Opt 2: [True/False] - <concise reason>\n"
    "- Opt 3: [True/False] - <concise reason>\n"
    "- Opt 4: [True/False] - <concise reason>\n"
    "CONFIDENCE: <pick ONE based on your analysis:\n"
    "  VERY HIGH = one option clearly correct, all others clearly wrong\n"
    "  HIGH      = one option most likely correct, one other is somewhat plausible\n"
    "  MEDIUM    = genuinely choosing between two options that both seem valid\n"
    "  LOW       = mostly guessing; question is ambiguous or unfamiliar\n"
    "  VERY LOW  = cannot determine the answer from the image>\n"
    "ANSWER: <1 | 2 | 3 | 4 | 5>\n\n"

    "Use ANSWER: 5 ONLY if after all steps you genuinely cannot decide. "
    "Do not use 5 merely because the question is difficult."
)

# ─────────────────────────── Parsing ──────────────────────────────────────────

def parse_response(text: str):
    """
    Returns (answer: int, confidence: float).
    answer is in {1,2,3,4,5}; on any parse failure returns (5, 0.0).
    """
    text_lower = text.lower()

    # --- Extract ANSWER ---
    answer = None
    m = re.search(r"answer\s*:\s*([1-5])", text_lower)
    if m:
        answer = int(m.group(1))
    else:
        # Fallback: look for standalone digits 1-5 near end of text
        digits = re.findall(r"\b([1-5])\b", text[-120:])
        if digits:
            answer = int(digits[-1])

    if answer is None or answer not in {1, 2, 3, 4, 5}:
        return 5, 0.0

    # --- Extract CONFIDENCE ---
    confidence = 0.5  # default
    for label, score in CONFIDENCE_MAP.items():
        if label in text_lower:
            confidence = score
            break

    return answer, confidence

# ─────────────────────────── Voting logic ─────────────────────────────────────

def aggregate_votes(pass_results: list):
    """
    pass_results: list of (answer: int, confidence: float)
    Returns winning_option: int

    Strategy:
      - If >= half the passes returned 5 (skip) → return 5.
      - Compute weighted vote share per option.
      - If winning share < CONFIDENCE_THRESHOLD → return 5.
      - If margin between top-2 < MARGIN_THRESHOLD → return 5.
      - Otherwise return winning_option.
    """
    vote_weights = defaultdict(float)
    total_weight = 0.0

    num_fives = sum(1 for a, c in pass_results if a == 5)
    if num_fives >= len(pass_results) / 2:
        return 5

    for answer, conf in pass_results:
        if answer in VALID_OPTIONS:
            vote_weights[answer] += conf
            total_weight += conf

    if total_weight == 0.0:
        return 5

    shares = {opt: w / total_weight for opt, w in vote_weights.items()}
    sorted_opts = sorted(shares.items(), key=lambda x: x[1], reverse=True)
    top_opt, top_share = sorted_opts[0]

    if top_share < CONFIDENCE_THRESHOLD:
        return 5

    if len(sorted_opts) >= 2:
        _, second_share = sorted_opts[1]
        if (top_share - second_share) < MARGIN_THRESHOLD:
            return 5

    return top_opt

# ─────────────────────────── Inference helpers ────────────────────────────────

def build_messages(image_path: str):
    """Build the messages list for one inference call with capped resolution."""
    return [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": f"file://{image_path}",
                    "min_pixels": MIN_PIXELS,
                    "max_pixels": MAX_PIXELS,
                },
                {
                    "type": "text",
                    "text": USER_PROMPT,
                },
            ],
        }
    ]

def run_single_pass(model, processor, image_path: str, device: str):
    """Run one forward pass and return raw text."""
    messages = build_messages(image_path)

    text_input = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        chat_template=None,
    )

    image_inputs, video_inputs = process_vision_info(messages)

    inputs = processor(
        text=[text_input],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            do_sample=True,
        )

    trimmed = [
        out[len(inp):]
        for inp, out in zip(inputs.input_ids, output_ids)
    ]
    response = processor.batch_decode(
        trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]

    # Explicit VRAM cleanup to prevent memory accumulation between passes
    del inputs
    del output_ids
    del trimmed
    torch.cuda.empty_cache()

    return response.strip()

# ─────────────────────────── Main ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Deep Learning MCQ Inference")
    parser.add_argument(
        "--test_dir",
        type=str,
        required=True,
        help="Absolute path to the test directory (contains images/, test.csv)",
    )
    args = parser.parse_args()

    test_dir = args.test_dir.rstrip("/")
    test_csv  = os.path.join(test_dir, "test.csv")
    image_dir = os.path.join(test_dir, "images")
    if not os.path.isdir(image_dir):
        # Fallback to 'image' as mentioned in line 63 of the README
        image_dir = os.path.join(test_dir, "image")
        
    # Validate paths
    if not os.path.isfile(test_csv):
        print(f"[ERROR] test.csv not found at: {test_csv}")
        sys.exit(1)
    if not os.path.isdir(image_dir):
        print(f"[ERROR] Neither 'images/' nor 'image/' folder found in: {test_dir}")
        sys.exit(1)

    # Load test data
    test_df = pd.read_csv(test_csv)
    print(f"[INFO] Loaded {len(test_df)} test samples from {test_csv}")

    # Device setup
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Using device: {device}")
    if device == "cuda":
        print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")
        print(f"[INFO] VRAM available: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # Load model
    print(f"[INFO] Loading model from {MODEL_PATH} ...")
    
    current_device_map = "balanced" if torch.cuda.device_count() > 1 else "auto"
    
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,  # Native precision for Qwen, perfectly supported by the target L40s GPU
        device_map=current_device_map,
        local_files_only=True,
    )
    model.eval()

    processor = AutoProcessor.from_pretrained(
        MODEL_PATH,
        local_files_only=True,
        min_pixels=MIN_PIXELS,
        max_pixels=MAX_PIXELS,
    )
    print("[INFO] Model loaded successfully.")

    # Inference loop
    results = []
    total = len(test_df)

    for idx, row in test_df.iterrows():
        # Robustly handle whatever column the CSV provides (image_name, image_id, or id)
        if "image_name" in row:
            raw_name = str(row["image_name"])
        elif "image_id" in row:
            raw_name = str(row["image_id"])
        elif "id" in row:
            raw_name = str(row["id"])
        else:
            raw_name = str(idx)
        
        # Strip any extension (like .png) so the output is cleanly formatted
        base_name = os.path.splitext(raw_name)[0]
        
        # Output strictly requires id and image_name to be identical and extension-less
        image_id = base_name
        out_image_name = base_name

        image_path = os.path.join(image_dir, raw_name)
        if not os.path.isfile(image_path):
            # Search for any common image extension if the exact name isn't found
            for ext in [".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG"]:
                temp_path = os.path.join(image_dir, base_name + ext)
                if os.path.isfile(temp_path):
                    image_path = temp_path
                    break
        
        if not os.path.isfile(image_path):
            print(f"[WARN] Image not found: {raw_name} — defaulting to 5 (skip)")
            results.append({"id": image_id, "image_name": out_image_name, "option": 5})
            continue

        image_path = os.path.abspath(image_path)

        print(f"\n[{idx+1}/{total}] Processing: {raw_name}")
        pass_results = []

        for pass_num in range(1, NUM_PASSES + 1):
            t0 = time.time()
            try:
                raw_text = run_single_pass(model, processor, image_path, device)
                answer, confidence = parse_response(raw_text)
                elapsed = time.time() - t0
                print(
                    f"  Pass {pass_num}/{NUM_PASSES} → "
                    f"answer={answer}, confidence={confidence:.2f}, "
                    f"time={elapsed:.1f}s"
                )
                print(f"  Raw: {raw_text.replace(chr(10), ' ')}")
            except Exception as e:
                print(f"  Pass {pass_num} FAILED: {e} — recording (5, 0.0)")
                answer, confidence = 5, 0.0
                torch.cuda.empty_cache()  # Force clear VRAM if OOM occurs

            pass_results.append((answer, confidence))

            # Early stopping check: if the last 3 passes all gave the same answer with high/very high confidence
            if len(pass_results) >= 3:
                last_3 = pass_results[-3:]
                ans_set = set(p[0] for p in last_3)
                if len(ans_set) == 1 and last_3[0][0] in VALID_OPTIONS:
                    if all(p[1] >= 0.85 for p in last_3):
                        print("  [INFO] Early stopping triggered: 3 consistent high-confidence passes.")
                        break

        final_answer = aggregate_votes(pass_results)
        print(f"  ──► Final answer: {final_answer}")

        results.append({
            "id":         image_id,
            "image_name": out_image_name,
            "option":     final_answer,
        })

        torch.cuda.empty_cache()

    # Write submission.csv in CWD (not test_dir)
    output_path = os.path.join(os.getcwd(), "submission.csv")
    submission_df = pd.DataFrame(results)
    submission_df.to_csv(output_path, index=False)
    print(f"\n[INFO] Submission written to: {output_path}")
    print(f"[INFO] Total questions: {total}")
    print(f"[INFO] Answered: {(submission_df['option'] != 5).sum()}")
    print(f"[INFO] Skipped : {(submission_df['option'] == 5).sum()}")

if __name__ == "__main__":
    main()