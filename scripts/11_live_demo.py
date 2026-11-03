import argparse
import json
import re
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

BASE_MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.3"

BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"
QLORA_DIR = BASE_DIR / "models" / "mistral_top20_qlora"

label_path = PROCESSED_DIR / "top20_diagnoses.json"

MAX_INPUT_LENGTH = 1024
MAX_NEW_TOKENS = 16

SYSTEM_PROMPT = (
    "You are a medical diagnosis classifier. "
    "Choose exactly one ICD-9 code from the provided diagnosis list. "
    "Use only the clinical information provided. "
    "Return only the ICD-9 code and no explanation."
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run the Top-20 diagnosis classifier "
            "with either the base or QLoRA model."
        )
    )

    parser.add_argument(
        "--model",
        choices=["base", "qlora"],
        default="qlora",
        help="Model variant to run.",
    )

    return parser.parse_args()


with open(label_path, "r", encoding="utf-8") as f:
    top20_metadata = json.load(f)

labels = [item["icd9_code"] for item in top20_metadata]

code_to_diagnosis = {
    item["icd9_code"]: item["diagnosis"]
    for item in top20_metadata
}

diagnosis_list = "\n".join(
    f"- {item['icd9_code']}: {item['diagnosis']}"
    for item in top20_metadata
)


def normalize_prediction(raw_prediction):
    cleaned = raw_prediction.strip()
    first_line = cleaned.splitlines()[0].strip() if cleaned else ""

    if first_line in labels:
        return first_line, True

    for code in sorted(labels, key=len, reverse=True):
        pattern = rf"(?<![A-Za-z0-9]){re.escape(code)}(?![A-Za-z0-9])"

        if re.search(pattern, cleaned):
            return code, False

    return "INVALID", False


def build_messages(clinical_input):
    user_prompt = f"""Diagnosis list:
{diagnosis_list}

Clinical information:
{clinical_input}

Answer:"""

    return [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": user_prompt,
        },
    ]


args = parse_args()

use_bf16 = (
    torch.cuda.is_available()
    and torch.cuda.is_bf16_supported()
)

compute_dtype = (
    torch.bfloat16
    if use_bf16
    else torch.float16
)

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=compute_dtype,
    bnb_4bit_use_double_quant=True,
)

tokenizer_source = (
    QLORA_DIR
    if args.model == "qlora"
    else BASE_MODEL_NAME
)

print(f"Loading {args.model.upper()} model...")

tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
tokenizer.pad_token = tokenizer.eos_token

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
)

if args.model == "qlora":
    model = PeftModel.from_pretrained(
        base_model,
        QLORA_DIR,
    )
else:
    model = base_model

model.eval()

print("\nModel loaded.")
print(
    "Enter clinical information "
    "(Chief Complaint, HPI, PMH)."
)
print(
    "Finish input with Ctrl+D on Linux/macOS "
    "or Ctrl+Z then Enter on Windows."
)
print("=" * 70)
print("CLINICAL INPUT:\n")

user_input = sys.stdin.read().strip()

if not user_input:
    raise ValueError("No clinical input provided.")

messages = build_messages(user_input)

formatted_prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)

inputs = tokenizer(
    formatted_prompt,
    return_tensors="pt",
    truncation=True,
    max_length=MAX_INPUT_LENGTH,
).to(model.device)

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

generated_tokens = outputs[0][inputs["input_ids"].shape[-1]:]

raw_prediction = tokenizer.decode(
    generated_tokens,
    skip_special_tokens=True,
).strip()

predicted_code, strict_output = normalize_prediction(
    raw_prediction
)

print("\n" + "=" * 70)
print("PREDICTION")
print("=" * 70)
print("Model:", args.model.upper())
print("Raw output:", raw_prediction)
print("ICD-9:", predicted_code)

if predicted_code in code_to_diagnosis:
    print(
        "Diagnosis:",
        code_to_diagnosis[predicted_code],
    )
else:
    print("Diagnosis: No valid Top-20 class returned.")

print("Strict ICD-only output:", strict_output)
print("=" * 70)
