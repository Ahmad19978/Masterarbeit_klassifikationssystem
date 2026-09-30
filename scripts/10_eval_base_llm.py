import json
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.3"

BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"

test_path = PROCESSED_DIR / "test_top20.jsonl"

print("Loading model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    device_map="auto"
)

print("Model loaded.")

samples = []

with open(test_path, "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        samples.append(json.loads(line))
        if i >= 4:   # nur 5 Beispiele testen
            break

for idx, sample in enumerate(samples):

    prompt = f"""
Predict the most likely diagnosis.

{sample["input"]}

Diagnosis:
"""

    messages = [
        {
            "role": "user",
            "content": prompt
        }
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        text,
        return_tensors="pt"
    ).to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=50,
        do_sample=False
    )

    answer = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    print("\n" + "=" * 60)
    print("CASE", idx + 1)
    print("=" * 60)
    print("TRUE:", sample["output"])
    print("\nMODEL:")
    print(answer[-500:])