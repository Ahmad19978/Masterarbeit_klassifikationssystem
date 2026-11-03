import json
import torch
from pathlib import Path
from collections import Counter
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.3"

BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"

test_path = PROCESSED_DIR / "test_top20.jsonl"
train_path = PROCESSED_DIR / "train_top20.jsonl"

def load_records(path, limit=None):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            records.append(json.loads(line))
            if limit is not None and i + 1 >= limit:
                break
    return records

train_records = load_records(train_path)

labels = sorted(list(set(r["output"] for r in train_records)))

label_list = "\n".join([f"- {label}" for label in labels])

print("Labels:")
print(label_list)

print("\nLoading model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float16,
    device_map="auto"
)

print("Model loaded.")

test_records = load_records(test_path, limit=20)

correct = 0

for idx, sample in enumerate(test_records):
    prompt = f"""
You are a medical diagnosis classifier.

Choose exactly one diagnosis from the following list.
Return only the diagnosis name. Do not explain.

Diagnosis list:
{label_list}

Clinical information:
{sample["input"]}

Answer:
"""

    messages = [{"role": "user", "content": prompt}]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=60,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id
    )

    decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)

    prediction = decoded.split("Answer:")[-1].strip().split("\n")[0].strip()

    is_correct = prediction == sample["output"]

    if is_correct:
        correct += 1

    print("\n" + "=" * 60)
    print("CASE", idx + 1)
    print("=" * 60)
    print("TRUE:", sample["output"])
    print("PRED:", prediction)
    print("CORRECT:", is_correct)

print("\nMini accuracy:")
print(correct / len(test_records))