import json
import torch
from pathlib import Path
from sklearn.metrics import accuracy_score, classification_report
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
from rapidfuzz import process, fuzz

BASE_MODEL = "mistralai/Mistral-7B-Instruct-v0.3"

BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"
LORA_DIR = BASE_DIR / "models" / "mistral_top20_lora_clean"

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
test_records = load_records(test_path)

labels = sorted(list(set(r["output"] for r in train_records)))
label_list = "\n".join([f"- {label}" for label in labels])

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)

print("Loading base model...")
tokenizer = AutoTokenizer.from_pretrained(LORA_DIR)
tokenizer.pad_token = tokenizer.eos_token

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_config,
    device_map="auto"
)

print("Loading LoRA adapter...")
model = PeftModel.from_pretrained(base_model, LORA_DIR)
model.eval()

y_true = []
y_pred = []


def normalize_prediction(prediction):
    prediction = prediction.strip()

    for label in labels:
        if prediction.lower() == label.lower():
            return label

    for label in labels:
        if label.lower() in prediction.lower():
            return label

    match = process.extractOne(
        prediction,
        labels,
        scorer=fuzz.token_sort_ratio
    )

    if match is not None:
        best_label, score, _ = match
        if score >= 70:
            return best_label

    return prediction


print("Evaluating...")

for idx, sample in enumerate(test_records):
    messages = [
        {
            "role": "system",
            "content": (
                "You are a medical diagnosis classifier. "
                "Choose exactly one diagnosis from the provided diagnosis list. "
                "Return only the exact diagnosis name from the list."
            )
        },
        {
            "role": "user",
            "content": f"""Diagnosis list:
{label_list}

Clinical information:
{sample["input"]}

Answer:"""
        }
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=2048
    ).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=80,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    generated_tokens = outputs[0][inputs["input_ids"].shape[-1]:]
    raw_pred = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
    raw_pred = raw_pred.split("\n")[0].strip()

    pred = normalize_prediction(raw_pred)

    y_true.append(sample["output"])
    y_pred.append(pred)

    if idx < 20:
        print("\n===================")
        print("RAW :", raw_pred)
        print("MAP :", pred)
        print("TRUE:", sample["output"])
        print("CORRECT:", pred == sample["output"])

    if (idx + 1) % 50 == 0:
        current_acc = accuracy_score(y_true, y_pred)
        print(f"{idx + 1}/{len(test_records)} accuracy so far: {current_acc:.4f}")


print("\n====================")
print("FINAL ACCURACY")
print("====================")
print(accuracy_score(y_true, y_pred))

print("\n====================")
print("CLASSIFICATION REPORT")
print("====================")
print(classification_report(y_true, y_pred, zero_division=0))