import csv
import json
import re
from pathlib import Path

import torch
from peft import PeftModel
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

BASE_MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.3"

BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"
QLORA_DIR = BASE_DIR / "models" / "mistral_top20_qlora"

test_path = PROCESSED_DIR / "test_top20.jsonl"
label_path = PROCESSED_DIR / "top20_diagnoses.json"

metrics_path = PROCESSED_DIR / "qlora_metrics.json"
predictions_path = PROCESSED_DIR / "qlora_predictions.csv"
confusion_path = PROCESSED_DIR / "qlora_confusion_matrix.csv"

MAX_INPUT_LENGTH = 1024
MAX_NEW_TOKENS = 16

SYSTEM_PROMPT = (
    "You are a medical diagnosis classifier. "
    "Choose exactly one ICD-9 code from the provided diagnosis list. "
    "Use only the clinical information provided. "
    "Return only the ICD-9 code and no explanation."
)


def load_records(path):
    records = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))

    return records


with open(label_path, "r", encoding="utf-8") as f:
    top20_metadata = json.load(f)

labels = [item["icd9_code"] for item in top20_metadata]
label_names = [
    f"{item['icd9_code']} | {item['diagnosis']}"
    for item in top20_metadata
]

diagnosis_list = "\n".join(
    f"- {item['icd9_code']}: {item['diagnosis']}"
    for item in top20_metadata
)

code_to_diagnosis = {
    item["icd9_code"]: item["diagnosis"]
    for item in top20_metadata
}

test_records = load_records(test_path)

if not test_records:
    raise ValueError("No test records found.")


def build_messages(record):
    user_prompt = f"""Diagnosis list:
{diagnosis_list}

Clinical information:
{record["input"]}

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


def compute_metrics(y_true, y_pred):
    accuracy = accuracy_score(y_true, y_pred)

    macro_precision, macro_recall, macro_f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0,
        )
    )

    _, _, weighted_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average="weighted",
        zero_division=0,
    )

    return {
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
    }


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

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(QLORA_DIR)
tokenizer.pad_token = tokenizer.eos_token

print("Loading 4-bit base model...")
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
)

print("Loading QLoRA adapter...")
model = PeftModel.from_pretrained(
    base_model,
    QLORA_DIR,
)
model.eval()

y_true = []
y_pred = []
prediction_rows = []
strict_matches = 0
invalid_predictions = 0

print(f"Evaluating {len(test_records)} test cases...")

for idx, record in enumerate(test_records):
    messages = build_messages(record)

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

    predicted_code, strict_match = normalize_prediction(raw_prediction)
    true_code = record["icd9_code"]

    if strict_match:
        strict_matches += 1

    if predicted_code == "INVALID":
        invalid_predictions += 1

    y_true.append(true_code)
    y_pred.append(predicted_code)

    prediction_rows.append(
        {
            "subject_id": record["subject_id"],
            "hadm_id": record["hadm_id"],
            "true_icd9_code": true_code,
            "true_diagnosis": code_to_diagnosis.get(
                true_code,
                record["diagnosis"],
            ),
            "predicted_icd9_code": predicted_code,
            "predicted_diagnosis": code_to_diagnosis.get(
                predicted_code,
                "",
            ),
            "raw_prediction": raw_prediction,
            "correct": true_code == predicted_code,
            "strict_output": strict_match,
        }
    )

    if (idx + 1) % 50 == 0 or idx + 1 == len(test_records):
        current_accuracy = accuracy_score(y_true, y_pred)
        print(
            f"{idx + 1}/{len(test_records)} "
            f"accuracy so far: {current_accuracy:.4f}"
        )

metrics = compute_metrics(y_true, y_pred)
metrics["strict_output_rate"] = strict_matches / len(test_records)
metrics["invalid_predictions"] = invalid_predictions
metrics["n_test_samples"] = len(test_records)
metrics["base_model"] = BASE_MODEL_NAME
metrics["adapter"] = str(QLORA_DIR)
metrics["method"] = "QLoRA"
metrics["quantization"] = "4-bit NF4"
metrics["compute_dtype"] = str(compute_dtype)
metrics["max_input_length"] = MAX_INPUT_LENGTH

with open(metrics_path, "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)

with open(
    predictions_path,
    "w",
    encoding="utf-8",
    newline="",
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=prediction_rows[0].keys(),
    )
    writer.writeheader()
    writer.writerows(prediction_rows)

matrix = confusion_matrix(
    y_true,
    y_pred,
    labels=labels,
)

with open(
    confusion_path,
    "w",
    encoding="utf-8",
    newline="",
) as f:
    writer = csv.writer(f)
    writer.writerow(["true\\pred"] + labels)

    for label, row in zip(labels, matrix):
        writer.writerow([label] + row.tolist())

print("\n====================")
print("QLORA TEST METRICS")
print("====================")
for name, value in metrics.items():
    if isinstance(value, float):
        print(f"{name}: {value:.4f}")
    else:
        print(f"{name}: {value}")

print("\n====================")
print("CLASSIFICATION REPORT")
print("====================")
print(
    classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=label_names,
        zero_division=0,
    )
)

print("\nSaved:")
print(metrics_path)
print(predictions_path)
print(confusion_path)
