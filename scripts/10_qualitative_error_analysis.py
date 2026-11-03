import csv
import json
import random
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"

test_path = PROCESSED_DIR / "test_top20.jsonl"
base_predictions_path = PROCESSED_DIR / "base_llm_predictions.csv"
qlora_predictions_path = PROCESSED_DIR / "qlora_predictions.csv"

output_csv_path = PROCESSED_DIR / "qualitative_20_cases.csv"
output_text_path = PROCESSED_DIR / "qualitative_20_cases.txt"

RANDOM_SEED = 42
CASES_PER_CATEGORY = 5
MAX_CASES = 20


def load_jsonl(path):
    records = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))

    return records


def load_predictions(path):
    rows = []

    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:
            rows.append(row)

    return rows


for required_path in [
    test_path,
    base_predictions_path,
    qlora_predictions_path,
]:
    if not required_path.exists():
        raise FileNotFoundError(
            f"Required file not found: {required_path}. "
            "Run the corresponding evaluation scripts first."
        )

test_records = load_jsonl(test_path)
base_rows = load_predictions(base_predictions_path)
qlora_rows = load_predictions(qlora_predictions_path)

test_lookup = {
    (str(record["subject_id"]), str(record["hadm_id"])): record
    for record in test_records
}

qlora_lookup = {
    (row["subject_id"], row["hadm_id"]): row
    for row in qlora_rows
}

combined_cases = []

for base_row in base_rows:
    key = (
        base_row["subject_id"],
        base_row["hadm_id"],
    )

    qlora_row = qlora_lookup.get(key)
    test_record = test_lookup.get(key)

    if qlora_row is None or test_record is None:
        continue

    true_code = base_row["true_icd9_code"]
    base_pred = base_row["predicted_icd9_code"]
    qlora_pred = qlora_row["predicted_icd9_code"]

    base_correct = base_pred == true_code
    qlora_correct = qlora_pred == true_code

    if not base_correct and qlora_correct:
        category = "base_wrong_qlora_right"
    elif base_correct and not qlora_correct:
        category = "base_right_qlora_wrong"
    elif base_correct and qlora_correct:
        category = "both_right"
    else:
        category = "both_wrong"

    combined_cases.append(
        {
            "category": category,
            "subject_id": test_record["subject_id"],
            "hadm_id": test_record["hadm_id"],
            "true_icd9_code": true_code,
            "true_diagnosis": test_record["diagnosis"],
            "base_prediction": base_pred,
            "base_raw_prediction": base_row.get(
                "raw_prediction",
                "",
            ),
            "base_correct": base_correct,
            "qlora_prediction": qlora_pred,
            "qlora_raw_prediction": qlora_row.get(
                "raw_prediction",
                "",
            ),
            "qlora_correct": qlora_correct,
            "clinical_input": test_record["input"],
        }
    )

random_generator = random.Random(RANDOM_SEED)

category_order = [
    "base_wrong_qlora_right",
    "base_right_qlora_wrong",
    "both_wrong",
    "both_right",
]

selected_cases = []
selected_keys = set()

for category in category_order:
    category_cases = [
        case
        for case in combined_cases
        if case["category"] == category
    ]

    random_generator.shuffle(category_cases)

    for case in category_cases[:CASES_PER_CATEGORY]:
        key = (case["subject_id"], case["hadm_id"])

        selected_cases.append(case)
        selected_keys.add(key)

remaining_cases = [
    case
    for case in combined_cases
    if (case["subject_id"], case["hadm_id"])
    not in selected_keys
]

random_generator.shuffle(remaining_cases)

for case in remaining_cases:
    if len(selected_cases) >= MAX_CASES:
        break

    selected_cases.append(case)

selected_cases = selected_cases[:MAX_CASES]

with open(
    output_csv_path,
    "w",
    encoding="utf-8",
    newline="",
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "category",
            "subject_id",
            "hadm_id",
            "true_icd9_code",
            "true_diagnosis",
            "base_prediction",
            "base_correct",
            "qlora_prediction",
            "qlora_correct",
        ],
    )

    writer.writeheader()

    for case in selected_cases:
        writer.writerow(
            {
                key: case[key]
                for key in writer.fieldnames
            }
        )

with open(
    output_text_path,
    "w",
    encoding="utf-8",
) as f:
    for index, case in enumerate(
        selected_cases,
        start=1,
    ):
        f.write(f"=== CASE {index} ===\n")
        f.write(f"Category: {case['category']}\n")
        f.write(
            "Gold: "
            f"{case['true_icd9_code']} | "
            f"{case['true_diagnosis']}\n"
        )
        f.write(
            "Base prediction: "
            f"{case['base_prediction']} "
            f"(correct={case['base_correct']})\n"
        )
        f.write(
            "Base raw output: "
            f"{case['base_raw_prediction']}\n"
        )
        f.write(
            "QLoRA prediction: "
            f"{case['qlora_prediction']} "
            f"(correct={case['qlora_correct']})\n"
        )
        f.write(
            "QLoRA raw output: "
            f"{case['qlora_raw_prediction']}\n"
        )
        f.write("\nClinical input:\n")
        f.write(case["clinical_input"])
        f.write("\n" + "=" * 80 + "\n\n")

print("Qualitative cases selected:", len(selected_cases))

for category in category_order:
    count = sum(
        case["category"] == category
        for case in selected_cases
    )
    print(f"{category}: {count}")

print("\nSaved:")
print(output_csv_path)
print(output_text_path)
