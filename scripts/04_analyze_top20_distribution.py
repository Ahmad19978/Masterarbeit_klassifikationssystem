import csv
import json
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"

splits = ["train_top20", "val_top20", "test_top20"]

label_path = PROCESSED_DIR / "top20_diagnoses.json"
csv_output_path = PROCESSED_DIR / "split_distribution.csv"


def load_jsonl(path):
    records = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))

    return records


with open(label_path, "r", encoding="utf-8") as f:
    top20_metadata = json.load(f)

expected_codes = {
    item["icd9_code"]
    for item in top20_metadata
}

all_split_records = {}
distribution_rows = []

for split in splits:
    path = PROCESSED_DIR / f"{split}.jsonl"
    records = load_jsonl(path)
    all_split_records[split] = records

    code_counter = Counter(
        record["icd9_code"]
        for record in records
    )

    code_to_diagnosis = {}
    for record in records:
        code_to_diagnosis.setdefault(
            record["icd9_code"],
            record["diagnosis"],
        )

    subject_ids = {
        record["subject_id"]
        for record in records
    }

    present_codes = set(code_counter)
    missing_codes = expected_codes - present_codes

    print("\n" + "=" * 70)
    print(split)
    print("=" * 70)
    print("Samples:", len(records))
    print("Patients:", len(subject_ids))
    print("Classes:", len(present_codes))

    if missing_codes:
        print(
            "WARNING - missing Top-20 classes:",
            ", ".join(sorted(missing_codes)),
        )
    else:
        print("All 20 Top-20 classes are present.")

    print("\nClass distribution:")

    for code, count in code_counter.most_common():
        percentage = (
            (count / len(records)) * 100
            if records
            else 0.0
        )

        diagnosis = code_to_diagnosis[code]

        print(
            f"{count:5d}  "
            f"{percentage:6.2f}%  "
            f"ICD-9 {code:>6}  "
            f"{diagnosis}"
        )

        distribution_rows.append(
            {
                "split": split,
                "icd9_code": code,
                "diagnosis": diagnosis,
                "count": count,
                "percentage": round(percentage, 4),
            }
        )

train_subjects = {
    record["subject_id"]
    for record in all_split_records["train_top20"]
}
val_subjects = {
    record["subject_id"]
    for record in all_split_records["val_top20"]
}
test_subjects = {
    record["subject_id"]
    for record in all_split_records["test_top20"]
}

train_val_overlap = train_subjects & val_subjects
train_test_overlap = train_subjects & test_subjects
val_test_overlap = val_subjects & test_subjects

print("\n" + "=" * 70)
print("PATIENT OVERLAP CHECK")
print("=" * 70)
print("Train vs Validation:", len(train_val_overlap))
print("Train vs Test:      ", len(train_test_overlap))
print("Validation vs Test: ", len(val_test_overlap))

assert not train_val_overlap
assert not train_test_overlap
assert not val_test_overlap

with open(
    csv_output_path,
    "w",
    encoding="utf-8",
    newline="",
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "split",
            "icd9_code",
            "diagnosis",
            "count",
            "percentage",
        ],
    )
    writer.writeheader()
    writer.writerows(distribution_rows)

print("\nSaved distribution table to:")
print(csv_output_path)
