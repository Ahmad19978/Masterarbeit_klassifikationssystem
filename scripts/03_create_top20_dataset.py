import json
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"

train_input_path = PROCESSED_DIR / "train_all.jsonl"
val_input_path = PROCESSED_DIR / "val_all.jsonl"
test_input_path = PROCESSED_DIR / "test_all.jsonl"

train_output_path = PROCESSED_DIR / "train_top20.jsonl"
val_output_path = PROCESSED_DIR / "val_top20.jsonl"
test_output_path = PROCESSED_DIR / "test_top20.jsonl"

combined_output_path = PROCESSED_DIR / "diagnosis_top20.jsonl"
label_path = PROCESSED_DIR / "top20_diagnoses.json"


def load_jsonl(path):
    records = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))

    return records


def save_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


print("Loading patient-level splits...")

train_records = load_jsonl(train_input_path)
val_records = load_jsonl(val_input_path)
test_records = load_jsonl(test_input_path)

if not train_records:
    raise ValueError("Training split is empty.")

# The Top-20 class definition is derived exclusively from the training split.
code_counter = Counter(
    record["icd9_code"]
    for record in train_records
)

top20_codes = [
    code
    for code, _ in code_counter.most_common(20)
]

code_to_diagnosis = {}
for record in train_records:
    code_to_diagnosis.setdefault(
        record["icd9_code"],
        record["diagnosis"],
    )

print("\nTop 20 ICD-9 main diagnoses derived from TRAIN only:\n")

top20_metadata = []

for code, count in code_counter.most_common(20):
    diagnosis = code_to_diagnosis[code]

    print(
        f"{count:5d}  ICD-9 {code:>6}  {diagnosis}"
    )

    top20_metadata.append(
        {
            "icd9_code": code,
            "diagnosis": diagnosis,
            "train_count": count,
        }
    )


def filter_top20(records):
    return [
        record
        for record in records
        if record["icd9_code"] in top20_codes
    ]


train_top20 = filter_top20(train_records)
val_top20 = filter_top20(val_records)
test_top20 = filter_top20(test_records)

save_jsonl(train_output_path, train_top20)
save_jsonl(val_output_path, val_top20)
save_jsonl(test_output_path, test_top20)

save_jsonl(
    combined_output_path,
    train_top20 + val_top20 + test_top20,
)

with open(label_path, "w", encoding="utf-8") as f:
    json.dump(
        top20_metadata,
        f,
        ensure_ascii=False,
        indent=2,
    )

print("\nFiltered split sizes:")
print(
    f"Train:      {len(train_top20):6d} / {len(train_records):6d}"
)
print(
    f"Validation: {len(val_top20):6d} / {len(val_records):6d}"
)
print(
    f"Test:       {len(test_top20):6d} / {len(test_records):6d}"
)
print("Unique Top-20 classes:", len(top20_codes))

print("\nSaved:")
print(train_output_path)
print(val_output_path)
print(test_output_path)
print(label_path)
