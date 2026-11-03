import json
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"

input_path = PROCESSED_DIR / "diagnosis_dataset.jsonl"
output_path = PROCESSED_DIR / "diagnosis_top20.jsonl"
label_path = PROCESSED_DIR / "top20_diagnoses.json"

print("Loading dataset...")

records = []

with open(input_path, "r", encoding="utf-8") as f:
    for line in f:
        records.append(json.loads(line))

code_counter = Counter(record["icd9_code"] for record in records)

# ICD-9 code is used as the actual class identifier.
top20_codes = [code for code, _ in code_counter.most_common(20)]

code_to_diagnosis = {}
for record in records:
    code_to_diagnosis.setdefault(
        record["icd9_code"],
        record["diagnosis"],
    )

print("\nTop 20 ICD-9 main diagnoses:\n")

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
            "count": count,
        }
    )

filtered_records = [
    record
    for record in records
    if record["icd9_code"] in top20_codes
]

with open(output_path, "w", encoding="utf-8") as f:
    for record in filtered_records:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

with open(label_path, "w", encoding="utf-8") as f:
    json.dump(
        top20_metadata,
        f,
        ensure_ascii=False,
        indent=2,
    )

print("\nOriginal records:", len(records))
print("Top-20 records:", len(filtered_records))
print("Unique Top-20 classes:", len(top20_codes))
print("Saved dataset to:", output_path)
print("Saved class definition to:", label_path)
