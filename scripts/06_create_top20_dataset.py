import json
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"

input_path = PROCESSED_DIR / "diagnosis_dataset.jsonl"
output_path = PROCESSED_DIR / "diagnosis_top20.jsonl"

records = []
labels = []

print("Loading dataset...")

with open(input_path, "r", encoding="utf-8") as f:
    for line in f:
        record = json.loads(line)
        records.append(record)
        labels.append(record["output"])

counter = Counter(labels)

top20 = [label for label, count in counter.most_common(20)]

print("\nTop 20 diagnoses:\n")

for label, count in counter.most_common(20):
    print(f"{count:5d}  {label}")

filtered_records = [
    r for r in records
    if r["output"] in top20
]

with open(output_path, "w", encoding="utf-8") as f:
    for record in filtered_records:
        f.write(json.dumps(record) + "\n")

print("\nOriginal records:", len(records))
print("Top20 records:", len(filtered_records))
print("Saved to:", output_path)