import json
import random
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"

input_path = PROCESSED_DIR / "diagnosis_dataset.jsonl"

train_path = PROCESSED_DIR / "train.jsonl"
val_path = PROCESSED_DIR / "val.jsonl"
test_path = PROCESSED_DIR / "test.jsonl"

random.seed(42)

records = []

with open(input_path, "r", encoding="utf-8") as f:
    for line in f:
        records.append(json.loads(line))

print("Total records:", len(records))

random.shuffle(records)

n = len(records)
train_end = int(n * 0.8)
val_end = int(n * 0.9)

train_records = records[:train_end]
val_records = records[train_end:val_end]
test_records = records[val_end:]

def save_jsonl(path, data):
    with open(path, "w", encoding="utf-8") as f:
        for record in data:
            f.write(json.dumps(record) + "\n")

save_jsonl(train_path, train_records)
save_jsonl(val_path, val_records)
save_jsonl(test_path, test_records)

print("Train:", len(train_records))
print("Validation:", len(val_records))
print("Test:", len(test_records))
print("Saved to:", PROCESSED_DIR)