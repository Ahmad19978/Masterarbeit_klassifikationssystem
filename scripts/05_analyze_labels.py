import json
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"

train_path = PROCESSED_DIR / "train_chat.jsonl"

labels = []

with open(train_path, "r", encoding="utf-8") as f:
    for line in f:
        record = json.loads(line)

        diagnosis = record["messages"][2]["content"]
        labels.append(diagnosis)

counter = Counter(labels)

print("Number of samples:", len(labels))
print("Unique diagnoses:", len(counter))

print("\nTop 20 diagnoses:\n")

for diagnosis, count in counter.most_common(20):
    print(f"{count:5d}  {diagnosis}")