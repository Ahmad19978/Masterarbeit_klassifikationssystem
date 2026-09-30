import json
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"

splits = ["train_top20", "val_top20", "test_top20"]

for split in splits:
    path = PROCESSED_DIR / f"{split}.jsonl"

    labels = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            labels.append(record["output"])

    counter = Counter(labels)

    print("\n====================")
    print(split)
    print("====================")
    print("Samples:", len(labels))
    print("Classes:", len(counter))

    for label, count in counter.most_common():
        print(f"{count:5d}  {label}")