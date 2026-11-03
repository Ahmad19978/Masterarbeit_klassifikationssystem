import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"

input_path = PROCESSED_DIR / "diagnosis_top20.jsonl"

train_path = PROCESSED_DIR / "train_top20.jsonl"
val_path = PROCESSED_DIR / "val_top20.jsonl"
test_path = PROCESSED_DIR / "test_top20.jsonl"

RANDOM_STATE = 42

records = []

with open(input_path, "r", encoding="utf-8") as f:
    for line in f:
        records.append(json.loads(line))

if not records:
    raise ValueError("No records found in diagnosis_top20.jsonl")

groups = np.array([record["subject_id"] for record in records])
indices = np.arange(len(records))

print("Total records:", len(records))
print("Unique patients:", len(set(groups)))

# First split: approximately 80 % train and 20 % temporary holdout.
train_splitter = GroupShuffleSplit(
    n_splits=1,
    train_size=0.8,
    random_state=RANDOM_STATE,
)

train_idx, holdout_idx = next(
    train_splitter.split(
        indices,
        groups=groups,
    )
)

holdout_groups = groups[holdout_idx]

# Second split: divide the holdout equally into validation and test.
holdout_splitter = GroupShuffleSplit(
    n_splits=1,
    train_size=0.5,
    random_state=RANDOM_STATE,
)

val_rel_idx, test_rel_idx = next(
    holdout_splitter.split(
        holdout_idx,
        groups=holdout_groups,
    )
)

val_idx = holdout_idx[val_rel_idx]
test_idx = holdout_idx[test_rel_idx]

train_records = [records[i] for i in train_idx]
val_records = [records[i] for i in val_idx]
test_records = [records[i] for i in test_idx]


def save_jsonl(path, data):
    with open(path, "w", encoding="utf-8") as f:
        for record in data:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


save_jsonl(train_path, train_records)
save_jsonl(val_path, val_records)
save_jsonl(test_path, test_records)

train_subjects = {record["subject_id"] for record in train_records}
val_subjects = {record["subject_id"] for record in val_records}
test_subjects = {record["subject_id"] for record in test_records}

assert train_subjects.isdisjoint(val_subjects)
assert train_subjects.isdisjoint(test_subjects)
assert val_subjects.isdisjoint(test_subjects)

print("\nPatient-level split completed.")
print(
    f"Train:      {len(train_records):6d} records | "
    f"{len(train_subjects):6d} patients"
)
print(
    f"Validation: {len(val_records):6d} records | "
    f"{len(val_subjects):6d} patients"
)
print(
    f"Test:       {len(test_records):6d} records | "
    f"{len(test_subjects):6d} patients"
)

print("\nPatient overlap checks:")
print("Train vs Validation:", len(train_subjects & val_subjects))
print("Train vs Test:      ", len(train_subjects & test_subjects))
print("Validation vs Test: ", len(val_subjects & test_subjects))
