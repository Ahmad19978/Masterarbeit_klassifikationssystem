import csv
import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"

train_path = PROCESSED_DIR / "train_top20.jsonl"
val_path = PROCESSED_DIR / "val_top20.jsonl"
test_path = PROCESSED_DIR / "test_top20.jsonl"
label_path = PROCESSED_DIR / "top20_diagnoses.json"

metrics_path = PROCESSED_DIR / "logistic_regression_metrics.json"
predictions_path = PROCESSED_DIR / "logistic_regression_predictions.csv"
confusion_path = PROCESSED_DIR / "logistic_regression_confusion_matrix.csv"

RANDOM_STATE = 42


def load_jsonl(path):
    texts = []
    labels = []
    metadata = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            texts.append(record["input"])
            labels.append(record["icd9_code"])
            metadata.append(
                {
                    "subject_id": record["subject_id"],
                    "hadm_id": record["hadm_id"],
                    "diagnosis": record["diagnosis"],
                }
            )

    return texts, labels, metadata


def compute_metrics(y_true, y_pred, labels):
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


print("Loading data...")

X_train, y_train, train_meta = load_jsonl(train_path)
X_val, y_val, val_meta = load_jsonl(val_path)
X_test, y_test, test_meta = load_jsonl(test_path)

with open(label_path, "r", encoding="utf-8") as f:
    top20_metadata = json.load(f)

labels = [item["icd9_code"] for item in top20_metadata]
label_names = [
    f"{item['icd9_code']} | {item['diagnosis']}"
    for item in top20_metadata
]

missing_train_classes = set(labels) - set(y_train)
if missing_train_classes:
    raise ValueError(
        "The following Top-20 classes are missing from the training set: "
        + ", ".join(sorted(missing_train_classes))
    )

print("Vectorizing text with TF-IDF...")

vectorizer = TfidfVectorizer(
    max_features=10000,
    stop_words="english",
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_val_tfidf = vectorizer.transform(X_val)
X_test_tfidf = vectorizer.transform(X_test)

print("Training Logistic Regression...")

model = LogisticRegression(
    max_iter=1000,
    random_state=RANDOM_STATE,
)

model.fit(X_train_tfidf, y_train)

print("Predicting validation and test sets...")

val_pred = model.predict(X_val_tfidf)
test_pred = model.predict(X_test_tfidf)

val_metrics = compute_metrics(y_val, val_pred, labels)
test_metrics = compute_metrics(y_test, test_pred, labels)

results = {
    "model": "TF-IDF + Logistic Regression",
    "random_state": RANDOM_STATE,
    "tfidf_max_features": 10000,
    "validation": val_metrics,
    "test": test_metrics,
}

with open(metrics_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

with open(
    predictions_path,
    "w",
    encoding="utf-8",
    newline="",
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "split",
            "subject_id",
            "hadm_id",
            "true_icd9_code",
            "predicted_icd9_code",
            "diagnosis",
            "correct",
        ],
    )
    writer.writeheader()

    for split_name, metadata, y_true, y_pred in [
        ("validation", val_meta, y_val, val_pred),
        ("test", test_meta, y_test, test_pred),
    ]:
        for meta, true_label, pred_label in zip(
            metadata,
            y_true,
            y_pred,
        ):
            writer.writerow(
                {
                    "split": split_name,
                    "subject_id": meta["subject_id"],
                    "hadm_id": meta["hadm_id"],
                    "true_icd9_code": true_label,
                    "predicted_icd9_code": pred_label,
                    "diagnosis": meta["diagnosis"],
                    "correct": true_label == pred_label,
                }
            )

matrix = confusion_matrix(
    y_test,
    test_pred,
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
print("VALIDATION METRICS")
print("====================")
for name, value in val_metrics.items():
    print(f"{name}: {value:.4f}")

print("\n====================")
print("TEST METRICS")
print("====================")
for name, value in test_metrics.items():
    print(f"{name}: {value:.4f}")

print("\n====================")
print("TEST CLASSIFICATION REPORT")
print("====================")
print(
    classification_report(
        y_test,
        test_pred,
        labels=labels,
        target_names=label_names,
        zero_division=0,
    )
)

print("\nSaved:")
print(metrics_path)
print(predictions_path)
print(confusion_path)
