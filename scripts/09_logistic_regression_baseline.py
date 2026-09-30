import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"

train_path = PROCESSED_DIR / "train_top20.jsonl"
test_path = PROCESSED_DIR / "test_top20.jsonl"

def load_jsonl(path):
    texts = []
    labels = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)

            texts.append(record["input"])
            labels.append(record["output"])

    return texts, labels

print("Loading train...")
X_train, y_train = load_jsonl(train_path)

print("Loading test...")
X_test, y_test = load_jsonl(test_path)

print("Vectorizing...")

vectorizer = TfidfVectorizer(
    max_features=10000,
    stop_words="english"
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("Training Logistic Regression...")

model = LogisticRegression(
    max_iter=1000,
    n_jobs=-1
)

model.fit(X_train_tfidf, y_train)

print("Predicting...")

y_pred = model.predict(X_test_tfidf)

acc = accuracy_score(y_test, y_pred)

print("\n====================")
print("ACCURACY")
print("====================")
print(acc)

print("\n====================")
print("CLASSIFICATION REPORT")
print("====================")

print(classification_report(y_test, y_pred))