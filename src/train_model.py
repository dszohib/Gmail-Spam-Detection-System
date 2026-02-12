import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

from preprocess import clean_text

DATA_PATH = "data/spam.csv"
MODEL_PATH = "models/spam_model.pkl"
REPORT_PATH = "outputs/metrics.txt"


def train_model():
    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    df = pd.read_csv(DATA_PATH)

    df["text"] = df["text"].apply(clean_text)

    X = df["text"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english")),
        ("model", LogisticRegression(max_iter=1000))
    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    with open(REPORT_PATH, "w") as f:
        f.write("Gmail Spam Detection Model Report\n")
        f.write("=================================\n\n")
        f.write(f"Accuracy: {acc:.4f}\n\n")
        f.write(report)

    joblib.dump(pipeline, MODEL_PATH)

    print(f"✅ Model saved at: {MODEL_PATH}")
    print(f"✅ Report saved at: {REPORT_PATH}")
    print(f"📌 Accuracy: {acc:.4f}")


if __name__ == "__main__":
    train_model()
