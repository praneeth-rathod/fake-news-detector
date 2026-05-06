import os
import re
import string
import pickle
import warnings

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

warnings.filterwarnings("ignore")

BASE_DIR = os.path.abspath(os.path.dirname(__file__))


def clean_text(text):
    text = str(text).lower()

    # remove urls
    text = re.sub(r"https?://\S+|www\.\S+", "", text)

    # remove html tags
    text = re.sub(r"<.*?>", "", text)

    # remove content inside brackets
    text = re.sub(r"\[.*?\]", "", text)

    # remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))

    # remove digits mixed with words
    text = re.sub(r"\w*\d\w*", "", text)

    # remove extra spaces/new lines
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def load_dataset(file_path):
    try:
        return pd.read_csv(file_path, encoding="utf-8")
    except UnicodeDecodeError:
        return pd.read_csv(file_path, encoding="latin1")


def print_confusion_matrix(cm, labels):
    print("\nConfusion Matrix:")
    print(f"{'':>12}{labels[0]:>12}{labels[1]:>12}")
    print(f"{labels[0]:>12}{cm[0][0]:>12}{cm[0][1]:>12}")
    print(f"{labels[1]:>12}{cm[1][0]:>12}{cm[1][1]:>12}")


def main():
    fake_path = os.path.join(BASE_DIR, "Fake.csv")
    true_path = os.path.join(BASE_DIR, "True.csv")

    if not os.path.exists(fake_path):
        raise FileNotFoundError("Fake.csv not found in project folder.")

    if not os.path.exists(true_path):
        raise FileNotFoundError("True.csv not found in project folder.")

    print("Loading datasets...")
    fake_df = load_dataset(fake_path)
    true_df = load_dataset(true_path)

    fake_df["label"] = "FAKE"
    true_df["label"] = "REAL"

    print(f"Fake news rows: {len(fake_df)}")
    print(f"Real news rows: {len(true_df)}")

    df = pd.concat([fake_df, true_df], axis=0)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    if "title" in df.columns and "text" in df.columns:
        df["content"] = df["title"].fillna("") + " " + df["text"].fillna("")
    elif "text" in df.columns:
        df["content"] = df["text"].fillna("")
    else:
        raise ValueError("Dataset must contain 'text' column or both 'title' and 'text' columns.")

    print("Cleaning text data...")
    df["content"] = df["content"].apply(clean_text)

    # remove empty rows after cleaning
    df = df[df["content"].str.strip() != ""].copy()

    X = df["content"]
    y = df["label"]

    print("\nSplitting dataset...")
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")

    print("\nVectorizing text with TF-IDF...")
    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_df=0.7,
        min_df=2,
        ngram_range=(1, 2)
    )

    Xv_train = vectorizer.fit_transform(X_train)
    Xv_test = vectorizer.transform(X_test)

    print(f"Number of features: {Xv_train.shape[1]}")

    print("\nTraining model...")
    model = PassiveAggressiveClassifier(
        max_iter=1000,
        random_state=42
    )
    model.fit(Xv_train, y_train)

    print("Evaluating model...")
    y_train_pred = model.predict(Xv_train)
    y_test_pred = model.predict(Xv_test)

    train_accuracy = accuracy_score(y_train, y_train_pred)
    test_accuracy = accuracy_score(y_test, y_test_pred)

    print(f"\nTrain Accuracy: {train_accuracy * 100:.2f}%")
    print(f"Test Accuracy:  {test_accuracy * 100:.2f}%")

    print("\nClassification Report:")
    print(classification_report(y_test, y_test_pred))

    labels = ["FAKE", "REAL"]
    cm = confusion_matrix(y_test, y_test_pred, labels=labels)
    print_confusion_matrix(cm, labels)

    # save model
    model_path = os.path.join(BASE_DIR, "model.pkl")
    vectorizer_path = os.path.join(BASE_DIR, "vectorizer.pkl")
    labels_path = os.path.join(BASE_DIR, "label_classes.pkl")

    with open(model_path, "wb") as model_file:
        pickle.dump(model, model_file)

    with open(vectorizer_path, "wb") as vectorizer_file:
        pickle.dump(vectorizer, vectorizer_file)

    with open(labels_path, "wb") as labels_file:
        pickle.dump(labels, labels_file)

    print("\nSaved files:")
    print(f"- {model_path}")
    print(f"- {vectorizer_path}")
    print(f"- {labels_path}")
    print("\nTraining complete.")


if __name__ == "__main__":
    main()