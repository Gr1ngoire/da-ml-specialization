"""Task 4: spam classifier (accuracy of at least 70%, both classes predicted)."""
from __future__ import annotations

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC


def clean_emails(spam: pd.DataFrame) -> pd.DataFrame:
    """Drop empty and repeated emails (a copy in train and in test would be memorized), lowercase."""
    spam = spam.dropna(subset=["email"]).drop_duplicates(subset="email").reset_index(drop=True)
    spam["email"] = spam["email"].str.lower()
    return spam


def _tfidf(min_df: int = 2) -> TfidfVectorizer:
    return TfidfVectorizer(ngram_range=(1, 2), min_df=min_df, sublinear_tf=True)


def spam_models(min_df: int = 2) -> dict:
    # TfidfVectorizer sits inside the pipeline, so it learns words from the training emails only
    return {
        "TF-IDF + MultinomialNB": make_pipeline(_tfidf(min_df), MultinomialNB(alpha=0.1)),
        "TF-IDF + LogisticRegression": make_pipeline(
            _tfidf(min_df), LogisticRegression(C=10, class_weight="balanced", max_iter=2000)),
        "TF-IDF + LinearSVC": make_pipeline(_tfidf(min_df), LinearSVC(C=1, class_weight="balanced")),
    }


def run_task4(spam: pd.DataFrame, min_df: int = 2, verbose: bool = True):
    """Train the three pipelines; return (results table, fitted models)."""
    spam = clean_emails(spam)
    X_tr, X_te, y_tr, y_te = train_test_split(spam["email"], spam["label"], test_size=0.2,
                                              stratify=spam["label"], random_state=42)
    rows, models = [], spam_models(min_df)
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        p = model.predict(X_te)
        cm = confusion_matrix(y_te, p, labels=[0, 1])
        rows.append({"model": name, "accuracy": accuracy_score(y_te, p),
                     "spam_recall": recall_score(y_te, p, zero_division=0),
                     "spam_caught": int(cm[1, 1]), "spam_total": int(cm[1].sum()),
                     "false_spam": int(cm[0, 1])})
        if verbose:
            print(f"{name}: accuracy {rows[-1]['accuracy']:.3f}\n{cm}")
    return pd.DataFrame(rows), models
