"""Two baselines: the most common label, and TF-IDF with logistic regression."""

from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline


def scores(labels, predicted) -> dict[str, float]:
    return {
        "accuracy": round(float(accuracy_score(labels, predicted)), 4),
        "macro_f1": round(float(f1_score(labels, predicted, average="macro")), 4),
    }


def fit_most_common(train_texts, train_labels):
    """Always predicts the label that is most common in the training rows."""
    model = DummyClassifier(strategy="most_frequent")
    model.fit(train_texts, train_labels)
    return model


def fit_tfidf(train_texts, train_labels):
    """Word counts and logistic regression, fitted on the training texts only."""
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        LogisticRegression(C=10, max_iter=1000),
    )
    model.fit(train_texts, train_labels)
    return model
