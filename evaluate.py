"""Scores over seeds, the learning curve and the confusion matrix."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay  # noqa: E402

from tickets_data import LABELS  # noqa: E402


def summarize(table: pd.DataFrame) -> pd.DataFrame:
    """Mean, lowest and highest validation accuracy over the seeds."""
    return (
        table.groupby(["method", "n"])["accuracy"]
        .agg(["mean", "min", "max"])
        .round(4)
        .reset_index()
    )


def plot_learning_curve(summary: pd.DataFrame, methods, path) -> None:
    """Validation accuracy against training examples, with the range over seeds."""
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for method in methods:
        part = summary[summary.method == method]
        ax.plot(part["n"], part["mean"], marker="o", label=method)
        ax.fill_between(part["n"], part["min"], part["max"], alpha=0.2)
    ax.set_xticks(sorted(summary["n"].unique()))
    ax.set_xlabel("labelled training examples")
    ax.set_ylabel("validation accuracy")
    ax.set_title("Mean over seeds, shaded from lowest to highest")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(labels, predicted, title, path) -> None:
    """Rows are the true queues, columns the predicted ones."""
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        labels, predicted, labels=range(4), display_labels=LABELS, ax=ax
    )
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
