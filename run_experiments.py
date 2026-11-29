"""Run every method on the same samples, choose on validation, test once."""

import json
from pathlib import Path

import pandas as pd

from baselines import fit_most_common, fit_tfidf, scores
from evaluate import plot_confusion_matrix, plot_learning_curve, summarize
from finetune import fine_tune, predict_texts
from prepare import as_lists, load_splits, small_sample
from share import save_model

SIZES = (50, 100, 300)
SEEDS = (42, 1, 2)
METHODS = ("most common", "tfidf", "head only", "full fine-tune")
# Chosen on the validation rows with 300 examples and seed 42 (see README).
SETTINGS = {
    "head only": {"head_only": True, "lr": 1e-3, "epochs": 10},
    "full fine-tune": {"head_only": False, "lr": 5e-5, "epochs": 5},
}
REPORTS = Path("reports")


def fit(method, texts, labels, val_texts, val_labels, seed):
    """Train one method on the sampled rows. Returns model, tokenizer and history."""
    if method == "most common":
        return fit_most_common(texts, labels), None, []
    if method == "tfidf":
        return fit_tfidf(texts, labels), None, []
    return fine_tune(
        texts, labels, val_texts, val_labels, seed=seed, **SETTINGS[method]
    )


def predict_with(model, tokenizer, texts) -> list[int]:
    if tokenizer is None:
        return list(model.predict(texts))
    return predict_texts(model, tokenizer, texts)


def run_grid(train, val_texts, val_labels):
    """Every method on the same sample for each size and seed, scored on validation."""
    rows = []
    for seed in SEEDS:
        for n in SIZES:
            texts, labels = as_lists(small_sample(train, n, seed))
            for method in METHODS:
                model, tokenizer, _ = fit(
                    method, texts, labels, val_texts, val_labels, seed
                )
                result = scores(val_labels, predict_with(model, tokenizer, val_texts))
                rows.append({"n": n, "seed": seed, "method": method, **result})
                print(n, seed, method, result, flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    train, validation, test = load_splits()
    val_texts, val_labels = as_lists(validation)

    table = run_grid(train, val_texts, val_labels)
    table.to_csv(REPORTS / "results.csv", index=False)
    summary = summarize(table)
    plot_learning_curve(summary, METHODS, REPORTS / "learning_curve.png")

    # Choose on validation: the best mean accuracy at the largest size.
    largest = summary[summary.n == max(SIZES)].set_index("method")["mean"]
    chosen = str(largest.idxmax())
    print("chosen on validation:", chosen)

    # Test once: the chosen method and both baselines, on the same sampled rows.
    texts, labels = as_lists(small_sample(train, max(SIZES), SEEDS[0]))
    test_texts, test_labels = as_lists(test)
    own_texts, own_labels = as_lists(pd.read_csv("data/own_messages.csv"))
    final = {
        "n": max(SIZES),
        "seed": SEEDS[0],
        "chosen": chosen,
        "settings": SETTINGS,
        "validation_mean": largest.to_dict(),
        "test": {},
        "own_messages": {},
    }
    baselines = [m for m in ("tfidf", "most common") if m != chosen]
    for method in [chosen] + baselines:
        model, tokenizer, _ = fit(
            method, texts, labels, val_texts, val_labels, SEEDS[0]
        )
        test_predicted = predict_with(model, tokenizer, test_texts)
        own_predicted = predict_with(model, tokenizer, own_texts)
        final["test"][method] = scores(test_labels, test_predicted)
        final["own_messages"][method] = scores(own_labels, own_predicted)
        if method == chosen:
            plot_confusion_matrix(
                test_labels,
                test_predicted,
                f"{chosen}, test rows",
                REPORTS / "confusion_matrix.png",
            )
            if tokenizer is not None:
                save_model(model, tokenizer, "model")
    with open(REPORTS / "final.json", "w") as f:
        json.dump(final, f, indent=2)
    print(json.dumps(final, indent=2))


if __name__ == "__main__":
    main()
