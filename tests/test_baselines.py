from baselines import fit_most_common, fit_tfidf, scores
from prepare import as_lists, load_splits, small_sample


def test_tfidf_beats_the_most_common_label_on_validation():
    train, validation, _ = load_splits()
    train_texts, train_labels = as_lists(small_sample(train, 100))
    val_texts, val_labels = as_lists(validation)
    most_common = fit_most_common(train_texts, train_labels)
    tfidf = fit_tfidf(train_texts, train_labels)
    most_common_scores = scores(val_labels, most_common.predict(val_texts))
    tfidf_scores = scores(val_labels, tfidf.predict(val_texts))
    assert tfidf_scores["accuracy"] > most_common_scores["accuracy"]
