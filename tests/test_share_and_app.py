import json

import gradio as gr
import pytest
import torch

from app import classify
from finetune import fine_tune
from prepare import as_lists, load_splits, small_sample
from share import label_scores, load_classifier, save_model, write_model_card
from tickets_data import LABELS


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    train, validation, _ = load_splits()
    texts, labels = as_lists(small_sample(train, 32, seed=0))
    val_texts, val_labels = as_lists(validation.head(32))
    model, tokenizer, _ = fine_tune(texts, labels, val_texts, val_labels, epochs=1)
    folder = save_model(model, tokenizer, tmp_path_factory.mktemp("model"))
    return model, tokenizer, folder


def test_a_saved_model_loads_and_predicts_the_same(saved):
    model, tokenizer, folder = saved
    text = "My card was billed for a ride I never took."
    scores = label_scores(load_classifier(folder), text)
    batch = tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        logits = model.eval()(**batch).logits[0]
    expected = torch.softmax(logits, -1)
    for i, label in enumerate(LABELS):
        assert scores[label] == pytest.approx(expected[i].item(), abs=1e-4)


def test_model_card_has_the_settings_and_the_headings(saved):
    _, _, folder = saved
    with open("reports/final.json") as f:
        final = json.load(f)
    card = write_model_card(folder, final).read_text()
    assert card.startswith("---\nlicense:")
    assert "base_model: distilbert/distilbert-base-uncased" in card
    for heading in ("Intended use", "Training data", "Results", "Limitations"):
        assert f"## {heading}" in card
    assert "invented" in card


def test_app_scores_every_queue_and_they_sum_to_one(saved):
    _, _, folder = saved
    scores = classify(load_classifier(folder), "The brakes do not work.")
    assert set(scores) == set(LABELS)
    assert sum(scores.values()) == pytest.approx(1.0, abs=1e-4)


def test_app_gives_a_clear_message_for_empty_text(saved):
    _, _, folder = saved
    with pytest.raises(gr.Error, match="Please type a support message"):
        classify(load_classifier(folder), "   ")
