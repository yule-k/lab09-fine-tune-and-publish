import pytest
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from finetune import MODEL, encode, evaluate, fine_tune, freeze_body
from prepare import as_lists, load_splits, small_sample


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(MODEL)


@pytest.fixture(scope="module")
def tiny():
    train, validation, _ = load_splits()
    texts, labels = as_lists(small_sample(train, 32, seed=0))
    val_texts, val_labels = as_lists(validation.head(32))
    return texts, labels, val_texts, val_labels


def test_tokenization_truncates_long_messages_and_keeps_labels(tokenizer):
    long_text = "the brakes on my bike do not work at all " * 20
    rows = encode(tokenizer, [long_text, "flat tire"], [1, 3], max_length=64)
    assert len(rows[0]["input_ids"]) == 64
    assert len(rows[1]["input_ids"]) < 64
    assert [row["labels"] for row in rows] == [1, 3]


def test_freezing_leaves_only_the_head_trainable():
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=4)
    trainable = freeze_body(model)
    assert trainable == 768 * 768 + 768 + 768 * 4 + 4
    assert all(not p.requires_grad for p in model.distilbert.parameters())


def test_head_only_training_leaves_the_body_unchanged(tiny):
    before = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=4)
    model, _, _ = fine_tune(*tiny, head_only=True, epochs=1, lr=1e-3)
    a = before.distilbert.transformer.layer[5].ffn.lin1.weight
    b = model.distilbert.transformer.layer[5].ffn.lin1.weight
    assert torch.equal(a, b)


def test_full_fine_tuning_changes_the_body(tiny):
    before = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=4)
    model, _, _ = fine_tune(*tiny, epochs=1)
    a = before.distilbert.transformer.layer[5].ffn.lin1.weight
    b = model.distilbert.transformer.layer[5].ffn.lin1.weight
    assert not torch.equal(a, b)


def test_same_seed_repeats_the_run(tiny):
    first = fine_tune(*tiny, epochs=1, seed=3)[2][0]["train_loss"]
    second = fine_tune(*tiny, epochs=1, seed=3)[2][0]["train_loss"]
    assert first == second


def test_can_memorize_a_small_batch(tiny):
    texts, labels, _, _ = tiny
    model, tok, _ = fine_tune(
        texts[:16], labels[:16], texts[:16], labels[:16], epochs=8, lr=1e-4
    )
    assert evaluate(model, tok, texts[:16], labels[:16])["accuracy"] >= 0.95
