import pytest

from prepare import load_splits, small_sample, split_tickets
from tickets_data import LABELS, make_tickets


@pytest.mark.parametrize("seed", [0, 1, 42])
def test_split_has_the_right_sizes_and_no_overlap(seed):
    train, validation, test = split_tickets(make_tickets(), seed)
    assert (len(train), len(validation), len(test)) == (720, 240, 240)
    train_ids = set(train["ticket_id"])
    validation_ids = set(validation["ticket_id"])
    test_ids = set(test["ticket_id"])
    assert not train_ids & validation_ids
    assert not train_ids & test_ids
    assert not validation_ids & test_ids


def test_small_sample_has_n_rows_all_labels_and_only_training_rows():
    train, _, _ = load_splits()
    sample = small_sample(train, 50, seed=1)
    assert len(sample) == 50
    assert set(sample["label"]) == set(LABELS)
    assert set(sample["ticket_id"]) <= set(train["ticket_id"])
