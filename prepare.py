"""Split the tickets once, and draw small stratified samples from the training rows."""

import pandas as pd
from sklearn.model_selection import train_test_split

from tickets_data import LABELS, make_tickets

SEED = 42
LABEL2ID = {label: i for i, label in enumerate(LABELS)}


def split_tickets(
    tickets: pd.DataFrame, seed: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """A stratified 60/20/20 split into training, validation and test rows."""
    train, rest = train_test_split(
        tickets, test_size=0.4, stratify=tickets["label"], random_state=seed
    )
    validation, test = train_test_split(
        rest, test_size=0.5, stratify=rest["label"], random_state=seed
    )
    return train, validation, test


def load_splits(seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The 1,200 tickets from make_tickets() with its defaults, split once."""
    return split_tickets(make_tickets(), seed)


def small_sample(train: pd.DataFrame, n: int, seed: int = SEED) -> pd.DataFrame:
    """A stratified sample of n rows, taken from the training rows only."""
    sample, _ = train_test_split(
        train, train_size=n, stratify=train["label"], random_state=seed
    )
    return sample


def as_lists(frame: pd.DataFrame) -> tuple[list[str], list[int]]:
    """The texts and the labels as numbers, the form the models take."""
    return list(frame["text"]), [LABEL2ID[label] for label in frame["label"]]
