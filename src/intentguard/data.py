"""Loading Banking77 and building a stratified validation split.

The official test split is never used for model selection.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import train_test_split


@dataclass
class Splits:
    train_texts: list[str]
    train_labels: list[int]
    val_texts: list[str]
    val_labels: list[int]
    test_texts: list[str]
    test_labels: list[int]
    label_names: list[str]

    @property
    def num_labels(self) -> int:
        return len(self.label_names)


def stratified_split(
    texts: list[str], labels: list[int], val_fraction: float, seed: int
) -> tuple[list[str], list[int], list[str], list[int]]:
    tr_x, va_x, tr_y, va_y = train_test_split(texts, labels, test_size=val_fraction, stratify=labels, random_state=seed)
    return list(tr_x), list(tr_y), list(va_x), list(va_y)


POLYAI_CSV = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data"


def load_polyai_csv(base: str = POLYAI_CSV) -> tuple[list[str], list[str], list[str], list[str]]:
    """Official CSV release (URL or local directory): train/test texts and category names."""
    import pandas as pd

    tr, te = pd.read_csv(f"{base}/train.csv"), pd.read_csv(f"{base}/test.csv")
    return list(tr["text"]), list(tr["category"]), list(te["text"]), list(te["category"])


def load_banking77(dataset_name: str, revision: str | None, val_fraction: float, seed: int) -> Splits:
    """Load from the Hugging Face Hub; fall back to PolyAI's official CSVs if the Hub is unavailable."""
    try:
        from datasets import load_dataset

        try:
            ds = load_dataset(dataset_name, revision=revision)
        except Exception:  # script-based copies of the dataset need the auto-converted parquet branch
            ds = load_dataset(dataset_name, revision="refs/convert/parquet")
        label_names = list(ds["train"].features["label"].names)
        tr_texts, tr_labels = list(ds["train"]["text"]), list(ds["train"]["label"])
        te_texts, te_labels = list(ds["test"]["text"]), list(ds["test"]["label"])
    except Exception:
        tr_texts, tr_cats, te_texts, te_cats = load_polyai_csv()
        label_names = sorted(set(tr_cats))
        idx = {n: i for i, n in enumerate(label_names)}
        tr_labels, te_labels = [idx[c] for c in tr_cats], [idx[c] for c in te_cats]

    tr_x, tr_y, va_x, va_y = stratified_split(tr_texts, tr_labels, val_fraction, seed)
    return Splits(tr_x, tr_y, va_x, va_y, te_texts, te_labels, label_names)


def label_distribution(labels: list[int], num_labels: int) -> np.ndarray:
    return np.bincount(np.asarray(labels), minlength=num_labels)
