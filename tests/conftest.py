"""Tiny, offline DistilBERT + tokenizer so the full pipeline can be tested in CI without downloads."""

from __future__ import annotations

import random

import pytest
from transformers import DistilBertConfig, DistilBertForSequenceClassification, DistilBertTokenizerFast

from intentguard.data import Splits

LABELS = ["lost_or_stolen_card", "card_arrival", "exchange_rate"]
TEMPLATES = {
    0: ["i lost my card", "my card was stolen", "someone stole my card please block it", "lost card help"],
    1: ["when will my card arrive", "my card has not arrived", "card delivery is late", "where is my new card"],
    2: ["what is the exchange rate", "exchange rate for euros", "how much is the rate today", "currency exchange rate"],
}


def _make_splits(seed: int = 0) -> Splits:
    rng = random.Random(seed)

    def sample(n):
        xs, ys = [], []
        for _ in range(n):
            y = rng.randrange(3)
            xs.append(rng.choice(TEMPLATES[y]))
            ys.append(y)
        return xs, ys

    (trx, try_), (vax, vay), (tex, tey) = sample(90), sample(24), sample(30)
    return Splits(trx, try_, vax, vay, tex, tey, LABELS)


@pytest.fixture(scope="session")
def splits() -> Splits:
    return _make_splits()


@pytest.fixture(scope="session")
def tiny_base_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("tiny_base")
    words = sorted({w for ts in TEMPLATES.values() for t in ts for w in t.split()})
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *words]
    (d / "vocab.txt").write_text("\n".join(vocab))
    tok = DistilBertTokenizerFast(vocab_file=str(d / "vocab.txt"))
    tok.save_pretrained(d)
    cfg = DistilBertConfig(
        vocab_size=len(vocab),
        dim=32,
        n_layers=2,
        n_heads=2,
        hidden_dim=64,
        max_position_embeddings=64,
        num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id={n: i for i, n in enumerate(LABELS)},
    )
    DistilBertForSequenceClassification(cfg).save_pretrained(d)
    return d
