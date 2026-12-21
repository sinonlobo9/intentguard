"""Out-of-scope detection.

Banking77 has no "none of the above" class, so a classifier always picks one of 77
intents, even for "what's the weather tomorrow?". Two standard training-free scores
flag such queries:

* maximum softmax probability (MSP; Hendrycks & Gimpel, 2017): low = unfamiliar
* energy score (Liu et al., 2020): -logsumexp(logits); high = unfamiliar

AUROC measures how well a score separates in-scope from out-of-scope queries
(0.5 = chance, 1.0 = perfect).
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def msp(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(z)
    return (p / p.sum(axis=1, keepdims=True)).max(axis=1)


def energy(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / temperature
    m = z.max(axis=1, keepdims=True)
    return -(m.squeeze(1) + np.log(np.exp(z - m).sum(axis=1)))


def ood_auroc(in_logits: np.ndarray, out_logits: np.ndarray) -> dict:
    """Positive class = out-of-scope. Scores are oriented so that higher = more likely out-of-scope."""
    y = np.r_[np.zeros(len(in_logits)), np.ones(len(out_logits))]
    return {
        "auroc_msp": round(float(roc_auc_score(y, -np.r_[msp(in_logits), msp(out_logits)])), 4),
        "auroc_energy": round(float(roc_auc_score(y, np.r_[energy(in_logits), energy(out_logits)])), 4),
        "n_in": int(len(in_logits)),
        "n_out": int(len(out_logits)),
    }


def threshold_at_recall(in_logits: np.ndarray, in_scope_recall: float = 0.95) -> float:
    """Energy threshold that keeps ``in_scope_recall`` of in-scope traffic; above it, treat as out-of-scope."""
    return float(np.quantile(energy(in_logits), in_scope_recall))
