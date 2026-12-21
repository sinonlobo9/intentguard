"""Metrics beyond accuracy: calibration, selective prediction and bootstrap intervals.

A banking assistant should know when it is unsure and hand the query to a human.
Expected calibration error (ECE) measures whether confidence can be trusted;
the coverage curve shows how much traffic can be automated at a target accuracy.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (conf > lo) & (conf <= hi)
        if in_bin.any():
            ece += in_bin.mean() * abs(correct[in_bin].mean() - conf[in_bin].mean())
    return float(ece)


def coverage_curve(probs: np.ndarray, labels: np.ndarray) -> list[dict]:
    """Accuracy of the predictions kept when only the most confident fraction is automated."""
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    order = np.argsort(-conf)
    out = []
    for cov in (1.0, 0.95, 0.9, 0.8, 0.7, 0.5):
        k = max(1, int(round(cov * len(order))))
        kept = order[:k]
        out.append({"coverage": cov, "accuracy": float(correct[kept].mean()), "threshold": float(conf[kept].min())})
    return out


def threshold_for_accuracy(probs: np.ndarray, labels: np.ndarray, target: float) -> dict:
    """Lowest confidence threshold whose automated subset reaches ``target`` accuracy."""
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == labels).astype(float)
    order = np.argsort(-conf)
    running = np.cumsum(correct[order]) / np.arange(1, len(order) + 1)
    ok = np.flatnonzero(running >= target)
    if len(ok) == 0:
        return {"target": target, "threshold": None, "coverage": 0.0}
    k = int(ok.max()) + 1
    return {"target": target, "threshold": float(conf[order[k - 1]]), "coverage": k / len(order)}


def bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y_true), size=(n, len(y_true)))
    accs = (y_true[idx] == y_pred[idx]).mean(axis=1)
    lo, hi = np.percentile(accs, [2.5, 97.5])
    return float(lo), float(hi)


def top_confusions(y_true: np.ndarray, y_pred: np.ndarray, names: list[str], k: int = 10) -> list[dict]:
    pairs = Counter((int(t), int(p)) for t, p in zip(y_true, y_pred) if t != p)
    return [{"true": names[t], "pred": names[p], "count": c} for (t, p), c in pairs.most_common(k)]


def full_report(logits: np.ndarray, labels: np.ndarray, names: list[str]) -> dict:
    labels = np.asarray(labels)
    probs = softmax(logits)
    pred = probs.argmax(axis=1)
    lo, hi = bootstrap_ci(labels, pred)
    nll = float(-np.log(probs[np.arange(len(labels)), labels] + 1e-12).mean())
    return {
        "n": int(len(labels)),
        "accuracy": float(accuracy_score(labels, pred)),
        "accuracy_ci95": [lo, hi],
        "macro_f1": float(f1_score(labels, pred, average="macro")),
        "nll": nll,
        "ece": expected_calibration_error(probs, labels),
        "coverage_curve": coverage_curve(probs, labels),
        "handoff_for_97pct_accuracy": threshold_for_accuracy(probs, labels, 0.97),
        "top_confusions": top_confusions(labels, pred, names),
    }
