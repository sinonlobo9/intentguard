import numpy as np
import pytest

from intentguard.data import stratified_split
from intentguard.metrics import (
    bootstrap_ci,
    coverage_curve,
    expected_calibration_error,
    full_report,
    softmax,
    threshold_for_accuracy,
)


def test_softmax_rows_sum_to_one():
    p = softmax(np.random.default_rng(0).normal(size=(5, 4)))
    assert np.allclose(p.sum(1), 1.0)


def test_ece_is_zero_for_perfectly_calibrated_confident_model():
    probs = np.eye(3)[[0, 1, 2, 0]]
    assert expected_calibration_error(probs, np.array([0, 1, 2, 0])) == pytest.approx(0.0)


def test_ece_detects_overconfidence():
    probs = np.tile([0.99, 0.01], (10, 1))
    labels = np.array([0] * 5 + [1] * 5)  # 50% accurate but 99% confident
    assert expected_calibration_error(probs, labels) == pytest.approx(0.49, abs=1e-6)


def test_coverage_curve_is_monotone_when_confidence_is_informative():
    probs = np.array([[0.9, 0.1], [0.8, 0.2], [0.6, 0.4], [0.55, 0.45]])
    labels = np.array([0, 0, 1, 1])  # the two least confident predictions are wrong
    accs = {c["coverage"]: c["accuracy"] for c in coverage_curve(probs, labels)}
    assert accs[0.5] == 1.0 and accs[1.0] == 0.5


def test_threshold_for_accuracy():
    probs = np.array([[0.9, 0.1], [0.8, 0.2], [0.6, 0.4], [0.55, 0.45]])
    res = threshold_for_accuracy(probs, np.array([0, 0, 1, 1]), 1.0)
    assert res["coverage"] == 0.5 and res["threshold"] == pytest.approx(0.8)


def test_bootstrap_ci_brackets_accuracy():
    y = np.array([0, 1] * 50)
    pred = y.copy()
    pred[:20] = 1 - pred[:20]
    lo, hi = bootstrap_ci(y, pred)
    assert lo < 0.8 < hi


def test_full_report_keys():
    rep = full_report(np.log(np.array([[0.7, 0.3], [0.2, 0.8]])), np.array([0, 0]), ["a", "b"])
    assert rep["accuracy"] == 0.5 and rep["top_confusions"][0] == {"true": "a", "pred": "b", "count": 1}


def test_stratified_split_preserves_class_balance():
    texts = [f"t{i}" for i in range(400)]
    labels = [i % 4 for i in range(400)]
    _, tr_y, va_x, va_y = stratified_split(texts, labels, 0.1, seed=0)
    assert len(va_x) == 40
    assert np.bincount(va_y).tolist() == [10, 10, 10, 10]
    assert len(tr_y) == 360


def test_polyai_csv_loader(tmp_path):
    from intentguard.data import load_polyai_csv

    (tmp_path / "train.csv").write_text("text,category\nI lost my card,lost_or_stolen_card\nrate?,exchange_rate\n")
    (tmp_path / "test.csv").write_text("text,category\nstolen card,lost_or_stolen_card\n")
    tr_x, tr_c, te_x, te_c = load_polyai_csv(str(tmp_path))
    assert tr_c == ["lost_or_stolen_card", "exchange_rate"] and te_x == ["stolen card"]
