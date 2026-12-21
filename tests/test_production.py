"""ONNX export + int8 quantization, REST serving, out-of-scope scores and the model card."""

import json

import numpy as np
import pytest

from intentguard.config import Config
from intentguard.ood import energy, msp, ood_auroc, threshold_at_recall
from intentguard.train import train_transformer


@pytest.fixture(scope="module")
def trained_dir(tmp_path_factory, tiny_base_dir, splits):
    out = tmp_path_factory.mktemp("runs")
    cfg = Config(
        run_name="tiny",
        method="full",
        model_name=str(tiny_base_dir),
        learning_rate=1e-3,
        epochs=3,
        batch_size=16,
        output_dir=str(out),
    )
    train_transformer(cfg, splits)
    return cfg.run_dir


def test_onnx_export_quantize_and_benchmark(trained_dir):
    pytest.importorskip("onnxruntime")
    from intentguard.export_onnx import benchmark, export
    from intentguard.onnx_runtime import OnnxIntentClassifier

    onnx_dir = trained_dir / "onnx"
    sizes = export(trained_dir / "model", onnx_dir)
    assert sizes["int8_mb"] < sizes["fp32_mb"]
    texts = ["i lost my card", "exchange rate for euros", "where is my new card"]
    clf = OnnxIntentClassifier(onnx_dir, quantized=False)
    from intentguard.predict import IntentClassifier

    pt = IntentClassifier.from_dir(trained_dir / "model")
    assert np.allclose(
        clf.logits(texts),
        pt.model(**pt.tokenizer(texts, return_tensors="pt", padding=True)).logits.detach().numpy(),
        atol=1e-4,
    )
    res = benchmark(trained_dir / "model", onnx_dir, texts, repeats=1)
    assert res["onnx_fp32"]["agreement_with_pytorch"] == 1.0 and res["onnx_int8"]["p50_ms"] > 0


def test_rest_api(trained_dir, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    import intentguard.serve as serve

    serve.classifier.cache_clear()
    monkeypatch.setenv("INTENTGUARD_MODEL_DIR", str(trained_dir / "model"))
    c = TestClient(serve.app)
    assert c.get("/health").json()["status"] == "ok"
    r = c.post("/predict", json={"texts": ["i lost my card", "exchange rate today"], "top_k": 2}).json()
    assert len(r["predictions"]) == 2 and len(r["predictions"][0]["top_k"]) == 2
    assert c.post("/predict", json={"texts": []}).status_code == 422
    assert c.post("/predict", json={"texts": ["   "]}).status_code == 422
    serve.classifier.cache_clear()


def test_ood_scores():
    confident = np.array([[10.0, 0, 0], [9.0, 0, 0]])
    unsure = np.array([[0.1, 0, 0], [0.0, 0.1, 0]])
    assert (msp(confident) > msp(unsure).max()).all()
    assert (energy(unsure) > energy(confident).max()).all()
    r = ood_auroc(confident, unsure)
    assert r["auroc_msp"] == 1.0 and r["auroc_energy"] == 1.0
    assert energy(confident).min() <= threshold_at_recall(confident, 0.5) <= energy(confident).max()


def test_model_card(trained_dir):
    from intentguard.hub import make_card

    m = json.loads((trained_dir / "metrics.json").read_text()) if (trained_dir / "metrics.json").exists() else None
    if m is None:  # train_transformer returns metrics; main() writes them. Write a minimal file for the card.
        (trained_dir / "metrics.json").write_text(
            json.dumps(
                {
                    "config": {"model_name": "distilbert-base-uncased", "method": "lora"},
                    "params": {"trainable": 1000, "trainable_pct": 1.5},
                    "test": {
                        "accuracy": 0.93,
                        "accuracy_ci95": [0.92, 0.94],
                        "macro_f1": 0.93,
                        "ece": 0.03,
                        "n": 3080,
                        "handoff_for_97pct_accuracy": {"coverage": 0.9},
                    },
                }
            )
        )
    card = make_card(trained_dir, "me/distilbert-banking77-lora")
    assert card.startswith("---") and "datasets: [PolyAI/banking77]" in card and "Accuracy" in card
