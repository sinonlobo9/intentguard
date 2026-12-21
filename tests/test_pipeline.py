"""End-to-end: train a tiny model with LoRA and full fine-tuning, save, reload, predict."""

import json

import numpy as np
import pytest

from intentguard.baseline import baseline_logits, make_baseline
from intentguard.config import Config, LoraSettings
from intentguard.modeling import build_model, count_parameters
from intentguard.predict import IntentClassifier
from intentguard.train import train_transformer


def _cfg(tmp_path, base_dir, method):
    return Config(
        run_name=f"tiny_{method}",
        method=method,
        model_name=str(base_dir),
        learning_rate=5e-3 if method == "lora" else 1e-3,
        epochs=3,
        batch_size=16,
        early_stopping_patience=5,
        output_dir=str(tmp_path),
        lora=LoraSettings(r=4, alpha=8, target_modules=["q_lin", "v_lin"]),
    )


def test_lora_trains_only_adapters_and_head(tmp_path, tiny_base_dir, splits):
    model = build_model(_cfg(tmp_path, tiny_base_dir, "lora"), splits.label_names)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert any("lora_A" in n for n in trainable)
    assert any("pre_classifier" in n for n in trainable) and any("classifier" in n for n in trainable)
    assert not any("word_embeddings" in n for n in trainable)
    assert count_parameters(model)["trainable_pct"] < 100


@pytest.mark.parametrize("method", ["lora", "full"])
def test_train_save_reload_predict(tmp_path, tiny_base_dir, splits, method):
    cfg = _cfg(tmp_path, tiny_base_dir, method)
    result = train_transformer(cfg, splits)
    assert set(result["test"]) >= {"accuracy", "macro_f1", "ece", "coverage_curve"}
    assert np.isfinite(result["test"]["nll"])

    model_dir = cfg.run_dir / "model"
    assert json.loads((model_dir / "label_names.json").read_text()) == splits.label_names
    assert (model_dir / "adapter_config.json").exists() == (method == "lora")

    clf = IntentClassifier.from_dir(model_dir, handoff_threshold=0.0)
    preds = clf.predict(["i lost my card", "exchange rate for euros"], k=2)
    assert len(preds) == 2 and len(preds[0].top_k) == 2
    assert preds[0].label in splits.label_names and not preds[0].needs_human
    assert clf.predict([]) == []


def test_handoff_flag(tmp_path, tiny_base_dir, splits):
    cfg = _cfg(tmp_path, tiny_base_dir, "full")
    train_transformer(cfg, splits)
    clf = IntentClassifier.from_dir(cfg.run_dir / "model", handoff_threshold=1.01)
    assert clf.predict(["lost card help"])[0].needs_human


def test_baseline_learns_toy_task(splits):
    pipe = make_baseline().fit(splits.train_texts, splits.train_labels)
    logits = baseline_logits(pipe, splits.test_texts)
    assert (logits.argmax(1) == np.array(splits.test_labels)).mean() > 0.9
