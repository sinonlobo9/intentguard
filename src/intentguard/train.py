"""Train and evaluate one configuration end to end.

python -m intentguard.train --config configs/lora_v2.yaml
python -m intentguard.train --config configs/full_finetune.yaml
python -m intentguard.train --baseline-only
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from .baseline import baseline_logits, make_baseline
from .config import Config
from .data import Splits, load_banking77
from .metrics import full_report
from .modeling import build_model, count_parameters
from .ood import ood_auroc

OOS_FILE = "data/out_of_scope_sample.txt"


def _oos_texts() -> list[str]:
    from pathlib import Path

    p = Path(OOS_FILE)
    return [t for t in p.read_text().splitlines() if t.strip()] if p.exists() else []


def set_seed(seed: int) -> None:
    import random

    from transformers import set_seed as hf_set_seed

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    hf_set_seed(seed)


def _tokenize(tokenizer, texts, labels, max_length):
    from datasets import Dataset

    ds = Dataset.from_dict({"text": texts, "labels": labels})
    return ds.map(
        lambda b: tokenizer(b["text"], truncation=True, max_length=max_length), batched=True, remove_columns=["text"]
    )


def train_transformer(cfg: Config, splits: Splits, tokenizer=None, base_model=None) -> dict:
    from transformers import (
        AutoTokenizer,
        DataCollatorWithPadding,
        EarlyStoppingCallback,
        Trainer,
        TrainingArguments,
    )

    set_seed(cfg.seed)
    tokenizer = tokenizer or AutoTokenizer.from_pretrained(cfg.model_name)
    model = build_model(cfg, splits.label_names, base=base_model)
    params = count_parameters(model)

    train_ds = _tokenize(tokenizer, splits.train_texts, splits.train_labels, cfg.max_length)
    val_ds = _tokenize(tokenizer, splits.val_texts, splits.val_labels, cfg.max_length)
    test_ds = _tokenize(tokenizer, splits.test_texts, splits.test_labels, cfg.max_length)

    def compute_metrics(p):
        from sklearn.metrics import accuracy_score, f1_score

        pred = np.argmax(p.predictions, axis=1)
        return {"accuracy": accuracy_score(p.label_ids, pred), "macro_f1": f1_score(p.label_ids, pred, average="macro")}

    args = TrainingArguments(
        output_dir=str(cfg.run_dir / "checkpoints"),
        learning_rate=cfg.learning_rate,
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=128,
        weight_decay=cfg.weight_decay,
        warmup_ratio=cfg.warmup_ratio,
        lr_scheduler_type=cfg.scheduler,
        label_smoothing_factor=cfg.label_smoothing,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_steps=50,
        report_to=["tensorboard"] if _has("tensorboard") else [],
        fp16=cfg.fp16 and torch.cuda.is_available(),
        seed=cfg.seed,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=cfg.early_stopping_patience)],
    )
    t0 = time.time()
    trainer.train()
    train_seconds = time.time() - t0

    t0 = time.time()
    test_logits = trainer.predict(test_ds).predictions
    latency_ms = 1000 * (time.time() - t0) / len(test_ds)

    oos = _oos_texts()
    ood = None
    if oos:
        oos_ds = _tokenize(tokenizer, oos, [0] * len(oos), cfg.max_length)
        ood = ood_auroc(test_logits, trainer.predict(oos_ds).predictions)

    final_dir = cfg.run_dir / "model"
    trainer.save_model(str(final_dir))  # LoRA: adapter + saved head only (a few MB)
    tokenizer.save_pretrained(str(final_dir))
    (final_dir / "label_names.json").write_text(json.dumps(splits.label_names))

    return {
        "params": params,
        "train_seconds": round(train_seconds, 1),
        "batched_inference_ms_per_query": round(latency_ms, 3),
        "best_val": trainer.state.best_metric,
        "test": full_report(test_logits, np.array(splits.test_labels), splits.label_names),
        "out_of_scope": ood,
        "log_history": trainer.state.log_history,
    }


def run_baseline(cfg: Config, splits: Splits) -> dict:
    pipe = make_baseline(cfg.seed)
    t0 = time.time()
    pipe.fit(splits.train_texts + splits.val_texts, splits.train_labels + splits.val_labels)
    logits = baseline_logits(pipe, splits.test_texts)
    oos = _oos_texts()
    ood = ood_auroc(pipe.decision_function(splits.test_texts), pipe.decision_function(oos)) if oos else None
    return {
        "train_seconds": round(time.time() - t0, 1),
        "test": full_report(logits, np.array(splits.test_labels), splits.label_names),
        "out_of_scope": ood,
    }


def _has(module: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(module) is not None


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="intentguard.train")
    ap.add_argument("--config", default="configs/lora_v2.yaml")
    ap.add_argument("--baseline-only", action="store_true")
    args = ap.parse_args(argv)

    cfg = Config.from_yaml(args.config) if not args.baseline_only else Config(run_name="tfidf_baseline")
    splits = load_banking77(cfg.dataset_name, cfg.dataset_revision, cfg.val_fraction, cfg.seed)
    result = run_baseline(cfg, splits) if args.baseline_only else train_transformer(cfg, splits)
    result["config"] = cfg.to_dict()

    out = cfg.run_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(result, indent=2, default=str))
    t = result["test"]
    print(
        f"[{cfg.run_name}] test accuracy={t['accuracy']:.4f} "
        f"(95% CI {t['accuracy_ci95'][0]:.4f}-{t['accuracy_ci95'][1]:.4f}) "
        f"macro-F1={t['macro_f1']:.4f} ECE={t['ece']:.4f} -> {out / 'metrics.json'}"
    )


if __name__ == "__main__":
    main()
