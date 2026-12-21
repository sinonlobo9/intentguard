"""Model construction for LoRA and full fine-tuning."""

from __future__ import annotations

from torch import nn
from transformers import AutoModelForSequenceClassification, PreTrainedModel

from .config import Config


def count_parameters(model: nn.Module) -> dict:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {"trainable": trainable, "total": total, "trainable_pct": round(100 * trainable / total, 3)}


def apply_lora(model: PreTrainedModel, cfg: Config) -> nn.Module:
    from peft import LoraConfig, TaskType, get_peft_model

    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=cfg.lora.r,
        lora_alpha=cfg.lora.alpha,
        lora_dropout=cfg.lora.dropout,
        target_modules=cfg.lora.target_modules,
        # The classification head is randomly initialised, so it must be trained in full.
        modules_to_save=["pre_classifier", "classifier"],
    )
    return get_peft_model(model, lora_cfg)


def build_model(cfg: Config, label_names: list[str], base: PreTrainedModel | None = None) -> nn.Module:
    """``base`` lets tests inject a tiny randomly initialised model instead of downloading one."""
    id2label = dict(enumerate(label_names))
    if base is None:
        base = AutoModelForSequenceClassification.from_pretrained(
            cfg.model_name,
            num_labels=len(label_names),
            id2label=id2label,
            label2id={v: k for k, v in id2label.items()},
        )
    return apply_lora(base, cfg) if cfg.method == "lora" else base
