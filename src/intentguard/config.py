"""Experiment configuration (YAML-backed dataclass)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml


@dataclass
class LoraSettings:
    r: int = 16
    alpha: int = 32
    dropout: float = 0.1
    target_modules: list[str] = field(default_factory=lambda: ["q_lin", "k_lin", "v_lin", "out_lin", "lin1", "lin2"])


@dataclass
class Config:
    run_name: str = "lora_v2"
    method: str = "lora"  # "lora" | "full"
    model_name: str = "distilbert-base-uncased"
    dataset_name: str = "PolyAI/banking77"
    dataset_revision: str | None = None  # pin a commit hash for exact reproducibility
    max_length: int = 64
    val_fraction: float = 0.1
    seed: int = 42

    learning_rate: float = 5e-4
    epochs: int = 15
    batch_size: int = 32
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    scheduler: str = "cosine"
    label_smoothing: float = 0.1
    early_stopping_patience: int = 3
    fp16: bool = True  # ignored on CPU

    lora: LoraSettings = field(default_factory=LoraSettings)
    output_dir: str = "outputs"

    @classmethod
    def from_yaml(cls, path: str | Path) -> Config:
        raw = yaml.safe_load(Path(path).read_text()) or {}
        lora = LoraSettings(**raw.pop("lora", {}))
        unknown = set(raw) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        cfg = cls(**raw, lora=lora)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.method not in {"lora", "full"}:
            raise ValueError(f"method must be 'lora' or 'full', got {self.method!r}")
        if not 0 < self.val_fraction < 0.5:
            raise ValueError("val_fraction must be in (0, 0.5)")
        if self.learning_rate <= 0 or self.epochs <= 0:
            raise ValueError("learning_rate and epochs must be positive")

    @property
    def run_dir(self) -> Path:
        return Path(self.output_dir) / self.run_name

    def to_dict(self) -> dict:
        return asdict(self)
