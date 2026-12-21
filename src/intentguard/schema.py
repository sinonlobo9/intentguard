"""Torch-free types shared by PyTorch and ONNX inference."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Prediction:
    label: str
    confidence: float
    top_k: list[tuple[str, float]]
    needs_human: bool
