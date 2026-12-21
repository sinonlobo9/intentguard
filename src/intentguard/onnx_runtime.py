"""ONNX Runtime inference (no PyTorch dependency), used by the REST API and the Docker image."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .schema import Prediction


class OnnxIntentClassifier:
    """Same interface as IntentClassifier, backed by ONNX Runtime (no PyTorch needed at serving time)."""

    def __init__(self, onnx_dir: str | Path, quantized: bool = True, handoff_threshold: float = 0.5) -> None:
        import onnxruntime as ort
        from transformers import AutoTokenizer

        d = Path(onnx_dir)
        self.session = ort.InferenceSession(
            str(d / ("model.int8.onnx" if quantized else "model.onnx")), providers=["CPUExecutionProvider"]
        )
        self.tokenizer = AutoTokenizer.from_pretrained(d)
        self.label_names = json.loads((d / "label_names.json").read_text())
        self.max_length = json.loads((d / "export_config.json").read_text())["max_length"]
        self.handoff_threshold = handoff_threshold

    def logits(self, texts: list[str]) -> np.ndarray:
        enc = self.tokenizer(texts, truncation=True, max_length=self.max_length, padding=True, return_tensors="np")
        return self.session.run(
            ["logits"],
            {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)},
        )[0]

    def predict(self, texts: list[str], k: int = 3):
        if not texts:
            return []
        z = self.logits(texts)
        p = np.exp(z - z.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        out = []
        for row in p:
            idx = np.argsort(-row)[:k]
            ranked = [(self.label_names[i], round(float(row[i]), 4)) for i in idx]
            out.append(Prediction(ranked[0][0], ranked[0][1], ranked, ranked[0][1] < self.handoff_threshold))
        return out
