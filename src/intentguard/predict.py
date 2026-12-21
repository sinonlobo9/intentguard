"""Inference wrapper used by the CLI, the Gradio app and tests.

python -m intentguard.predict outputs/lora_v2/model "I lost my card"
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

from .schema import Prediction


class IntentClassifier:
    def __init__(self, model, tokenizer, label_names: list[str], handoff_threshold: float = 0.5, max_length: int = 64):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.label_names = label_names
        self.handoff_threshold = handoff_threshold
        self.max_length = max_length

    @classmethod
    def from_dir(cls, path: str | Path, handoff_threshold: float = 0.5) -> IntentClassifier:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        path = Path(path)
        label_names = json.loads((path / "label_names.json").read_text())
        tokenizer = AutoTokenizer.from_pretrained(path)
        if (path / "adapter_config.json").exists():
            from peft import AutoPeftModelForSequenceClassification

            model = AutoPeftModelForSequenceClassification.from_pretrained(path, num_labels=len(label_names))
            model = model.merge_and_unload()  # fold LoRA into the weights: no inference overhead
        else:
            model = AutoModelForSequenceClassification.from_pretrained(path)
        return cls(model, tokenizer, label_names, handoff_threshold)

    @torch.inference_mode()
    def predict(self, texts: list[str], k: int = 3) -> list[Prediction]:
        if not texts:
            return []
        enc = self.tokenizer(texts, truncation=True, max_length=self.max_length, padding=True, return_tensors="pt")
        probs = torch.softmax(self.model(**enc).logits, dim=-1)
        top = probs.topk(min(k, probs.shape[-1]), dim=-1)
        out = []
        for vals, idxs in zip(top.values.tolist(), top.indices.tolist()):
            ranked = [(self.label_names[i], round(v, 4)) for v, i in zip(vals, idxs)]
            out.append(Prediction(ranked[0][0], ranked[0][1], ranked, ranked[0][1] < self.handoff_threshold))
        return out


if __name__ == "__main__":
    clf = IntentClassifier.from_dir(sys.argv[1])
    for p in clf.predict(sys.argv[2:] or ["I lost my card, please freeze it"]):
        print(p)
