"""Export a trained model to ONNX, quantize it to int8, and benchmark CPU latency.

    python -m intentguard.export_onnx outputs/lora_v2/model --out outputs/lora_v2/onnx

LoRA weights are merged first, so the exported graph is a plain DistilBERT classifier.
Dynamic int8 quantization shrinks the linear layers about 4x and usually speeds up CPU
inference; the benchmark reports latency and how often the int8 model agrees with PyTorch.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from .onnx_runtime import OnnxIntentClassifier
from .predict import IntentClassifier

SAMPLE = [
    "I lost my card, please freeze it",
    "My card still hasn't arrived after two weeks",
    "Why was I charged a fee for topping up?",
    "Can I get a virtual card for online shopping?",
    "The exchange rate on my last payment looks wrong",
    "How do I verify my identity?",
    "My transfer is still pending",
    "Can I change my PIN at an ATM?",
]


def export(model_dir: str | Path, out_dir: str | Path, max_length: int = 64) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    clf = IntentClassifier.from_dir(model_dir)
    model = clf.model.eval()
    dummy = clf.tokenizer(["hello world"], return_tensors="pt", padding="max_length", max_length=16, truncation=True)
    fp32 = out / "model.onnx"
    torch.onnx.export(
        model,
        (dummy["input_ids"], dummy["attention_mask"]),
        str(fp32),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "logits": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )
    from onnxruntime.quantization import QuantType, quantize_dynamic

    int8 = out / "model.int8.onnx"
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)
    clf.tokenizer.save_pretrained(out)
    shutil.copy(Path(model_dir) / "label_names.json", out / "label_names.json")
    (out / "export_config.json").write_text(json.dumps({"max_length": max_length}))
    return {"fp32_mb": round(fp32.stat().st_size / 1e6, 2), "int8_mb": round(int8.stat().st_size / 1e6, 2)}


def _bench(fn, texts: list[str], repeats: int) -> dict:
    for t in texts[:2]:
        fn([t])  # warm-up
    times = []
    for _ in range(repeats):
        for t in texts:
            t0 = time.perf_counter()
            fn([t])
            times.append((time.perf_counter() - t0) * 1000)
    return {"p50_ms": round(float(np.percentile(times, 50)), 2), "p95_ms": round(float(np.percentile(times, 95)), 2)}


def benchmark(model_dir: str | Path, onnx_dir: str | Path, texts: list[str] = SAMPLE, repeats: int = 5) -> dict:
    torch.set_num_threads(1)
    pt = IntentClassifier.from_dir(model_dir)
    o32, o8 = OnnxIntentClassifier(onnx_dir, quantized=False), OnnxIntentClassifier(onnx_dir, quantized=True)
    ref = [p.label for p in pt.predict(texts)]
    agree = lambda clf: sum(p.label == r for p, r in zip(clf.predict(texts), ref)) / len(texts)  # noqa: E731
    return {
        "batch_size": 1,
        "threads": 1,
        "pytorch": _bench(pt.predict, texts, repeats),
        "onnx_fp32": {**_bench(o32.predict, texts, repeats), "agreement_with_pytorch": agree(o32)},
        "onnx_int8": {**_bench(o8.predict, texts, repeats), "agreement_with_pytorch": agree(o8)},
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="intentguard.export_onnx")
    ap.add_argument("model_dir")
    ap.add_argument("--out")
    ap.add_argument("--texts", help="optional file with one query per line for agreement/latency")
    args = ap.parse_args(argv)
    out = args.out or str(Path(args.model_dir).parent / "onnx")
    sizes = export(args.model_dir, out)
    texts = Path(args.texts).read_text().splitlines() if args.texts else SAMPLE
    res = {"sizes": sizes, **benchmark(args.model_dir, out, texts)}
    (Path(out) / "benchmark.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
