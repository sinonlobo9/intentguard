"""Production-style REST API.

    INTENTGUARD_MODEL_DIR=outputs/lora_v2/onnx uvicorn intentguard.serve:app --port 8080
    curl -X POST localhost:8080/predict -H 'content-type: application/json' -d '{"texts": ["I lost my card"]}'

Serves the int8 ONNX model when the directory contains one (no PyTorch needed), otherwise
the PyTorch model. Low-confidence predictions are flagged for human hand-off.
"""

from __future__ import annotations

import os
import time
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="IntentGuard API", version="1.0.0")


@lru_cache(maxsize=1)
def classifier():
    d = Path(os.getenv("INTENTGUARD_MODEL_DIR", "outputs/lora_v2/onnx"))
    threshold = float(os.getenv("HANDOFF_THRESHOLD", "0.5"))
    if (d / "model.int8.onnx").exists():
        from .onnx_runtime import OnnxIntentClassifier

        return OnnxIntentClassifier(d, quantized=True, handoff_threshold=threshold)
    from .predict import IntentClassifier

    return IntentClassifier.from_dir(d, handoff_threshold=threshold)


class PredictRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=64)
    top_k: int = Field(3, ge=1, le=10)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "backend": type(classifier()).__name__}


@app.post("/predict")
def predict(req: PredictRequest) -> dict:
    if any(not t.strip() or len(t) > 512 for t in req.texts):
        raise HTTPException(422, "each text must be non-empty and at most 512 characters")
    t0 = time.perf_counter()
    preds = classifier().predict(req.texts, k=req.top_k)
    return {
        "predictions": [
            {"intent": p.label, "confidence": p.confidence, "needs_human": p.needs_human, "top_k": p.top_k}
            for p in preds
        ],
        "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
    }
