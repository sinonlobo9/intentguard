# Serves the int8 ONNX model with FastAPI; no PyTorch in the image.
#   python -m intentguard.export_onnx outputs/lora_v2/model --out outputs/lora_v2/onnx
#   docker build -t intentguard . && docker run -p 8080:8080 intentguard
FROM python:3.11-slim
WORKDIR /app
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 INTENTGUARD_MODEL_DIR=/app/model PYTHONPATH=/app/src
RUN pip install "fastapi>=0.110" "uvicorn>=0.29" "onnxruntime>=1.18" "transformers>=4.44,<5" "numpy>=1.26"
COPY src/intentguard/__init__.py src/intentguard/serve.py src/intentguard/onnx_runtime.py src/intentguard/schema.py src/intentguard/predict.py src/intentguard/
COPY outputs/lora_v2/onnx /app/model
EXPOSE 8080
CMD ["uvicorn", "intentguard.serve:app", "--host", "0.0.0.0", "--port", "8080"]
