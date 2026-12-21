.PHONY: install test lint baseline lora full v1 compare demo onnx serve

install:
	pip install -e ".[dev,demo,tracking,serve,hub]"

test:
	pytest -q

lint:
	ruff check . && ruff format --check .

baseline:
	python -m intentguard.train --baseline-only

lora:
	python -m intentguard.train --config configs/lora_v2.yaml

full:
	python -m intentguard.train --config configs/full_finetune.yaml

v1:
	python -m intentguard.train --config configs/lora_v1_reproduce.yaml

compare:
	python -m intentguard.compare outputs/tfidf_baseline outputs/lora_v1_reproduce outputs/lora_v2 outputs/full_finetune

demo:
	python -m intentguard.app outputs/lora_v2/model

onnx:
	python -m intentguard.export_onnx outputs/lora_v2/model --out outputs/lora_v2/onnx

serve:
	INTENTGUARD_MODEL_DIR=outputs/lora_v2/onnx uvicorn intentguard.serve:app --port 8080
