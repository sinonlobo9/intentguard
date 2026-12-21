# Changelog

All notable changes to IntentGuard are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-21

First public release. Rebuilt from a course project whose first LoRA run reached 77.4% test accuracy, below its TF-IDF baseline.

### Added

- TF-IDF baseline (91.2% test accuracy), LoRA and full fine-tuning configurations
- Calibration (ECE), coverage curves and confidence-based human hand-off
- Out-of-scope detection with maximum-softmax and energy scores
- ONNX export, int8 quantization, latency benchmark and a torch-free FastAPI service
- Hugging Face Hub model card generation; 23 tests
