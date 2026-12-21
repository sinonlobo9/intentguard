# IntentGuard

### Banking intent classification that knows when it is unsure: TF-IDF vs. LoRA vs. full fine-tuning, calibration, out-of-scope detection and ONNX serving

**TF-IDF vs. LoRA vs. full fine-tuning of DistilBERT on 77 banking intents, with calibration and a confidence-based hand-off to human agents.**

[![CI](https://github.com/sinonlobo9/intentguard/actions/workflows/ci.yml/badge.svg)](https://github.com/sinonlobo9/intentguard/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

IntentGuard studies a practical problem. A customer-support bot must route messages like *"my card still hasn't arrived"* to one of 77 fine-grained intents, several of which are near-duplicates (`card_arrival` vs. `card_delivery_estimate`). This project asks a practical question: **how much does a fine-tuned transformer actually buy over a strong classical baseline, and can the model tell us when it is unsure?**

## Results

Official Banking77 test set (3,080 queries, 40 per intent). Validation = stratified 10% of the training set; the test set is never used for model selection. Accuracy intervals are 95% bootstrap CIs.

| Model | Test accuracy | Macro-F1 | ECE ↓ | Automatable at 97% accuracy | Trainable params |
|---|---|---|---|---|---|
| TF-IDF word n-grams + LogReg (v1 settings) | 85.8% (84.6–87.1) | 0.857 | 0.438 | 51% of traffic | – |
| **TF-IDF word + char n-grams + LogReg** | **91.2% (90.3–92.2)** | **0.913** | **0.090** | **85% of traffic** | – |
| DistilBERT + LoRA, v1 (original run) | 77.4% | 0.763 | – | – | 797K (1.18%) |
| DistilBERT + LoRA, v1 settings re-run | 77.0% (75.6%–78.6%) | 0.758 | 0.239 | 46% of traffic | 797,261 (1.18%) |
| **DistilBERT + LoRA, v2** (`configs/lora_v2.yaml`) | 93.2% (92.2%–94.1%) | 0.932 | 0.060 | 90% of traffic | 1,976,909 (2.87%) |
| DistilBERT full fine-tune (`configs/full_finetune.yaml`) | 92.8% (92.0%–93.7%) | 0.928 | 0.062 | 90% of traffic | 67,012,685 (100.00%) |
| *Reference: BERT-base fine-tuned (Casanueva et al., 2020)* | *93.66%* | | | | *110M (100%)* |

"Automatable at 97% accuracy" is the share of queries the model can answer on its own if everything below a confidence threshold goes to a human, with that threshold chosen so the automated answers are 97% correct. It is computed on the test set, so in production the threshold should be set on held-out data.

**What this shows.** LoRA v2 reaches 93.2% test accuracy, about 2 points above the strongest TF-IDF baseline and slightly above full fine-tuning (92.8%), while training under 3% of the parameters. The intervals of LoRA v2 and the baseline only just touch, so the gain is real but modest. Re-running the v1 settings reproduces the original under-training (77.0%), which confirms the diagnosis below. All rows were produced with this repository's code: transformer runs on a Colab T4 GPU via `notebooks/run_all_on_colab.ipynb`, single seed each.

## What went wrong in v1, and how v2 fixes it

My first LoRA run scored **77.4%, below the 85.8% TF-IDF baseline trained on the same data.** Rather than hide that, I treated it as the most useful result in the project.

**Diagnosis: the adapters were under-trained.** Validation accuracy rose with every learning-rate increase in the v1 search, and the best value tried was the largest:

| v1 learning rate | 2e-5 | 3e-5 | 5e-5 |
|---|---|---|---|
| validation accuracy | 45.8% | 64.6% | 78.1% |

That pattern means the search stopped before reaching a good learning rate. 2e-5–5e-5 is the usual range for *full* fine-tuning; LoRA adapters start at zero and train far fewer parameters, so they typically need roughly 10× more. v1 also adapted only the query and value projections, with rank 8, for at most 5 epochs.

| Setting | v1 | v2 | Why |
|---|---|---|---|
| Learning rate | 5e-5 | 5e-4, cosine schedule, 6% warm-up | LoRA needs a larger step size |
| Adapted layers | `q_lin`, `v_lin` | all attention + feed-forward layers | more capacity for 77 fine-grained classes |
| Rank | 8 | 16 | same reason |
| Epochs | 5 | up to 15 with early stopping on macro-F1 | v1 was still improving |
| Label smoothing | none | 0.1 | better calibration on near-duplicate intents |
| Max length | 128 | 64 | Banking77 queries are short; halves compute |

I also fixed three engineering bugs from v1: the exported script had a syntax error, the Gradio demo loaded plain DistilBERT instead of the trained adapter (so it predicted at random), and its hard-coded label list did not match the dataset. Labels are now saved next to the model.

**The second lesson** came from the baseline. Adding character n-grams to TF-IDF raised it from 85.8% to 91.2% in 20 seconds of CPU time. A transformer that costs a GPU to train has to beat *that* number, not a weak baseline.

## Beyond accuracy: knowing when to ask a human

Every run reports:

- **Expected calibration error (ECE):** does 90% confidence mean 90% correct? The stronger baseline's ECE fell from 0.44 to 0.09, which is what makes confidence thresholds usable at all.
- **Coverage curve:** accuracy on the most-confident 100/95/90/80/70/50% of queries.
- **Hand-off threshold:** the confidence below which a query goes to a human while the automated answers stay 97% accurate.
- **Top confusions:** in v1 the worst pairs were `card_acceptance → order_physical_card` (19 errors) and `verify_my_identity → why_verify_identity` (19), which are genuinely ambiguous intents.

The Gradio demo exposes the threshold as a slider and shows "route to a human" for low-confidence queries.

## Taking it to production

| Need | What's here |
|---|---|
| Fast CPU inference | `python -m intentguard.export_onnx outputs/lora_v2/model` merges LoRA into the weights, exports to **ONNX**, applies **dynamic int8 quantization**, and benchmarks p50/p95 latency for PyTorch vs. ONNX fp32 vs. ONNX int8, plus how often each agrees with PyTorch. Results go to `outputs/lora_v2/onnx/benchmark.json`. |
| An API | `uvicorn intentguard.serve:app` serves `POST /predict` (batches of up to 64, top-k, hand-off flag, latency). It uses the int8 ONNX model when present, so the **Docker image needs no PyTorch**. |
| "None of the above" | Banking77 has no out-of-scope class, so every query gets one of 77 intents. `banking77/ood.py` adds two training-free scores, **maximum softmax probability** and **energy**, and every run reports how well they separate real banking queries from off-topic ones (AUROC). |
| Sharing the model | `python -m intentguard.hub outputs/lora_v2 --repo you/distilbert-banking77-lora --push` writes a **model card** with the real metrics and pushes the adapter to the Hugging Face Hub. |

**Out-of-scope sanity check (TF-IDF baseline, measured):** on the 3,080 test queries versus 40 hand-written off-topic queries (`data/out_of_scope_sample.txt`), the energy score reaches AUROC 0.993 (MSP: 0.989) and flags 97.5% of off-topic queries while keeping 95% of banking queries. These off-topic queries are easy (weather, recipes, trivia), so this is a sanity check, not a benchmark; the CLINC150 out-of-scope split is the standard test.

**Measured ONNX benchmark (LoRA v2, batch size 1, one CPU thread on Colab):**

| Runtime | Model size | p50 latency | Agrees with PyTorch |
|---|---|---|---|
| PyTorch | – | 55 ms | – |
| ONNX fp32 | 268 MB | 21 ms | 100% |
| ONNX int8 | 67 MB | 10 ms | 100% |

Int8 quantization makes the model 4× smaller and 5.6× faster than PyTorch. Agreement was checked on a small sample of queries; a full test-set comparison is a good next step.

## Quickstart

```bash
git clone https://github.com/sinonlobo9/intentguard.git
cd intentguard
pip install -e ".[dev,demo,tracking]"

pytest -q          # 23 tests: trains a tiny offline model, exports it to ONNX, serves it; ~5 s on CPU
make baseline      # TF-IDF baseline on the real data, about 30 s on CPU
make lora          # LoRA v2 (GPU recommended)
make full          # full fine-tuning
make compare       # writes results/RESULTS.md
make demo          # Gradio app with the hand-off slider
make onnx          # export + quantize + latency benchmark
make serve         # REST API on :8080
```

Data loads from the Hugging Face Hub and falls back to PolyAI's official CSV release if the Hub is unavailable.

## Project structure

```
configs/                 lora_v2.yaml, full_finetune.yaml, lora_v1_reproduce.yaml
src/intentguard/
  config.py              typed, validated YAML config
  data.py                loading + stratified validation split
  baseline.py            TF-IDF word+char n-grams + logistic regression
  modeling.py            LoRA / full fine-tuning model builder
  train.py               Hugging Face Trainer, early stopping, metrics, artifact export
  metrics.py             ECE, coverage curve, hand-off threshold, bootstrap CI, confusions
  predict.py             IntentClassifier (merges LoRA weights for zero-overhead inference)
  export_onnx.py         ONNX export, int8 quantization, latency benchmark
  onnx_runtime.py        torch-free ONNX inference
  serve.py               FastAPI service
  ood.py                 out-of-scope scores (MSP, energy) and AUROC
  hub.py                 model card + Hugging Face Hub upload
  app.py                 Gradio demo
  compare.py             results table
notebooks/               original v1 run + one-click Colab reproduction
results/                 v1 metrics (from the original run), baseline metrics
tests/                   config validation, metrics, full train→save→reload→predict pipeline
```

## Limitations

- Single seed per configuration; differences under about one point are within noise.
- Banking77 has documented label noise (Ying & Thomas, 2022) and no out-of-scope class; the out-of-scope scores here are training-free and were only sanity-checked on easy off-topic queries.
- English only.

## References

- Casanueva et al., 2020. *Efficient Intent Detection with Dual Sentence Encoders.* (Banking77)
- Hu et al., 2021. *LoRA: Low-Rank Adaptation of Large Language Models.*
- Sanh et al., 2019. *DistilBERT, a distilled version of BERT.*
- Guo et al., 2017. *On Calibration of Modern Neural Networks.*

## License

MIT — see [LICENSE](LICENSE). Banking77 is released by PolyAI under CC BY 4.0.
