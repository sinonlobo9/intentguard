"""Write a Hugging Face model card from a run's metrics, and optionally push the model to the Hub.

python -m intentguard.hub outputs/lora_v2 --repo your-name/distilbert-banking77-lora       # card only
python -m intentguard.hub outputs/lora_v2 --repo your-name/distilbert-banking77-lora --push
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

CARD = """---
license: mit
base_model: {base}
datasets: [PolyAI/banking77]
language: [en]
pipeline_tag: text-classification
tags: [intent-classification, banking, {method}, peft]
model-index:
- name: {name}
  results:
  - task: {{type: text-classification}}
    dataset: {{name: Banking77, type: PolyAI/banking77, split: test}}
    metrics:
    - {{type: accuracy, value: {acc:.4f}}}
    - {{type: f1, name: macro-F1, value: {f1:.4f}}}
---

# {name}

`{base}` fine-tuned with **{method}** on Banking77 (77 customer-support intents).

| Metric (official test set, n={n}) | Value |
|---|---|
| Accuracy (95% bootstrap CI) | {acc:.2%} ({lo:.2%}–{hi:.2%}) |
| Macro-F1 | {f1:.4f} |
| Expected calibration error | {ece:.4f} |
| Share of traffic automatable at 97% accuracy | {cov:.0%} |
| Trainable parameters | {trainable} |

Training code, configuration and evaluation: https://github.com/{gh}

## Intended use and limitations

Routing English banking-support messages. It always predicts one of the 77 intents; use the
confidence-based hand-off and an out-of-scope score before automating anything. Banking77 contains
some label noise, and this model has not been evaluated for fairness across customer groups.
"""


def make_card(run_dir: str | Path, repo: str, github: str = "sinonlobo9/intentguard") -> str:
    m = json.loads((Path(run_dir) / "metrics.json").read_text())
    t, cfg = m["test"], m["config"]
    params = m.get("params", {})
    return CARD.format(
        base=cfg["model_name"],
        method="LoRA" if cfg["method"] == "lora" else "full fine-tuning",
        name=repo.split("/")[-1],
        acc=t["accuracy"],
        lo=t["accuracy_ci95"][0],
        hi=t["accuracy_ci95"][1],
        f1=t["macro_f1"],
        ece=t["ece"],
        n=t["n"],
        cov=t["handoff_for_97pct_accuracy"]["coverage"],
        trainable=f"{params['trainable']:,} ({params['trainable_pct']}%)" if params else "n/a",
        gh=github,
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="intentguard.hub")
    ap.add_argument("run_dir")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--push", action="store_true")
    args = ap.parse_args(argv)
    card = make_card(args.run_dir, args.repo)
    model_dir = Path(args.run_dir) / "model"
    (model_dir / "README.md").write_text(card)
    print(f"wrote {model_dir / 'README.md'}")
    if args.push:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(args.repo, exist_ok=True)
        api.upload_folder(folder_path=str(model_dir), repo_id=args.repo)
        print(f"pushed to https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()
