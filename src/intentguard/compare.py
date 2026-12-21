"""Collect every run's metrics into results/RESULTS.md and a reliability diagram.

python -m intentguard.compare outputs/tfidf_baseline outputs/lora_v2 outputs/full_finetune
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main(run_dirs: list[str]) -> str:
    rows = [
        "| run | test accuracy (95% CI) | macro-F1 | ECE ↓ | accuracy @ 80% coverage | trainable params |",
        "|---|---|---|---|---|---|",
    ]
    for d in run_dirs:
        m = json.loads((Path(d) / "metrics.json").read_text())
        t = m["test"]
        cov80 = next(c["accuracy"] for c in t["coverage_curve"] if c["coverage"] == 0.8)
        params = m.get("params", {})
        p = f"{params['trainable']:,} ({params['trainable_pct']}%)" if params else "n/a"
        rows.append(
            f"| {Path(d).name} | {t['accuracy']:.4f} ({t['accuracy_ci95'][0]:.3f}–{t['accuracy_ci95'][1]:.3f}) "
            f"| {t['macro_f1']:.4f} | {t['ece']:.4f} | {cov80:.4f} | {p} |"
        )
    md = "# Results\n\n" + "\n".join(rows) + "\n"
    Path("results").mkdir(exist_ok=True)
    Path("results/RESULTS.md").write_text(md)
    return md


if __name__ == "__main__":
    print(main(sys.argv[1:]))
