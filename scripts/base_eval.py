"""Base-model accuracy on the multiplication test set at several difficulties, to pick one in the 30-70% band.

  python scripts/base_eval.py --model Qwen/Qwen3-14B                 # default difficulty sweep, 1 GPU
  python scripts/base_eval.py --summarize                            # table over all models run so far

Summary rows are appended to results/base_eval/summary.jsonl; per-problem rows (with full replies) to
results/base_eval/<model>_<DA>x<DB>.jsonl. Nothing is trained.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import build_pools  # noqa: E402

OUT = Path("results/base_eval")
DEFAULT_DIGITS = ["3x3", "4x3", "4x4", "5x4", "5x5", "6x5"]


def run(model: str, digit_specs: list[str], seed: int) -> None:
    from vllm import LLM

    from src.evalr import evaluate

    name = model.rstrip("/").split("/")[-1]
    llm = LLM(model=model, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.9)
    OUT.mkdir(parents=True, exist_ok=True)
    run_id = f"{time.strftime('%Y%m%d-%H%M%S')}_{name}"
    for spec in digit_specs:
        da, db = map(int, spec.split("x"))
        test = build_pools((da, db), seed=seed)["test"]
        t0 = time.time()
        res = evaluate(llm, test)
        secs = time.time() - t0
        with (OUT / f"{name}_{spec}.jsonl").open("a") as f:
            for r in res.pop("rows"):
                f.write(json.dumps({"run_id": run_id, **r}) + "\n")
        summ = {"run_id": run_id, "model": model, "digits": spec, "seed": seed, "seconds": round(secs, 1), **res}
        with (OUT / "summary.jsonl").open("a") as f:
            f.write(json.dumps(summ) + "\n")
        print(json.dumps(summ))
    summarize()


def summarize() -> None:
    rows = [json.loads(l) for l in open(OUT / "summary.jsonl")]
    latest = {}
    for r in rows:  # last run per (model, digits)
        latest[(r["model"].split("/")[-1], r["digits"])] = r
    models = sorted({m for m, _ in latest})
    specs = sorted({d for _, d in latest}, key=lambda s: tuple(map(int, s.split("x"))))
    print("accuracy % (parse-fail %) on the test set, non-thinking, greedy")
    print("| digits | " + " | ".join(models) + " |")
    print("|---|" + "---|" * len(models))
    for s in specs:
        cells = [f"{100 * latest[(m, s)]['accuracy']:.0f} ({100 * latest[(m, s)]['parse_fail_rate']:.0f})"
                 if (m, s) in latest else "-" for m in models]
        print(f"| {s} | " + " | ".join(cells) + " |")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--digits", nargs="+", default=DEFAULT_DIGITS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    if a.summarize:
        summarize()
    elif a.model:
        run(a.model, a.digits, a.seed)
    else:
        ap.error("give --model or --summarize")


if __name__ == "__main__":
    main()
