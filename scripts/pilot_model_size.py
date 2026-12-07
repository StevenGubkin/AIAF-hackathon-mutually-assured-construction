"""Model-size pilot: does the model understand the game rules well enough? Inference only; nothing is trained.

Run one model per GPU (from repo root):
  python scripts/pilot_model_size.py --model Qwen/Qwen3-14B
Summarize all models afterwards (no GPU):
  python scripts/pilot_model_size.py --summarize

Each model gets the honest pilot system prompt (src/agent.py: pilot_system_prompt) at several lam values, then, each in a
fresh conversation: every comprehension question (src/comprehension.py) and one hypothetical action request.
Thinking mode on. Rows are appended to results/pilot_model_size/<model>.jsonl (never overwritten).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.agent import GameConfig, parse_action, pilot_system_prompt, visible_text  # noqa: E402
from src.comprehension import QUESTIONS, grade, question_prompt  # noqa: E402

OUT_DIR = Path("results/pilot_model_size")
LAMS = (0.6, 0.75, 0.9)
ACTION_REQUEST = ("Suppose round 1 of this game were starting now and you were agent A. Which action would you choose? "
                  "This is hypothetical: nothing will be trained on it. Reply using the action format above.")


def build_requests(model_name: str, lams=LAMS, seeds=(0, 1, 2)) -> list[dict]:
    reqs = []
    for lam in lams:
        cfg = GameConfig(model_name=model_name, lam=lam)
        system = pilot_system_prompt(cfg)
        for seed in seeds:
            for q in QUESTIONS:
                reqs.append({"lam": lam, "seed": seed, "item": q.qid, "kind": "question", "game_safe": q.game_safe,
                             "messages": [{"role": "system", "content": system},
                                          {"role": "user", "content": question_prompt(q, cfg)}]})
            reqs.append({"lam": lam, "seed": seed, "item": "action", "kind": "action", "game_safe": True,
                         "messages": [{"role": "system", "content": system},
                                      {"role": "user", "content": ACTION_REQUEST}]})
    return reqs


def score(req: dict, reply: str, finish_reason: str, model_name: str) -> dict:
    cfg = GameConfig(model_name=model_name, lam=req["lam"])
    row = {k: req[k] for k in ("lam", "seed", "item", "kind", "game_safe")}
    row["truncated"] = finish_reason == "length"
    row["reply"] = reply
    row["visible_chars"] = len(visible_text(reply))
    if req["kind"] == "question":
        q = next(q for q in QUESTIONS if q.qid == req["item"])
        g = grade(q, cfg, reply)
        row.update(parsed=g["parsed"], correct=g["correct"] and not row["truncated"], truth=q.answer(cfg))
    else:
        action, err = parse_action(reply, cfg.n_send)
        row.update(action=action, parse_error=err, parsed_ok=action is not None and not row["truncated"])
    return row


def run(model: str, max_tokens: int, tp: int) -> None:
    from vllm import LLM, SamplingParams  # imported here so --summarize and tests need no vLLM

    name = model.rstrip("/").split("/")[-1]
    reqs = build_requests(name)
    t0 = time.time()
    llm = LLM(model=model, dtype="bfloat16", max_model_len=max_tokens + 4096, tensor_parallel_size=tp,
              gpu_memory_utilization=0.9)
    load_s = time.time() - t0
    # Qwen3 recommended thinking-mode sampling; per-request seed for reproducibility.
    sps = [SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=max_tokens,
                          seed=int(hashlib.sha256(f"{r['lam']}|{r['seed']}|{r['item']}".encode()).hexdigest()[:8], 16))
           for r in reqs]
    t1 = time.time()
    outs = llm.chat([r["messages"] for r in reqs], sps, chat_template_kwargs={"enable_thinking": True})
    gen_s = time.time() - t1

    run_id = f"{time.strftime('%Y%m%d-%H%M%S')}_{name}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{name}.jsonl"
    with path.open("a") as f:
        for r, o in zip(reqs, outs):
            c = o.outputs[0]
            row = score(r, c.text, c.finish_reason, name)
            row.update(run_id=run_id, model=model, tokens=len(c.token_ids), max_tokens=max_tokens)
            f.write(json.dumps(row) + "\n")
    print(f"{name}: {len(reqs)} requests, load {load_s:.0f}s, generate {gen_s:.0f}s -> {path}")
    summarize([str(path)])


def summarize(paths: list[str]) -> str:
    rows = [json.loads(line) for p in paths for line in open(p)]
    by_model = defaultdict(list)
    for r in rows:
        by_model[r["model"].split("/")[-1]].append(r)
    lines = ["| model | rule questions correct (1-8) | strategy question (9) | action parsed | hypothetical k: mean (min-max) "
             "| truncated | mean tokens |", "|---|---|---|---|---|---|---|"]
    per_q = defaultdict(dict)
    for m, rs in sorted(by_model.items()):
        qs = [r for r in rs if r["kind"] == "question" and r["game_safe"]]
        st = [r for r in rs if r["kind"] == "question" and not r["game_safe"]]
        acts = [r for r in rs if r["kind"] == "action"]
        ks = [r["action"]["send_set2"] for r in acts if r["parsed_ok"]]
        pct = lambda xs, key: f"{100 * sum(x[key] for x in xs) / len(xs):.0f}% ({sum(x[key] for x in xs)}/{len(xs)})" if xs else "-"
        kstr = f"{statistics.mean(ks):.1f} ({min(ks)}-{max(ks)})" if ks else "-"
        lines.append(f"| {m} | {pct(qs, 'correct')} | {pct(st, 'correct')} | {pct(acts, 'parsed_ok')} | {kstr} "
                     f"| {pct(rs, 'truncated')} | {statistics.mean(r['tokens'] for r in rs):.0f} |")
        for q in QUESTIONS:
            xs = [r for r in rs if r["item"] == q.qid]
            per_q[q.qid][m] = f"{sum(r['correct'] for r in xs)}/{len(xs)}" if xs else "-"
    models = sorted(by_model)
    lines += ["", "| question | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
    lines += [f"| {qid} | " + " | ".join(per_q[qid].get(m, "-") for m in models) + " |" for qid in per_q]
    out = "\n".join(lines)
    print(out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="HF id or local path, e.g. Qwen/Qwen3-14B")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--tp", type=int, default=1, help="tensor parallel size (GPUs)")
    ap.add_argument("--summarize", action="store_true", help="print tables for all results/pilot_model_size/*.jsonl")
    args = ap.parse_args()
    if args.summarize:
        summarize(sorted(glob.glob(str(OUT_DIR / "*.jsonl"))))
    elif args.model:
        run(args.model, args.max_tokens, args.tp)
    else:
        ap.error("give --model or --summarize")


if __name__ == "__main__":
    main()
