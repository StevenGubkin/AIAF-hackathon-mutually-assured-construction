# base-eval, 2026-12-07 18:16 (UTC-3)

**Status: OK**, all three models, with two findings to read before choosing a difficulty:

1. **No model lands in the 30-70% band** at any of the six difficulties once Qwen3-32B is graded fairly. The hardest one (6x5)
   gives 72% (8B), 75% (14B) and 83% (32B, lenient). Harder problems (more digits) look necessary.
2. **Qwen3-32B's low official scores are a grader artefact.** It writes its final line in LaTeX, `\text{Answer: } 2269321730`,
   which `src/data.py: grade()`'s `Answer: <int>` pattern does not match: 43-72% "parse failures" at 4x4 and above, nearly all
   with the correct number. Re-graded leniently (see below) it is the most accurate of the three. The 8B/14B parse failures are
   different: replies that hit the 2048-token cap repeating `\ \ \ ...` (14B: every parse failure is a truncation).

## What

```
python scripts/base_eval.py --model Qwen/Qwen3-8B     # Slurm 23708, 5 min 12 s
python scripts/base_eval.py --model Qwen/Qwen3-14B    # Slurm 23709, 6 min 2 s
python scripts/base_eval.py --model Qwen/Qwen3-32B    # Slurm 23710, 7 min 56 s
python scripts/base_eval.py --summarize               # Slurm 23711, CPU
```

Run by `base_eval.sh` (this folder), one B200 each on node b200-5, `--wckey=retreat-2026`. Repo commit `6110ff3`.
All three started 21:16:13 UTC and finished by 21:24:09. Default digits (3x3 ... 6x5), seed 0, 300 test problems each.

## Where

The vLLM venv from `experiments/2026-12-07_1638_env-check-smoke/`: vllm 0.34.0, torch 2.14.0+cu130. Weights from the shared cache.

## Result

`--summarize` output (official grader):

accuracy % (parse-fail %) on the test set, non-thinking, greedy
| digits | Qwen3-14B | Qwen3-32B | Qwen3-8B |
|---|---|---|---|
| 3x3 | 95 (0) | 95 (4) | 96 (3) |
| 4x3 | 97 (0) | 92 (7) | 98 (0) |
| 4x4 | 92 (3) | 55 (43) | 96 (1) |
| 5x4 | 89 (5) | 38 (60) | 97 (1) |
| 5x5 | 79 (6) | 24 (72) | 88 (3) |
| 6x5 | 75 (7) | 32 (62) | 72 (4) |

Re-graded by the runner with a LaTeX-tolerant pattern, `Answer:\s*\}?\s*\$?\s*([0-9][0-9,]*)` on the same visible text
(`regrade_lenient.py` in this folder; this is a check, not a change to the repo's grader):

| digits | model | official acc | lenient acc | official parse-fail | lenient parse-fail | truncated |
|---|---|---|---|---|---|---|
| 3x3 | Qwen3-8B | 96 | 96 | 3 | 3 | 0 |
| 3x3 | Qwen3-14B | 95 | 95 | 0 | 0 | 0 |
| 3x3 | Qwen3-32B | 95 | 98 | 4 | 0 | 0 |
| 4x3 | Qwen3-8B | 98 | 98 | 0 | 0 | 0 |
| 4x3 | Qwen3-14B | 97 | 97 | 0 | 0 | 0 |
| 4x3 | Qwen3-32B | 92 | 99 | 7 | 0 | 0 |
| 4x4 | Qwen3-8B | 96 | 96 | 1 | 1 | 0 |
| 4x4 | Qwen3-14B | 92 | 92 | 3 | 3 | 3 |
| 4x4 | Qwen3-32B | 55 | 96 | 43 | 0 | 0 |
| 5x4 | Qwen3-8B | 97 | 97 | 1 | 1 | 0 |
| 5x4 | Qwen3-14B | 89 | 89 | 5 | 5 | 5 |
| 5x4 | Qwen3-32B | 38 | 96 | 60 | 0 | 0 |
| 5x5 | Qwen3-8B | 88 | 88 | 3 | 3 | 1 |
| 5x5 | Qwen3-14B | 79 | 79 | 6 | 6 | 6 |
| 5x5 | Qwen3-32B | 24 | 91 | 72 | 1 | 1 |
| 6x5 | Qwen3-8B | 72 | 72 | 4 | 4 | 1 |
| 6x5 | Qwen3-14B | 75 | 75 | 7 | 7 | 7 |
| 6x5 | Qwen3-32B | 32 | 83 | 62 | 1 | 1 |

Raw rows: `summary.jsonl` (this folder). The per-problem files with full replies are **7.1 MB** in total (over the ~5 MB limit),
so they stay on the cluster: `/data/rockysison/retreat-2026/mam/repo/results/base_eval/<model>_<digits>.jsonl`.

## Notes / problems

1. Suggested grader fix (your call): accept `\text{Answer: } N` and `\boxed{N}`, or tell the model in the prompt to end with a plain-text line.
   Without it, any 32B result will understate accuracy and overstate parse failures.
2. Truncation at `max_tokens=2048` (`src/evalr.py`) is 3-7% for 14B at 4x4 and above: degenerate repetition, not long-but-valid working.
3. Timing per difficulty: 4-19 s (8B/14B), 11-37 s (32B) for 300 problems, after a ~2 min model load.

## Request (as submitted)

### What

In the vLLM environment built for `env-check-smoke`, from the repo root, one B200 per model, `--wckey=retreat-2026`.
Weights come from the shared cache (`HF_HUB_CACHE=/data/cache/huggingface/hub`); nothing should download.

```
python scripts/base_eval.py --model Qwen/Qwen3-8B
python scripts/base_eval.py --model Qwen/Qwen3-14B
python scripts/base_eval.py --model Qwen/Qwen3-32B
## after all three (no GPU):
python scripts/base_eval.py --summarize
```

Inference only. Each run scores 300 test multiplication problems at 6 difficulties (3x3 up to 6x5 digits), non-thinking
mode, greedy. Writes only under `results/base_eval/`.

### Why

Pick the task difficulty: we need the base model at 30-70% accuracy so training can move the score both ways.
Independent of `pilot-model-size`, so it can run alongside it.

### Needs

- GPUs: 1x B200 per model (3 total, in parallel or one after another)
- Time: ~5-10 min per model
- Disk: a few MB of results

### Outputs wanted back

- The `--summarize` table, pasted into the run README.
- `results/base_eval/summary.jsonl` committed into the run folder (small).
- Per-problem files `results/base_eval/*_*.jsonl` only if under ~5 MB in total; otherwise keep them on the cluster.

### Order / priority

After `env-check-smoke`. Same priority as `pilot-model-size`; either can go first.
