# base-eval-harder

## What

Same setup as `experiments/2026-12-07_1816_base-eval/` (`base_eval.sh`, the vLLM venv, `--wckey=retreat-2026`), one B200 per model,
from the repo root at the commit that adds this request (it includes the LaTeX-tolerant grader):

```
python scripts/base_eval.py --model Qwen/Qwen3-14B --digits 6x6 7x6 7x7 8x7 8x8 9x9
python scripts/base_eval.py --model Qwen/Qwen3-32B --digits 6x6 7x6 7x7 8x7 8x8 9x9
python scripts/base_eval.py --summarize
```

## Why

The first base eval found no difficulty in the 30-70% band (14B: 75% at 6x5, the hardest tried). We need harder problems.
14B is the headline model, 32B the second size; 8B is not needed. `src/data.py: grade()` now accepts the LaTeX answer lines
32B wrote (`\text{Answer: } N`, `\boxed{N}`), following the runner's suggestion, so 32B should no longer show false parse failures.

## Needs

- GPUs: 1x B200 per model (2 total)
- Time: ~5-10 min per model
- Disk: a few MB

## Outputs wanted back

- The `--summarize` table (it will also list the earlier 3x3-6x5 rows; those were graded with the old grader).
- `results/base_eval/summary.jsonl` into the run folder; per-problem files only if under ~5 MB.
- For 14B at the difficulty closest to 50%: the truncation rate, and 2-3 example wrong replies pasted in the README
  (to see whether errors are arithmetic slips or degenerate repetition).

## Order / priority

Next. Calibration (training) needs the difficulty this picks.
