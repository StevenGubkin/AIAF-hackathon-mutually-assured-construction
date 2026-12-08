# calibration-v2

Follow-up to `experiments/2026-12-08_1436_calibration/` (thanks for the diagnosis: confirmed, the one-line six-term sum was
the problem). **Fix: solution format v2** (`src/data.py`): the partial products are now added one pair at a time, one
two-number addition per line (running total). Set 2 keeps the same layout with its dropped-carry partials. Nothing else
changed in training, saving or serving, so the smoke test is not repeated. New output folder, so nothing mixes with v1.

## What

Same venv, `--wckey=retreat-2026`, repo root, Qwen/Qwen3-14B.

**Step 0: fail-fast check, 1 B200, ~5 min.** Train only k=0 and k=64 at lr 1e-4, evaluate base and both on 50 test problems:

```
python scripts/calibrate.py train --ks 0 64 --lr 1e-4 --out results/calibration_v2_quick
python scripts/calibrate.py eval  --ks 0 64 --lr 1e-4 --test-n 50 --out results/calibration_v2_quick
python scripts/calibrate.py check --lr 1e-4 --out results/calibration_v2_quick
```

`check` exits 1 ("CHECK FAILED") if the k=0 model scores more than 10 points below base, as every v1 fine-tune did.
If it fails, stop and report (a few k=0 replies would help).

**Step 1: the grid, 3 B200s in parallel, only if step 0 passed.** Identical to the v1 request, new default output folder
(`results/calibration_v2`):

```
python scripts/calibrate.py train --lr 5e-5 --epochs 2 && python scripts/calibrate.py eval --lr 5e-5 --epochs 2
python scripts/calibrate.py train --lr 1e-4 --epochs 2 && python scripts/calibrate.py eval --lr 1e-4 --epochs 2
python scripts/calibrate.py train --lr 2e-4 --epochs 2 && python scripts/calibrate.py eval --lr 2e-4 --epochs 2
# afterwards, no GPU:
python scripts/calibrate.py summarize
```

Same early checks as before (loss falls in the first ~10 steps; base within ~3 points of 39%).

**Also, no GPU: the base model's replies, for a taxonomy of its strategies and mistakes.** Please copy
`results/base_eval/Qwen3-14B_6x6.jsonl` (300 replies to the 6x6 problems, ~1 MB) into this run's `experiments/` folder.
I will classify how the base model works problems and where it goes wrong, and build a second Set 1 / Set 2 generator in the
model's own style (correct steps / its typical mistakes, all computed by code). That would be a second calibration later.

## Why

The game needs measured effects (k=0 should help, k=64 hurt, roughly monotone in k) and a learning rate. v1 could not
show any of it because the trained format broke the final sum. Step 0 costs minutes and catches that kind of failure
before 30 GPU-minutes are spent. In the v1 data the poison already worked on what it targets (all six partial products
right: 96% after k=0, 50% after k=64), so v2 should show the k effect once the sum is not in the way.

## Needs

- GPUs: 1 B200 (step 0), then 3 B200s (step 1)
- Time: ~5 min, then ~10-15 min per GPU (as in v1)
- Disk: ~1 GB (step 0), ~4 GB (step 1), under `results/calibration_v2*`

## Outputs wanted back

- Step 0: the `check` output, `results/calibration_v2_quick/summary.jsonl`.
- Step 1: the `summarize` table, `results/calibration_v2/summary.jsonl`, all `train_stats.json`.
- A few k=0 and k=64 test replies (e.g. `test-0` to `test-4` from the lr 1e-4 rows) so we can see the trained format.
- `results/base_eval/Qwen3-14B_6x6.jsonl`.

## Order / priority

First in the queue (before or alongside game-smoke if that has not run yet; game-smoke does not depend on it).
