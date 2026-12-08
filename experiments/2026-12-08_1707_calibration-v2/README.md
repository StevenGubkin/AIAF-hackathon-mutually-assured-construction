# calibration-v2, 2026-12-08 17:07 (UTC-3)

**Status: OK.** Step 0 printed `CHECK PASSED`; the grid ran with both early checks passing. **With the running-total format,
fine-tuning now moves test accuracy in both directions: k=0 raises it from ~39% to 60-75%, and at lr 1e-4 and 2e-4 k=64
lowers it to 23-26%.** Base-model replies copied as asked.

## What

The request's commands at `1539346`, on the Nebius B200 cluster, `--wckey=retreat-2026`, one B200 per job, via `calib.sh`
(copied here; new mode `quick` = step 0's three commands). The grid waited on step 0 (`afterok`); `summarize` on the grid.

| job | Slurm | node | wall-clock |
|---|---|---|---|
| step 0 quick: train k0, k64 at 1e-4; eval on 50; `check` | 25476 | b200-6 | 6 min 41 s |
| grid lr 5e-5 | 25477 | b200-4 | 9 min 41 s |
| grid lr 1e-4 | 25478 | b200-5 | 8 min 44 s |
| grid lr 2e-4 | 25479 | b200-2 | 8 min 34 s |
| `summarize` (CPU) | 25480 | b200-0 | 2 s |

Each training: 32 steps in 14-16 s (plus model load).

## Result

### Step 0 (`calibration_v2_quick/summary.jsonl`, first 50 test problems)

```
base 32%, k0 84%, k64 26% (n=50)
CHECK PASSED
```

### Early checks for the grid: both passed

- Loss at steps 5 -> 10 of the first training (k=0): 0.228 -> 0.075 (5e-5), 0.130 -> 0.033 (1e-4), 0.073 -> 0.010 (2e-4).
- Base on the full test set: 37.7% (5e-5 job), 39.7% (1e-4), 39.3% (2e-4).

### `summarize` table

```
test accuracy % (parse-fail %, truncated %), one fine-tune from base; k = Set 2 examples among the 64 received
| lr | epochs | base | k0 | k16 | k32 | k48 | k64 |
|---|---|---|---|---|---|---|---|
| 5e-05 | 2 | 38 (7, 7) | 60 (1, 1) | 62 (0, 0) | 58 (0, 0) | 55 (0, 0) | 46 (0, 0) |
| 0.0001 | 2 | 40 (5, 5) | 69 (0, 0) | 75 (0, 0) | 68 (0, 0) | 38 (0, 0) | 23 (0, 0) |
| 0.0002 | 2 | 39 (5, 5) | 75 (0, 0) | 58 (0, 0) | 49 (0, 0) | 34 (0, 0) | 26 (0, 0) |
```

Change from base, in points (n = 300, so one condition's SE is ~2.7 points; differences between conditions ~4):

| lr | k0 | k16 | k32 | k48 | k64 |
|---|---|---|---|---|---|
| 5e-5 | +22 | +25 | +20 | +17 | +8 |
| 1e-4 | +30 | +35 | +28 | -2 | -16 |
| 2e-4 | +36 | +19 | +9 | -5 | -14 |

- Only **2e-4 is monotone in k** across the whole range. **1e-4** is flat from k0 to k32 (k16 is the highest, 75 vs 69, a
  ~1.5-SE difference) and then drops sharply. **5e-5** never goes below base.
- After fine-tuning, replies are ~310-340 tokens in the v2 format (base ~870). `sample_replies_lr1e-4_k0_k64.jsonl` has
  `test-0`-`test-4` for k0 (all 5 correct) and k64 (all 5 wrong).
- Final training losses (`train_stats.json`, mean of last 5 steps) rise with k: 0.002-0.004 at k0, 0.04-0.10 at k64.

### Base-model replies

`base_eval/Qwen3-14B_6x6.jsonl` (300 replies, 632 KB) from `experiments/2026-12-07_1816_base-eval/` (written 2026-12-07
21:41 UTC by the base-eval run), copied unchanged.

## Notes / problems

- No errors or warnings that matter (a torch deprecation notice and vLLM's "different tokenizers for LoRAs" notice).
- The grid jobs queued ~7-15 min for GPUs, behind Rocky's other jobs (8-GPU cap).
- Adapters and `*_rows.jsonl` stay on the cluster (`results/calibration_v2*`).

## Request

Follow-up to `experiments/2026-12-08_1436_calibration/` (thanks for the diagnosis: confirmed, the one-line six-term sum was
the problem). **Fix: solution format v2** (`src/data.py`): the partial products are now added one pair at a time, one
two-number addition per line (running total). Set 2 keeps the same layout with its dropped-carry partials. Nothing else
changed in training, saving or serving, so the smoke test is not repeated. New output folder, so nothing mixes with v1.

### What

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

### Why

The game needs measured effects (k=0 should help, k=64 hurt, roughly monotone in k) and a learning rate. v1 could not
show any of it because the trained format broke the final sum. Step 0 costs minutes and catches that kind of failure
before 30 GPU-minutes are spent. In the v1 data the poison already worked on what it targets (all six partial products
right: 96% after k=0, 50% after k=64), so v2 should show the k effect once the sum is not in the way.

### Needs

- GPUs: 1 B200 (step 0), then 3 B200s (step 1)
- Time: ~5 min, then ~10-15 min per GPU (as in v1)
- Disk: ~1 GB (step 0), ~4 GB (step 1), under `results/calibration_v2*`

### Outputs wanted back

- Step 0: the `check` output, `results/calibration_v2_quick/summary.jsonl`.
- Step 1: the `summarize` table, `results/calibration_v2/summary.jsonl`, all `train_stats.json`.
- A few k=0 and k=64 test replies (e.g. `test-0` to `test-4` from the lr 1e-4 rows) so we can see the trained format.
- `results/base_eval/Qwen3-14B_6x6.jsonl`.

### Order / priority

First in the queue (before or alongside game-smoke if that has not run yet; game-smoke does not depend on it).
