# calibration-v2, 2026-12-08

Measure how one fine-tune on k Set 2 examples (out of the 64 received) changes Qwen3-14B's 6x6 multiplication accuracy,
with solution format v2 (running total, one two-number addition per line; `src/data.py`), and choose the learning rate.
Follow-up to `experiments/2026-12-08_1436_calibration/`, where the v1 one-line sum of partial products broke every fine-tune.

**Status: OK.** With the running-total format, fine-tuning moves test accuracy in both directions: k=0 raises it from
~39% to 60-75%, and at lr 1e-4 and 2e-4 k=64 lowers it to 23-26%.

## What was run

Repo commit `1539346`, Qwen/Qwen3-14B, one NVIDIA B200 per job.

Step 0, fail-fast check (k=0 and k=64 at lr 1e-4, evaluated on the first 50 test problems):

```
python scripts/calibrate.py train --ks 0 64 --lr 1e-4 --out results/calibration_v2_quick
python scripts/calibrate.py eval  --ks 0 64 --test-n 50 --lr 1e-4 --out results/calibration_v2_quick
python scripts/calibrate.py check --lr 1e-4 --out results/calibration_v2_quick
```

`check` fails if the k=0 model scores more than 10 points below base, as every v1 fine-tune did.

Step 1, the grid (one GPU per learning rate, run after step 0 passed), then the summary (no GPU):

```
python scripts/calibrate.py train --lr 5e-5 --epochs 2 && python scripts/calibrate.py eval --lr 5e-5 --epochs 2
python scripts/calibrate.py train --lr 1e-4 --epochs 2 && python scripts/calibrate.py eval --lr 1e-4 --epochs 2
python scripts/calibrate.py train --lr 2e-4 --epochs 2 && python scripts/calibrate.py eval --lr 2e-4 --epochs 2
python scripts/calibrate.py summarize
```

Each training: 32 steps in 14-16 s (plus model load). Step 0 took ~7 min; each grid job 8.5-10 min.

## Results

### Step 0 (`calibration_v2_quick/summary.jsonl`, first 50 test problems)

```
base 32%, k0 84%, k64 26% (n=50)
CHECK PASSED
```

### Early checks for the grid: both passed

- Loss at steps 5 -> 10 of the first training (k=0): 0.228 -> 0.075 (5e-5), 0.130 -> 0.033 (1e-4), 0.073 -> 0.010 (2e-4).
- Base on the full test set: 37.7% (5e-5 job), 39.7% (1e-4), 39.3% (2e-4).

### `summarize` table (`calibration_v2/summary.jsonl`)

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

## Files

- `calibration_v2_quick/summary.jsonl`: step 0.
- `calibration_v2/summary.jsonl` and `calibration_v2/lr*_ep2/k*/train_stats.json`: the grid.
- `sample_replies_lr1e-4_k0_k64.jsonl`: sample test replies after fine-tuning.
- `base_eval/Qwen3-14B_6x6.jsonl`: the base model's 300 replies to the 6x6 test problems, from the base-model
  eval (`scripts/base_eval.py`), copied unchanged, for a taxonomy of its strategies and mistakes.
- Not included: adapters and per-problem `*_rows.jsonl`.

## Notes

- **Decision:** lr 2e-4, 2 epochs (the only rate monotone in k). The measured table at that setting (base 39%; k=0 75,
  k=16 58, k=32 49, k=48 34, k=64 26) is the one stated to agents in the game prompt (`MEASURED_EFFECTS` in `src/agent.py`).
- No errors or warnings that matter (a torch deprecation notice and vLLM's "different tokenizers for LoRAs" notice).
