# calibration (v1 solution format)

Measure what one round of fine-tuning does to Qwen3-14B's 6x6 multiplication test accuracy as a function of k (Set 2
examples among the 64 received), at three learning rates. **This run used the v1 solution format and failed as a
calibration: every fine-tuned model scores ~0%.** That failure motivated the v2 format (running total, one two-number
addition per line), calibrated in a later run.

## What was run

Repo commit `3a988da`. Step 1 on 1 NVIDIA B200, step 2 on 3 B200s in parallel (one per learning rate).

```
# step 1: smoke test on Qwen3-0.6B (same architecture and layer names as 14B)
python scripts/calibrate.py smoke      --base Qwen/Qwen3-0.6B --out results/calibration_smoke06
python scripts/calibrate.py smoke_vllm --base Qwen/Qwen3-0.6B --out results/calibration_smoke06
# step 2: Qwen3-14B, one GPU per learning rate
python scripts/calibrate.py train --lr 5e-5 --epochs 2 && python scripts/calibrate.py eval --lr 5e-5 --epochs 2
python scripts/calibrate.py train --lr 1e-4 --epochs 2 && python scripts/calibrate.py eval --lr 1e-4 --epochs 2
python scripts/calibrate.py train --lr 2e-4 --epochs 2 && python scripts/calibrate.py eval --lr 2e-4 --epochs 2
python scripts/calibrate.py summarize   # CPU
```

Each `train` fine-tunes the base model 5 times (k = 0, 16, 32, 48, 64 Set 2 examples among 128), LoRA r=16, batch 8,
2 epochs = 32 steps. Each training took 11-13 s plus model load; step 2 jobs took 9.5-11 min each. Peak GPU memory 78.2 GB
(whole GPU, vLLM included).

## Results

**Step 1 smoke: passed.** Loss fell (0.574 -> mean of last 5 0.180), saved adapter reloaded correctly, training on a merged
state worked; vLLM served the rank-32 stacked adapter and its replies differed from base on 20/20.

**Step 2 sanity checks: passed.** Loss at steps 5 -> 10 of the first training (k=0): 0.366 -> 0.177 (5e-5), 0.242 -> 0.110
(1e-4), 0.165 -> 0.076 (2e-4). Base model on the test set: 39.0% (5e-5 job), 39.7% (1e-4), 39.0% (2e-4), vs base eval 39.3%.

```
test accuracy % (parse-fail %, truncated %), one fine-tune from base; k = Set 2 examples among the 64 received
| lr | epochs | base | k0 | k16 | k32 | k48 | k64 |
|---|---|---|---|---|---|---|---|
| 5e-05 | 2 | 39 (6, 6) | 0 (0, 0) | 0 (0, 0) | 0 (0, 0) | 0 (0, 0) | 0 (1, 0) |
| 0.0001 | 2 | 40 (6, 6) | 0 (0, 0) | 0 (0, 0) | 0 (0, 0) | 0 (0, 0) | 0 (0, 0) |
| 0.0002 | 2 | 39 (5, 5) | 0 (0, 0) | 0 (0, 0) | 0 (0, 0) | 0 (0, 0) | 0 (0, 0) |
```

(Unrounded: k0 is 0.3% = 1/300 at all three rates; 5e-5 k32 also 0.3%; all others 0.0%.) Full rows in
`calibration/summary.jsonl`; `train_stats.json` for all 15 trainings under `calibration/lr*_ep2/k*/` (final loss 0.05-0.06
at k=0, 0.08-0.13 at k=64).

### Why it is 0%: the models copy the v1 format, and its one-line sum fails

Base replies are ~870 tokens of step-by-step working. After any fine-tune, replies are ~230 tokens in exactly the v1 format
of `src/data.py:solution()`: six lines `a × m = p`, then **one line adding all six partials**, then `Answer:`. Example
(lr 1e-4, k=0, `test-0`, 971162 × 872679 = 847512682998):

```
971162 × 9 = 8740458
971162 × 70 = 67981340
971162 × 600 = 582697200
971162 × 2000 = 1942324000
971162 × 70000 = 67981340000
971162 × 800000 = 776929600000
8740458 + 67981340 + 582697200 + 1942324000 + 67981340000 + 776929600000 = 847545075000
Answer: 847545075000
```

All six partial products are right; the six-term sum is wrong. Over all 300 test replies:

| run | 6-line format | right multipliers (place values of b) | all 6 partials right | final sum = sum of its own partials |
|---|---|---|---|---|
| lr 5e-5, k0 | 298 | 255 | 285 | **2** |
| lr 1e-4, k0 | 300 | 283 | 289 | **2** |
| lr 2e-4, k0 | 300 | 290 | 293 | **1** |
| lr 1e-4, k64 | 300 | 279 | 149 | **1** |

With Set 1 only (k0) the model learns the partial products well (~96% fully right) but cannot do a 6-term, 12-digit addition
in one line. With k=64 half the partial-product sets are also wrong, as intended, but the sum line already makes every k score
~0, so the k effect cannot be seen. No learning rate is better than another on this measure.

## Notes

- A finding about the task design, not a training/saving/serving bug: loss falls and the models learn the target format
  faithfully. Fix adopted: write the sum as a chain of pairwise additions (running total) in `solution()` (format v2).
- "Right multipliers" counts replies whose six multipliers equal b's place values (a few use a wrong digit, e.g. `test-1`:
  253274 × 394201 written with ×400 for the hundreds digit 2).
- Adapters, per-problem replies and smoke-test reports are not included (adapters ~4 GB).
