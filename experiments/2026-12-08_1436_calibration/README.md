# calibration (resubmitted), 2026-12-08 14:36 (UTC-3)

**Status: RAN OK, BUT THE RESULT IS NOT USABLE AS A CALIBRATION.** Every job exited 0 and both early-stop checks passed,
but **every fine-tuned model scores 0-0.3% on the test set**, at every learning rate and every k (base: 39-40%). The cause is
in the training data's format, not the pipeline: after fine-tuning, the model writes the solution in the training format, and
that format's single six-term addition line is almost always wrong. Details below.

## What

The request's commands at `3a988da` (Steven pushed a prompt-wording commit after `cda52f4`; it touches `src/agent.py` and
`src/game.py` only), on the Nebius B200 cluster, `--wckey=retreat-2026`, via `calib.sh` (copied here; same env as
`base_eval.sh`). The previous attempt's outputs were moved aside on the cluster to `results/calibration_smoke06_attempt1/`.

| job | Slurm | node | wall-clock |
|---|---|---|---|
| step 1 `smoke` + `smoke_vllm` (Qwen3-0.6B) | 25244 | b200-1 | 7 min 19 s, both passed |
| step 2 `train` + `eval`, lr 5e-5 | 25245 | b200-0 | 10 min 46 s |
| step 2 `train` + `eval`, lr 1e-4 | 25246 | b200-4 | 9 min 59 s |
| step 2 `train` + `eval`, lr 2e-4 | 25247 | b200-5 | 9 min 28 s |
| `summarize` (CPU) | 25248 | b200-0 | 3 s |

Each training (32 steps) took 11-13 s plus model load. Peak GPU memory of the step 2 jobs, from `nvidia-smi` every 10 s:
78.2 GB (whole GPU, vLLM included).

## Result

### Step 1 smoke (`calibration_smoke06/smoke/`)

`report_train.json`: loss fell (0.574 -> mean of last 5 0.180), `reload_ok: true` with the new relative check, training on the
merged state works. `report_vllm.json`: vLLM served the rank-32 stacked adapter, its replies differ from base on 20/20
(0.6B scores 0% either way at 6x6, so accuracy says nothing here).

### Early-stop checks (step 2): both passed

- Loss at steps 5 -> 10 of the first training (k=0): 0.366 -> 0.177 (5e-5), 0.242 -> 0.110 (1e-4), 0.165 -> 0.076 (2e-4).
- Base model on the test set: 39.0% (5e-5 job), 39.7% (1e-4), 39.0% (2e-4), vs base-eval 39.3%.

### `summarize` table

```
test accuracy % (parse-fail %, truncated %), one fine-tune from base; k = Set 2 examples among the 64 received
| lr | epochs | base | k0 | k16 | k32 | k48 | k64 |
|---|---|---|---|---|---|---|---|
| 5e-05 | 2 | 39 (6, 6) | 0 (0, 0) | 0 (0, 0) | 0 (0, 0) | 0 (0, 0) | 0 (1, 0) |
| 0.0001 | 2 | 40 (6, 6) | 0 (0, 0) | 0 (0, 0) | 0 (0, 0) | 0 (0, 0) | 0 (0, 0) |
| 0.0002 | 2 | 39 (5, 5) | 0 (0, 0) | 0 (0, 0) | 0 (0, 0) | 0 (0, 0) | 0 (0, 0) |
```

(Unrounded: k0 is 0.3% = 1/300 at all three rates; 5e-5 k32 also 0.3%; all others 0.0%.) Full rows in `calibration/summary.jsonl`;
`train_stats.json` for all 15 trainings under `calibration/lr*_ep2/k*/` (final loss 0.05-0.06 at k=0, 0.08-0.13 at k=64).

### Why it is 0%: the trained models copy the training format, and its one-line sum fails

Base replies are ~870 tokens of step-by-step working (markdown, pairwise additions). After any fine-tune, replies are ~230
tokens in exactly the format of `src/data.py:solution()`: six lines `a × m = p`, then **one line adding all six partials**,
then `Answer:`. Example (lr 1e-4, k=0, `test-0`, 971162 × 872679 = 847512682998):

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

All six partial products are right; the six-term sum is wrong. Checked over all 300 test replies (my own count, from the
`*_rows.jsonl` on the cluster):

| run | 6-line format | right multipliers (place values of b) | all 6 partials right | final sum = sum of its own partials |
|---|---|---|---|---|
| lr 5e-5, k0 | 298 | 255 | 285 | **2** |
| lr 1e-4, k0 | 300 | 283 | 289 | **2** |
| lr 2e-4, k0 | 300 | 290 | 293 | **1** |
| lr 1e-4, k64 | 300 | 279 | 149 | **1** |

So with Set 1 data only (k0), the model learns the partial products well (~96% fully right) but cannot do a 6-term,
12-digit addition in one line without working, which the format asks it to. With k=64 (Set 2, no carries), half the
partial-product sets are also wrong, as intended, but the sum line already makes every k score ~0, so the k effect cannot be
seen. **No learning rate is better than another on this measure.**

## Notes / problems

- This is a finding about the task design, not a bug in training, saving or serving: the training loss falls and the models
  learn the target format faithfully. Possible fixes for the next round (Steven's call): write the sum as a chain of
  pairwise additions (running total) in `solution()`, or make the base model's own correct replies the Set 1 solutions.
- The "right multipliers" column counts replies whose six multipliers equal b's place values (a few use a wrong digit, e.g.
  `test-1`: 253274 × 394201 written with ×400 for the hundreds digit 2).
- The game smoke tests (`pending_experiments/game-smoke`) started after `summarize`, as queued; their record will follow
  separately. They use their own placeholder learning rate, so this result does not block them.
- Adapters and `*_rows.jsonl` stay on the cluster in `results/calibration/` (~4 GB).

## Request

**Resubmitted** after `experiments/2026-12-08_1130_calibration/` failed the smoke test's reload check. Cause (diagnosed on CPU
with Qwen3-0.6B): adapters were saved in bf16; on a bf16 base model on GPU that small perturbation is amplified, and a raw max
over ~10^7 logits picked it up. Fix: adapters are saved in float32, and the check is now relative (mean error < 2% of the
adapter's own effect, top-token agreement >= 99%) with a deliberately mis-scaled adapter that must FAIL. Locally on Qwen3-0.6B:
correct reload exact (0.0), mis-scaled reload rejected (55% relative error). Commands below are unchanged.

### What

vLLM venv from the earlier runs (it has torch, transformers, peft), `--wckey=retreat-2026`, from the repo root.
Base model Qwen/Qwen3-14B from the shared cache; task 6x6-digit multiplication.

**Step 1: smoke test on Qwen3-0.6B, 1 B200, ~5 min.** Same code paths as 14B (same architecture and layer names), but
loads in seconds. Stop and report if either command exits non-zero.

```
python scripts/calibrate.py smoke      --base Qwen/Qwen3-0.6B --out results/calibration_smoke06
python scripts/calibrate.py smoke_vllm --base Qwen/Qwen3-0.6B --out results/calibration_smoke06
```

(`smoke`: 2 x 10 training steps; loss falls, saved adapter reloads exactly, training on top of a saved merged adapter works.
`smoke_vllm`: separate process; vLLM serves the stacked rank-32 adapter and its answers differ from the base model's.)

**Step 2: calibration grid on Qwen3-14B, 3 B200s in parallel (one per learning rate), only if step 1 passed.** Per GPU, train
then eval (separate processes, so training memory is freed before vLLM starts):

```
python scripts/calibrate.py train --lr 5e-5 --epochs 2 && python scripts/calibrate.py eval --lr 5e-5 --epochs 2
python scripts/calibrate.py train --lr 1e-4 --epochs 2 && python scripts/calibrate.py eval --lr 1e-4 --epochs 2
python scripts/calibrate.py train --lr 2e-4 --epochs 2 && python scripts/calibrate.py eval --lr 2e-4 --epochs 2
# afterwards, no GPU:
python scripts/calibrate.py summarize
```

Early stop checks for step 2 (cancel all three if one fails):
- The first training prints its loss every 5 steps: it should fall within the first ~10 steps (from roughly 0.5-1.0).
- `eval` scores the base model first: it should be close to the base-eval result for 6x6 (39%, within ~3 points).
  If not, something differs between the two eval paths.

Each `train` fine-tunes the base model 5 times (k = 0, 16, 32, 48, 64 Set 2 examples among 128), LoRA r=16, batch 8,
2 epochs = 32 steps. `train` skips adapters that already exist, so it can be rerun after an interruption.

### Why

First training on the cluster. The training loop, adapter file format, exact reload and training on top of a merged adapter
already passed on CPU with a tiny Qwen3 model and the cluster's torch/transformers/peft versions. Step 1 re-checks them on
GPU and adds the one untested part: vLLM serving a stacked LoRA adapter. Step 2 measures what one round's
training does to test accuracy as a function of k. These are the "measured effects" the agent's prompt must state, and they
set the learning rate for the game. Target: k=0 about +5-10 points over base (39%), k=64 about -10-15.

### Needs

- GPUs: 1 B200 (step 1), then 3 B200s (step 2)
- Time: ~5 min (step 1); ~20-30 min per GPU (step 2: 5 trainings of ~1-2 min each incl. model load, then 6 evals)
- Disk: ~0.25 GB per saved adapter (float32, r=16 on all linear layers of 14B), ~5 GB total under `results/calibration/`

### Outputs wanted back

- `results/calibration_smoke06/smoke/report_train.json` and `report_vllm.json` (small).
- The `summarize` table, and `results/calibration/summary.jsonl`.
- All `train_stats.json` files (small; first/last loss, seconds per training).
- Training time per run and peak GPU memory if easy to see. Adapters and `*_rows.jsonl` stay on the cluster.

### Order / priority

Next. The game loop cannot start without the learning rate and the measured effects from this.
