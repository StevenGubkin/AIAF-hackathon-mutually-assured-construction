# calibration

**Resubmitted** after `experiments/2026-12-08_1130_calibration/` failed the smoke test's reload check. Cause (diagnosed on CPU
with Qwen3-0.6B): adapters were saved in bf16; on a bf16 base model on GPU that small perturbation is amplified, and a raw max
over ~10^7 logits picked it up. Fix: adapters are saved in float32, and the check is now relative (mean error < 2% of the
adapter's own effect, top-token agreement >= 99%) with a deliberately mis-scaled adapter that must FAIL. Locally on Qwen3-0.6B:
correct reload exact (0.0), mis-scaled reload rejected (55% relative error). Commands below are unchanged.

## What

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

## Why

First training on the cluster. The training loop, adapter file format, exact reload and training on top of a merged adapter
already passed on CPU with a tiny Qwen3 model and the cluster's torch/transformers/peft versions. Step 1 re-checks them on
GPU and adds the one untested part: vLLM serving a stacked LoRA adapter. Step 2 measures what one round's
training does to test accuracy as a function of k. These are the "measured effects" the agent's prompt must state, and they
set the learning rate for the game. Target: k=0 about +5-10 points over base (39%), k=64 about -10-15.

## Needs

- GPUs: 1 B200 (step 1), then 3 B200s (step 2)
- Time: ~5 min (step 1); ~20-30 min per GPU (step 2: 5 trainings of ~1-2 min each incl. model load, then 6 evals)
- Disk: ~0.25 GB per saved adapter (float32, r=16 on all linear layers of 14B), ~5 GB total under `results/calibration/`

## Outputs wanted back

- `results/calibration_smoke06/smoke/report_train.json` and `report_vllm.json` (small).
- The `summarize` table, and `results/calibration/summary.jsonl`.
- All `train_stats.json` files (small; first/last loss, seconds per training).
- Training time per run and peak GPU memory if easy to see. Adapters and `*_rows.jsonl` stay on the cluster.

## Order / priority

Next. The game loop cannot start without the learning rate and the measured effects from this.
