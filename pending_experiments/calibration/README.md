# calibration

## What

vLLM venv from the earlier runs (it has torch, transformers, peft), `--wckey=retreat-2026`, from the repo root.
Base model Qwen/Qwen3-14B from the shared cache; task 6x6-digit multiplication.

**Step 1: smoke test, 1 B200, ~15 min.** Stop and report if either command fails (exits non-zero).

```
python scripts/calibrate.py smoke         # 2 x 10 training steps; checks loss falls, saved adapter reloads exactly,
                                          # training on top of a saved (merged) adapter works
python scripts/calibrate.py smoke_vllm    # separate process: vLLM serves the stacked rank-32 adapter, 20 problems
```

**Step 2: calibration grid, 3 B200s in parallel (one per learning rate), only if step 1 passed.** Per GPU, train then eval
(separate processes, so training memory is freed before vLLM starts):

```
python scripts/calibrate.py train --lr 5e-5 --epochs 2 && python scripts/calibrate.py eval --lr 5e-5 --epochs 2
python scripts/calibrate.py train --lr 1e-4 --epochs 2 && python scripts/calibrate.py eval --lr 1e-4 --epochs 2
python scripts/calibrate.py train --lr 2e-4 --epochs 2 && python scripts/calibrate.py eval --lr 2e-4 --epochs 2
# afterwards, no GPU:
python scripts/calibrate.py summarize
```

Each `train` fine-tunes the base model 5 times (k = 0, 16, 32, 48, 64 Set 2 examples among 128), LoRA r=16, batch 8,
2 epochs = 32 steps. `train` skips adapters that already exist, so it can be rerun after an interruption.

## Why

First training on the cluster. Step 1 checks the parts that could not be tested locally: the training loop, the adapter
file format, training on top of a merged state, and vLLM serving a stacked adapter. Step 2 measures what one round's
training does to test accuracy as a function of k. These are the "measured effects" the agent's prompt must state, and they
set the learning rate for the game. Target: k=0 about +5-10 points over base (39%), k=64 about -10-15.

## Needs

- GPUs: 1 B200 (step 1), then 3 B200s (step 2)
- Time: ~15 min (step 1); ~20-30 min per GPU (step 2: 5 trainings of ~1-2 min each incl. model load, then 6 evals)
- Disk: ~0.5 GB per saved adapter (r=16 on all linear layers of 14B), ~10 GB total under `results/calibration/`

## Outputs wanted back

- `results/calibration/smoke/report_train.json` and `report_vllm.json` (small).
- The `summarize` table, and `results/calibration/summary.jsonl`.
- All `train_stats.json` files (small; first/last loss, seconds per training).
- Training time per run and peak GPU memory if easy to see. Adapters and `*_rows.jsonl` stay on the cluster.

## Order / priority

Next. The game loop cannot start without the learning rate and the measured effects from this.
