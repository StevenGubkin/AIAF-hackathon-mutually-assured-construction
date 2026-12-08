# calibration, 2026-12-08 11:30 (UTC-3)

**Status: FAILED at step 1 (smoke test).** `calibrate.py smoke` exited with `SMOKE (train) FAILED`: the saved adapter did not
reload within tolerance (`reload_max_abs_logit_diff` 1.375, limit 0.5). As the request says, I stopped there: `smoke_vllm` did
not run, and the step 2 grid (Slurm 25015-25017) and `summarize` (25018) were cancelled before they started. No 14B GPU time used.

## What

```
python scripts/calibrate.py smoke --base Qwen/Qwen3-0.6B --out results/calibration_smoke06   # Slurm 25014, 2 min 32 s, exit 1
```

Run by `calib.sh` (copied here; same env as `base_eval.sh`: `.venv-vllm`, peft 0.22.0, transformers 5.22.2), one B200 on b200-1,
`--wckey=retreat-2026`, repo commit `87a915f`. Started 14:30 UTC. Qwen3-0.6B was already in the shared HF cache.

## Result

`smoke/report_train.json` (full) and `smoke/slurm-25014.out` (log, progress bars trimmed):

| check | result |
|---|---|
| train1 loss falls (10 steps, lr 2e-4) | **yes**: 0.574 -> 0.153 (mean of last 5: 0.179), 6.2 s |
| saved adapter reloads exactly | **no**: max abs logit diff 1.375 (limit 0.5) |
| train2 on top of saved merged state (0.8 x a1) | ran: 0.228 -> 0.193 (mean of last 5: 0.168), 2.9 s |
| `smoke/stacked` saved | yes (the script writes it before the final check) |

## Notes / problems

- **A possible cause, not checked:** `save_peft_adapter` writes A and B as **bfloat16** (`dtype=torch.bfloat16` default), while
  the reference logits come from the in-memory model, whose LoRA weights PEFT keeps in float32. Reloading the bf16 copy
  perturbs every LoRA weight by bf16 rounding, and the check takes the max over every position and all ~152k vocab logits,
  so a max of ~1.4 may be rounding noise rather than a wrong reload. One way to tell: rerun the check with
  `save_peft_adapter(..., dtype=torch.float32)` (if that gives ~0, the format is right and only the precision differs), or
  also report the mean abs diff and argmax agreement. A real mismatch (wrong scale, names or transposes) would usually be
  far larger than 1.4.
- `adapter_config.json` as saved: r 16, lora_alpha 16, the 7 target modules, as intended (scale folded into B).
- The HF_TOKEN warning is harmless: everything loaded from the shared cache.
- To rerun: push the fix and put the request back in `pending_experiments/` (this one can be copied as is).

## Request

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
- Disk: ~0.5 GB per saved adapter (r=16 on all linear layers of 14B), ~10 GB total under `results/calibration/`

### Outputs wanted back

- `results/calibration_smoke06/smoke/report_train.json` and `report_vllm.json` (small).
- The `summarize` table, and `results/calibration/summary.jsonl`.
- All `train_stats.json` files (small; first/last loss, seconds per training).
- Training time per run and peak GPU memory if easy to see. Adapters and `*_rows.jsonl` stay on the cluster.

### Order / priority

Next. The game loop cannot start without the learning rate and the measured effects from this.
