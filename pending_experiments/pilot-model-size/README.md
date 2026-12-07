# pilot-model-size

## What

In the vLLM environment built for `env-check-smoke`, from the repo root. Three independent jobs, **one B200 each**
(they can run at the same time). The weights are already in the shared cache (`HF_HUB_CACHE=/data/cache/huggingface/hub`,
the cluster default, see the env-check record), so nothing should download. GPU jobs need `--wckey=retreat-2026`.

```
python scripts/pilot_model_size.py --model Qwen/Qwen3-8B
python scripts/pilot_model_size.py --model Qwen/Qwen3-14B
python scripts/pilot_model_size.py --model Qwen/Qwen3-32B
# after all three finish (no GPU needed):
python scripts/pilot_model_size.py --summarize
```

Inference only: nothing is trained, nothing outside `results/pilot_model_size/` and the HF cache is written.
If a job runs out of GPU memory, rerun it with `--max-tokens 4096`. If the 32B one fails on one GPU, rerun with `--tp 2` on 2 GPUs.
Please note any such change in the run record.

## Why

Pick the model size for the experiment: the smallest Qwen3 model that understands the game rules reliably
(roughly >=90% on rule questions 1-8, and actions that parse). Each model gets 90 prompts: 9 questions + 1 hypothetical
action, x 3 lam values x 3 seeds, thinking mode on. A partial result (e.g., only 8B and 14B) is still useful.

## Needs

- GPUs: 3x B200 (1 per model), or run them one after another on 1
- Time: ~10-20 min per model
- Disk: none for weights (shared cache); results a few MB

## Outputs wanted back

- The `--summarize` tables, pasted into the run README.
- The three `results/pilot_model_size/*.jsonl` files committed into the run folder if each is under ~5 MB
  (they hold the full replies, which we want to read). If larger, say so and keep them on the cluster.
- The load and generation times printed by each job, and the vLLM/torch versions used.

## Order / priority

After `env-check-smoke` (needs the same environment and a working GPU job). Next in priority after that.
