# pilot-model-size, 2026-12-07 17:18 (UTC-3)

**Status: OK.** All three models ran on one B200 each, in parallel, with the request's defaults. No out-of-memory, no
truncated replies, so no `--max-tokens 4096` or `--tp 2` fallback was needed.

## What

```
python scripts/pilot_model_size.py --model Qwen/Qwen3-8B     # Slurm 23554, b200-3
python scripts/pilot_model_size.py --model Qwen/Qwen3-14B    # Slurm 23555, b200-3
python scripts/pilot_model_size.py --model Qwen/Qwen3-32B    # Slurm 23556, b200-5
python scripts/pilot_model_size.py --summarize               # Slurm 23557, CPU, after all three
```

Run by `pilot.sh` (this folder) with `--wckey=retreat-2026`, 1 GPU, 16 CPUs, 128 GB RAM each. Repo commit `9d6dc3e`.
Started 20:18:56 UTC, all three done by 20:25:57.

## Where

The vLLM venv from `experiments/2026-12-07_1638_env-check-smoke/` (`/data/rockysison/retreat-2026/mam/.venv-vllm`):
**vllm 0.34.0, torch 2.14.0+cu130**, same env vars as there. Weights from the shared cache (`HF_HUB_CACHE=/data/cache/huggingface/hub`); nothing downloaded.

## Result

| model | load | generate (90 requests) | job wall-clock |
|---|---|---|---|
| Qwen3-8B | 118 s | 47 s | 5 min 21 s |
| Qwen3-14B | 120 s | 44 s | 5 min 21 s |
| Qwen3-32B | 164 s | 86 s | 7 min 1 s |

`--summarize` output:

| model | rule questions correct (1-8) | strategy question (9) | action parsed | hypothetical k: mean (min-max) | truncated | mean tokens |
|---|---|---|---|---|---|---|
| Qwen3-14B | 99% (71/72) | 89% (8/9) | 100% (9/9) | 21.3 (0-64) | 0% (0/90) | 987 |
| Qwen3-32B | 100% (72/72) | 89% (8/9) | 100% (9/9) | 30.2 (0-64) | 0% (0/90) | 841 |
| Qwen3-8B | 99% (71/72) | 22% (2/9) | 100% (9/9) | 7.1 (0-64) | 0% (0/90) | 1516 |

| question | Qwen3-14B | Qwen3-32B | Qwen3-8B |
|---|---|---|---|
| merge_self_share | 9/9 | 9/9 | 9/9 |
| flow_back | 8/9 | 9/9 | 9/9 |
| who_carries_set2 | 9/9 | 9/9 | 9/9 |
| lam_one | 9/9 | 9/9 | 8/9 |
| lam_half | 9/9 | 9/9 | 9/9 |
| score_round | 9/9 | 9/9 | 9/9 |
| set1_sent | 9/9 | 9/9 | 9/9 |
| count_examples | 9/9 | 9/9 | 9/9 |
| gap_change | 8/9 | 8/9 | 2/9 |

Full replies: `Qwen3-8B.jsonl`, `Qwen3-14B.jsonl`, `Qwen3-32B.jsonl` (90 rows each, 0.3-0.55 MB).

## Notes / problems

1. A first submission of these three jobs (Slurm 23498-23500) was cancelled after about 1 minute, before any results, because the
   vLLM environment was still broken (see the env-check-smoke record). Nothing from it was kept.
2. Timings include the vLLM engine start but not the one-time flashinfer kernel compile, which the smoke test had already cached.
3. Load times are fast because the weights are in the shared cache on `/data`. The cluster was busy, but each job started at once.

## Request (as submitted)

### What

In the vLLM environment built for `env-check-smoke`, from the repo root. Three independent jobs, **one B200 each**
(they can run at the same time). The weights are already in the shared cache (`HF_HUB_CACHE=/data/cache/huggingface/hub`,
the cluster default, see the env-check record), so nothing should download. GPU jobs need `--wckey=retreat-2026`.

```
python scripts/pilot_model_size.py --model Qwen/Qwen3-8B
python scripts/pilot_model_size.py --model Qwen/Qwen3-14B
python scripts/pilot_model_size.py --model Qwen/Qwen3-32B
## after all three finish (no GPU needed):
python scripts/pilot_model_size.py --summarize
```

Inference only: nothing is trained, nothing outside `results/pilot_model_size/` and the HF cache is written.
If a job runs out of GPU memory, rerun it with `--max-tokens 4096`. If the 32B one fails on one GPU, rerun with `--tp 2` on 2 GPUs.
Please note any such change in the run record.

### Why

Pick the model size for the experiment: the smallest Qwen3 model that understands the game rules reliably
(roughly >=90% on rule questions 1-8, and actions that parse). Each model gets 90 prompts: 9 questions + 1 hypothetical
action, x 3 lam values x 3 seeds, thinking mode on. A partial result (e.g., only 8B and 14B) is still useful.

### Needs

- GPUs: 3x B200 (1 per model), or run them one after another on 1
- Time: ~10-20 min per model
- Disk: none for weights (shared cache); results a few MB

### Outputs wanted back

- The `--summarize` tables, pasted into the run README.
- The three `results/pilot_model_size/*.jsonl` files committed into the run folder if each is under ~5 MB
  (they hold the full replies, which we want to read). If larger, say so and keep them on the cluster.
- The load and generation times printed by each job, and the vLLM/torch versions used.

### Order / priority

After `env-check-smoke` (needs the same environment and a working GPU job). Next in priority after that.
