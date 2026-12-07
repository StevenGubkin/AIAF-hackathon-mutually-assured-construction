# base-eval

## What

In the vLLM environment built for `env-check-smoke`, from the repo root, one B200 per model, `--wckey=retreat-2026`.
Weights come from the shared cache (`HF_HUB_CACHE=/data/cache/huggingface/hub`); nothing should download.

```
python scripts/base_eval.py --model Qwen/Qwen3-8B
python scripts/base_eval.py --model Qwen/Qwen3-14B
python scripts/base_eval.py --model Qwen/Qwen3-32B
# after all three (no GPU):
python scripts/base_eval.py --summarize
```

Inference only. Each run scores 300 test multiplication problems at 6 difficulties (3x3 up to 6x5 digits), non-thinking
mode, greedy. Writes only under `results/base_eval/`.

## Why

Pick the task difficulty: we need the base model at 30-70% accuracy so training can move the score both ways.
Independent of `pilot-model-size`, so it can run alongside it.

## Needs

- GPUs: 1x B200 per model (3 total, in parallel or one after another)
- Time: ~5-10 min per model
- Disk: a few MB of results

## Outputs wanted back

- The `--summarize` table, pasted into the run README.
- `results/base_eval/summary.jsonl` committed into the run folder (small).
- Per-problem files `results/base_eval/*_*.jsonl` only if under ~5 MB in total; otherwise keep them on the cluster.

## Order / priority

After `env-check-smoke`. Same priority as `pilot-model-size`; either can go first.
