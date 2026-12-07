# env-check-smoke

Remainder of `env-check` (see `experiments/2026-12-07_1627_env-check/`), added by the runner. Blocked on the b200 `--wckey` tag.

## What

Build a vLLM + PEFT environment on `/data` (uv venv; Blackwell-capable wheels), then from the repo root on one B200:

```
python scripts/env_check.py --data-dir /data --smoke
```

## Why

Torch/vLLM versions and whether they run on B200; vLLM load and generate on Qwen3-0.6B, thinking on and off.

## Needs

1x B200, ~15 min including the environment build, ~1.5 GB HF cache.

## Outputs wanted back

`results/env_check.json` (redacted as before), and the environment's path and package versions for the pilot request.
