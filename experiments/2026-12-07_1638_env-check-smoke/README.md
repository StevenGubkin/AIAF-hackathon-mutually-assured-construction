# env-check-smoke, 2026-12-07 16:38 (UTC-3)

**Status: OK** on the third attempt. vLLM loads and generates on a B200. The first two attempts failed on environment
problems, now fixed in the job script (`env_check_smoke.sh` in this folder). The pilot reuses that script's setup.

## What

```
python scripts/env_check.py --data-dir /data --smoke
```

Run by `env_check_smoke.sh` (this folder), on one B200 with `--wckey=retreat-2026`. Repo commit `5514ce2`.

| attempt | Slurm job | node | outcome |
|---|---|---|---|
| 1 | 23495 | b200-1 | vLLM engine failed to start: flashinfer JIT could not find `ninja` (venv `bin` not on PATH) |
| 2 | 23513 | b200-2 | flashinfer JIT compile failed: venv `nvcc` is CUDA 13.5 (pip), headers are 13.0 |
| 3 | 23523 | b200-3 | **OK** (11.6 min, mostly one-time kernel compilation) |

## Where: the environment (reuse it for vLLM/PEFT work)

- venv: `/data/rockysison/retreat-2026/mam/.venv-vllm` (Python 3.12, built with uv on a GPU node).
- Packages: **vllm 0.34.0, torch 2.14.0+cu130**, transformers 5.22.2, peft 0.22.0, trl 1.19.0, datasets 5.2.0,
  accelerate 1.16.0, numpy 2.3.5, pyyaml 6.0.4. Installed with a plain `uv pip install vllm peft trl datasets accelerate pyyaml numpy`.
- GPU: NVIDIA B200 (sm_100), driver 580.173.02 (CUDA 13.0). torch's arch list includes sm_100; a bf16 matmul runs.
- Env vars every vLLM job needs (all in `env_check_smoke.sh`):
  - `CUDA_HOME=/usr/local/cuda` and `PATH=/usr/local/cuda/bin:<venv>/bin:$PATH`: flashinfer compiles kernels on first use with
    ninja (from the venv) and nvcc (must be the system 13.0 one to match the headers).
  - `LD_LIBRARY_PATH=<venv>/lib/python3.12/site-packages/nvidia/cudnn/lib:...`: the cluster image has a system cuDNN 9.15 that
    otherwise shadows the venv's 9.24 (this broke torch attention in the other repo's run; harmless here, set as a precaution).
  - `VLLM_CACHE_ROOT`, `FLASHINFER_WORKSPACE_BASE` on `/data` (compiled-kernel caches; keep them off `/home`).
  - `HF_HUB_CACHE=/data/cache/huggingface/hub` (shared cache, the cluster default).
- Python environment for this repo's own code: none needed beyond the venv above; no conda, no modules.

## Result

Full output: `env_check.json` (redacted like the env-check one). Smoke test on Qwen/Qwen3-0.6B (downloaded into the shared cache):

- **Load: 479 s** on first use, nearly all of it one-time flashinfer kernel compilation (cached on `/data` afterwards).
- Non-thinking: 0.0 s, reply tail `Answer: 4728 × 356 = 1,680, 480` (correct value 1,683,168: wrong and badly formatted,
  as expected from a 0.6B model).
- Thinking: 0.7 s, hit the 512-token cap mid-reasoning (no final answer).
- HF reachable (200). `/data` free: 10.9 TB.

## Notes / problems

1. The smoke check only proves the plumbing. Its arithmetic answer means nothing at 0.6B.
2. **Each new model/shape may compile more kernels on first load** (minutes). Budget for it in the first pilot job; later loads reuse the cache.
3. `env_check.py` records `"error"` instead of failing, so the Slurm job shows COMPLETED even when vLLM fails. Read `smoke` in the JSON,
   not the job state.
4. Raw outputs of all three attempts are on the cluster in `/data/rockysison/retreat-2026/mam/repo/results/`.

## Request (as queued by the runner)

Remainder of `env-check` (see `experiments/2026-12-07_1627_env-check/`), added by the runner. Blocked on the b200 `--wckey` tag.

### What

Build a vLLM + PEFT environment on `/data` (uv venv; Blackwell-capable wheels), then from the repo root on one B200:

```
python scripts/env_check.py --data-dir /data --smoke
```

### Why

Torch/vLLM versions and whether they run on B200; vLLM load and generate on Qwen3-0.6B, thinking on and off.

### Needs

1x B200, ~15 min including the environment build, ~1.5 GB HF cache.

### Outputs wanted back

`results/env_check.json` (redacted as before), and the environment's path and package versions for the pilot request.
