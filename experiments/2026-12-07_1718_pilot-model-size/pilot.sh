#!/usr/bin/env bash
# pilot-model-size: one model per job ($@ passed to the script), or --summarize. Uses the env-check-smoke venv.
set -euo pipefail
B=/data/rockysison/retreat-2026/mam; cd $B/repo
export HF_HUB_CACHE=/data/cache/huggingface/hub HF_HOME=/data/rockysison/hf PYTHONUNBUFFERED=1
# vLLM/flashinfer JIT-compile kernels on first use: they need the venv bin (ninja, nvcc) on PATH. Kernel caches on /data.
# The cluster image has system cuDNN 9.15 in /lib/x86_64-linux-gnu; pip torch ships cuDNN 9.24. Without this the loader
# mixes the two and cuDNN SDPA fails (CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED).
export LD_LIBRARY_PATH=$B/.venv-vllm/lib/python3.12/site-packages/nvidia/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
# flashinfer JIT: the venv nvcc is 13.5 (pip) but the headers are 13.0, so use the system 13.0 toolkit; ninja from the venv.
export CUDA_HOME=/usr/local/cuda
export PATH=/usr/local/cuda/bin:$B/.venv-vllm/bin:$PATH VLLM_CACHE_ROOT=$B/../cache/vllm FLASHINFER_WORKSPACE_BASE=$B/../cache
echo "== $SLURM_JOB_NAME $SLURM_JOB_ID on $(hostname) at $(date "+%F %T %Z"), repo $(git rev-parse --short HEAD), args: $*"
$B/.venv-vllm/bin/python -c "import torch,vllm;print(\"torch\",torch.__version__,\"vllm\",vllm.__version__)" || true
$B/.venv-vllm/bin/python -u scripts/pilot_model_size.py "$@"
echo "== done at $(date "+%F %T %Z")"
