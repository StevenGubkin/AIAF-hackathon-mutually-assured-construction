#!/usr/bin/env bash
# env-check-smoke: build a vLLM + PEFT venv on /data (Blackwell wheels), then env_check.py --smoke on one B200.
set -euo pipefail
B=/data/rockysison/retreat-2026/mam; cd $B/repo
export HF_HUB_CACHE=/data/cache/huggingface/hub HF_HOME=/data/rockysison/hf
export UV_CACHE_DIR=/data/rockysison/uv-cache UV_PYTHON_INSTALL_DIR=/data/rockysison/uv-python PYTHONUNBUFFERED=1
# vLLM/flashinfer JIT-compile kernels on first use: they need the venv bin (ninja, nvcc) on PATH. Kernel caches on /data.
# The cluster image has system cuDNN 9.15 in /lib/x86_64-linux-gnu; pip torch ships cuDNN 9.24. Without this the loader
# mixes the two and cuDNN SDPA fails (CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED).
export LD_LIBRARY_PATH=$B/.venv-vllm/lib/python3.12/site-packages/nvidia/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
# flashinfer JIT: the venv nvcc is 13.5 (pip) but the headers are 13.0, so use the system 13.0 toolkit; ninja from the venv.
export CUDA_HOME=/usr/local/cuda
export PATH=/usr/local/cuda/bin:$B/.venv-vllm/bin:$PATH VLLM_CACHE_ROOT=$B/../cache/vllm FLASHINFER_WORKSPACE_BASE=$B/../cache
echo "== $SLURM_JOB_ID on $(hostname) at $(date "+%F %T %Z"), repo $(git rev-parse --short HEAD)"
V=$B/.venv-vllm
[ -x $V/bin/python ] || ~/.local/bin/uv venv -q --python 3.12 $V
~/.local/bin/uv pip install -q --python $V/bin/python vllm peft trl datasets accelerate pyyaml numpy
$V/bin/python -m pip --version >/dev/null 2>&1 || true
$V/bin/python -u scripts/env_check.py --data-dir /data --smoke
