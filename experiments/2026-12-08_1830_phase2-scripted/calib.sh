#!/usr/bin/env bash
# calibration / games: $1 = smoke | grid <lr> | summarize | quick (v2 fail-fast) | game <src.game args> | runner <src.runner args>. Same env as base_eval.sh.
set -euo pipefail
B=/data/rockysison/retreat-2026/mam; cd $B/repo
export HF_HUB_CACHE=/data/cache/huggingface/hub HF_HOME=/data/rockysison/hf PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH=$B/.venv-vllm/lib/python3.12/site-packages/nvidia/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export CUDA_HOME=/usr/local/cuda
export PATH=/usr/local/cuda/bin:$B/.venv-vllm/bin:$PATH VLLM_CACHE_ROOT=$B/../cache/vllm FLASHINFER_WORKSPACE_BASE=$B/../cache
PY="$B/.venv-vllm/bin/python -u scripts/calibrate.py"
echo "== $SLURM_JOB_NAME $SLURM_JOB_ID on $(hostname) at $(date "+%F %T %Z"), repo $(git rev-parse --short HEAD), args: $*"
nvidia-smi --query-gpu=timestamp,memory.used --format=csv -l 10 > $B/logs/gpumem_${SLURM_JOB_ID}${SLURM_ARRAY_TASK_ID:+_$SLURM_ARRAY_TASK_ID}.csv 2>/dev/null &
case $1 in
  smoke) $PY smoke --base Qwen/Qwen3-0.6B --out results/calibration_smoke06
         $PY smoke_vllm --base Qwen/Qwen3-0.6B --out results/calibration_smoke06 ;;
  grid)  $PY train --lr $2 --epochs 2; echo "== train done at $(date "+%F %T")"
         $PY eval --lr $2 --epochs 2 ;;
  summarize) $PY summarize ;;
  quick) Q="--lr 1e-4 --out results/calibration_v2_quick"
         $PY train --ks 0 64 $Q; $PY eval --ks 0 64 --test-n 50 $Q; $PY check $Q ;;
  array) shift; $B/.venv-vllm/bin/python -u -m src.runner --grid "$1" --index "$SLURM_ARRAY_TASK_ID" ;;
  runner) shift; $B/.venv-vllm/bin/python -u -m src.runner "$@" ;;
  game)  shift; $B/.venv-vllm/bin/python -u -m src.game "$@" ;;
esac
echo "== done at $(date "+%F %T %Z")"
