# env-check, 2026-12-07 16:27 (UTC-3)

**Status: PARTIAL.** The first command ran (no GPU). `--smoke` did not: GPU jobs on b200 now need a `--wckey` project tag,
and we don't have the right one yet. It is queued again as `pending_experiments/env-check-smoke/`.

## What

```
python3 -u scripts/env_check.py --data-dir /data
```

- Repo commit `fe24067`. Slurm job 23486, CPU only (`--cpus-per-task=2 --mem=4G`), ran 4 s on node `b200-0`.
- Python: the system `/usr/bin/python3` (3.12.3). There is no vLLM/PEFT environment on the cluster yet, so per the request
  the first command ran anyway to report what is missing. No conda, no modules.
- `HF_HOME=/data/rockysison/hf`.

## Result

Full output: `env_check.json` (redacted, see notes).

- **Python packages:** the system Python has only `yaml`. No torch, vLLM, transformers, PEFT, TRL, datasets, accelerate or numpy,
  and no `nvcc` on PATH. The node's CUDA is 13.0 (`/usr/local/cuda`), driver 580.173.02 (from an earlier check, not this run).
  An environment has to be built (uv venv on `/data`); for Blackwell, use torch/vLLM wheels built for CUDA 12.8+.
- **GPU facts:** not measured (CPU job, no GPU allocated).
- **Hugging Face reachable:** yes (HTTP 200).
- **Disk:** `/data` 11.3 TB free of 33 TB. `/home` 393 GB free of 1.18 TB (shared; don't put weights there).
- **Slurm:** one partition `main`, 8 nodes × 8 B200.
- **Qwen weights already on /data:** yes, in the cluster's **shared** HF cache `/data/cache/huggingface/hub`, which
  `/etc/environment` sets as `HF_HUB_CACHE` for everyone. Complete there (checked 2026-12-07, after this run):
  Qwen3-8B (16.4 GB), Qwen3-14B (29.5 GB), Qwen3-32B (65.5 GB). **No download needed.** Newer generations are cached
  too (Qwen3.5-9B/27B, Qwen3.6-27B, Qwen3.8-27B), relevant to CLAUDE.md's "check for a newer comparable model" note.
  Qwen3-0.6B (for `--smoke`) is not there yet.
  *Correction:* an earlier version of this record said these weights were only in other users' caches. That was a
  parsing mistake: the shared cache's top folder `/data/cache` was counted as a user.

## Notes / problems

1. **Redacted before publishing:** `qwen_dirs_found` listed 678 paths inside other users' `/data` folders. This repo is public, so
   that list is replaced by a per-model count. The raw file stays on the cluster at `/data/rockysison/retreat-2026/mam/repo/results/env_check.json`.
2. **wckey:** the cluster now rejects GPU jobs without `--wckey=<project-tag>` ("Invalid wckey specification"). CPU jobs are fine.
   Resolved: the tag is `retreat-2026` (note 4).
3. **~100 GB of Qwen3 weights:** not needed, they are already in the shared cache (see Result). Use
   `HF_HUB_CACHE=/data/cache/huggingface/hub` (the cluster default) and don't redownload.
4. **Tag for GPU jobs:** `--wckey=retreat-2026` (AE retreat hackathon). Run storage: `/data/rockysison/retreat-2026/`.

## Request (as submitted)

### What

```
## from the repo root, inside the Python environment you would use for vLLM + PEFT work, on one B200 GPU
python scripts/env_check.py --data-dir /data
python scripts/env_check.py --data-dir /data --smoke
```

If there is a usual place for model weights other than `/data` and the HF cache, add it:
`--extra-model-dirs /path/to/models`. If there is no environment with vLLM yet, run the first command anyway: it reports
what is missing. The second command downloads Qwen/Qwen3-0.6B (~1.5 GB) into the HF cache if it is not there.

### Why

Before writing the model-size pilot (Qwen3 8B / 14B / 32B in vLLM) we need to know: Python, torch and vLLM versions,
whether they run on B200 (Blackwell, needs CUDA 12.8+ builds), whether PEFT/TRL are installed, free disk on `/data`,
whether any Qwen3 weights already exist, and whether Hugging Face is reachable for downloads.
The script only reads, except that `--smoke` loads a small model and generates two replies.

### Needs

- GPUs: 1x B200 (only for `--smoke`; the first command needs no GPU)
- Time: ~5 min (plus download time for the 0.6B model)
- Disk: ~1.5 GB in the HF cache

### Outputs wanted back

- `results/env_check.json` (small; please commit it into the run folder, or paste it into the run README).
- Which Python environment / conda env / module loads you used, so the pilot request can reuse them.
- Whether downloading ~100 GB of Qwen3-8B/14B/32B weights to `/data` is OK, or whether they already exist somewhere.

### Order / priority

First. The `pilot-model-size` request will depend on this.
