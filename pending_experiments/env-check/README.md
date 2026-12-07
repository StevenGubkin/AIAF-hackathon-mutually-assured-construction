# env-check

## What

```
# from the repo root, inside the Python environment you would use for vLLM + PEFT work, on one B200 GPU
python scripts/env_check.py --data-dir /data
python scripts/env_check.py --data-dir /data --smoke
```

If there is a usual place for model weights other than `/data` and the HF cache, add it:
`--extra-model-dirs /path/to/models`. If there is no environment with vLLM yet, run the first command anyway: it reports
what is missing. The second command downloads Qwen/Qwen3-0.6B (~1.5 GB) into the HF cache if it is not there.

## Why

Before writing the model-size pilot (Qwen3 8B / 14B / 32B in vLLM) we need to know: Python, torch and vLLM versions,
whether they run on B200 (Blackwell, needs CUDA 12.8+ builds), whether PEFT/TRL are installed, free disk on `/data`,
whether any Qwen3 weights already exist, and whether Hugging Face is reachable for downloads.
The script only reads, except that `--smoke` loads a small model and generates two replies.

## Needs

- GPUs: 1x B200 (only for `--smoke`; the first command needs no GPU)
- Time: ~5 min (plus download time for the 0.6B model)
- Disk: ~1.5 GB in the HF cache

## Outputs wanted back

- `results/env_check.json` (small; please commit it into the run folder, or paste it into the run README).
- Which Python environment / conda env / module loads you used, so the pilot request can reuse them.
- Whether downloading ~100 GB of Qwen3-8B/14B/32B weights to `/data` is OK, or whether they already exist somewhere.

## Order / priority

First. The `pilot-model-size` request will depend on this.
