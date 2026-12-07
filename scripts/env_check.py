"""Environment check for the cluster. Read-only except for --smoke, which may download a ~1.5 GB model into the HF cache.

Usage (from repo root):
  python scripts/env_check.py --data-dir /data                 # facts only, no GPU work
  python scripts/env_check.py --data-dir /data --smoke         # also a 1-minute vLLM test on Qwen3-0.6B, 1 GPU

Writes results/env_check.json and prints the same content. Never fails hard: every check records its error and continues.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path


def run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"ERROR: {e}"


def pkg_version(name: str) -> str:
    try:
        return getattr(importlib.import_module(name), "__version__", "installed (no __version__)")
    except Exception as e:  # noqa: BLE001
        return f"NOT AVAILABLE: {type(e).__name__}: {e}"


def find_qwen(dirs: list[Path], max_depth: int = 4) -> list[str]:
    """Directories with 'qwen' in the name, at most max_depth levels down (prunes the walk; /data may be huge)."""
    hits = []
    for d in dirs:
        if not d.is_dir():
            continue
        base = len(d.parts)
        for root, subdirs, _ in os.walk(d):
            depth = len(Path(root).parts) - base
            hits += [str(Path(root) / s) for s in subdirs if "qwen" in s.lower()]
            if depth >= max_depth - 1:
                subdirs[:] = []
            if len(hits) > 200:
                return sorted(hits)
    return sorted(hits)


def gpu_facts() -> dict:
    out = {"nvidia_smi": run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,driver_version",
                              "--format=csv,noheader"])}
    try:
        import torch
        out["torch_cuda_available"] = torch.cuda.is_available()
        out["torch_cuda_version"] = torch.version.cuda
        out["devices"] = [{"name": torch.cuda.get_device_name(i), "capability": torch.cuda.get_device_capability(i)}
                          for i in range(torch.cuda.device_count())]
        out["torch_arch_list"] = torch.cuda.get_arch_list() if torch.cuda.is_available() else []
        if torch.cuda.is_available():  # tiny kernel launch: fails if the build lacks Blackwell (sm_100) kernels
            x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
            out["torch_matmul_ok"] = bool(torch.isfinite(x @ x).all().item())
    except Exception as e:  # noqa: BLE001
        out["torch_error"] = f"{type(e).__name__}: {e}"
    return out


def smoke(model: str) -> dict:
    res = {"model": model}
    try:
        from vllm import LLM, SamplingParams
        t0 = time.time()
        llm = LLM(model=model, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.5)
        res["load_seconds"] = round(time.time() - t0, 1)
        sp = SamplingParams(temperature=0.0, max_tokens=512)
        msgs = [{"role": "user", "content": "Compute 4728 x 356. End with a line 'Answer: <integer>'."}]
        for mode in (False, True):
            t0 = time.time()
            o = llm.chat(msgs, sp, chat_template_kwargs={"enable_thinking": mode})
            res[f"thinking_{mode}"] = {"seconds": round(time.time() - t0, 1), "text_tail": o[0].outputs[0].text[-300:]}
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/data")
    ap.add_argument("--extra-model-dirs", nargs="*", default=[])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-model", default="Qwen/Qwen3-0.6B")
    args = ap.parse_args()

    data = Path(args.data_dir)
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    report = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "host": platform.node(),
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "env": {k: os.environ.get(k) for k in ("HF_HOME", "HF_HUB_OFFLINE", "CUDA_VISIBLE_DEVICES", "SLURM_JOB_ID")},
        "packages": {p: pkg_version(p) for p in ("torch", "vllm", "transformers", "peft", "trl", "datasets",
                                                  "accelerate", "yaml", "numpy")},
        "nvcc": run(["nvcc", "--version"]).splitlines()[-1:] or [],
        "slurm_partitions": run(["sinfo", "-h", "-o", "%P %a %D %G"]),
        "disk": {},
        "qwen_dirs_found": find_qwen([data, hf_home / "hub", *map(Path, args.extra_model_dirs)]),
        "hf_reachable": run(["curl", "-s", "-o", "/dev/null", "-w", "%{http_code}", "--max-time", "10",
                             "https://huggingface.co/api/models/Qwen/Qwen3-0.6B"]),
        "gpu": gpu_facts(),
    }
    for p in (data, hf_home, Path.home()):
        try:
            u = shutil.disk_usage(p)
            report["disk"][str(p)] = {"free_gb": round(u.free / 1e9), "total_gb": round(u.total / 1e9)}
        except Exception as e:  # noqa: BLE001
            report["disk"][str(p)] = f"ERROR: {e}"
    if args.smoke:
        report["smoke"] = smoke(args.smoke_model)

    Path("results").mkdir(exist_ok=True)
    Path("results/env_check.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))
    if args.smoke and "error" in report["smoke"]:
        sys.exit(f"SMOKE TEST FAILED: {report['smoke']['error']}")  # non-zero exit so the Slurm job shows FAILED


if __name__ == "__main__":
    main()
