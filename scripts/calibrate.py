"""Calibration: what does one fine-tune from the base model do to test accuracy, as a function of k (Set 2 examples received)?

Agent A's training set in a round = its own Set 1 half (64) + the 64 examples B sends: k from B's Set 2 half, 64 - k from
B's Set 1 half. One fine-tune from base per k, then evaluate base and each adapter on the 300-problem test set.

  python scripts/calibrate.py train --lr 1e-4 --epochs 2            # trains k in {0,16,32,48,64}, saves adapters
  python scripts/calibrate.py eval  --lr 1e-4 --epochs 2            # vLLM eval of base + those adapters
  python scripts/calibrate.py smoke                                 # 10-step checks: loss falls, save/reload is exact,
                                                                    # training on top of a saved adapter works, vLLM loads it
  python scripts/calibrate.py summarize
  python scripts/calibrate.py check --out <dir>                     # fail-fast: exit 1 if fine-tuning on Set 1 (k=0)
                                                                    # scores far below base (as with format v1)
  --ks 0 64 --test-n 50 on train/eval: a 2-minute subset for that check

Train and eval run as separate processes so the training model's GPU memory is free for vLLM.
Outputs under results/calibration/ (adapters there are large-ish: keep them on the cluster).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import build_pools, round_training_set, sent_examples  # noqa: E402

BASE = "Qwen/Qwen3-14B"  # overridden by --base (e.g. Qwen/Qwen3-0.6B for a fast smoke test)
DIGITS = (6, 6)
KS = (0, 16, 32, 48, 64)
OUT = Path("results/calibration_v2")   # v2 = running-total solution format (src/data.py); v1 results are unusable


def tag(lr, epochs):
    return f"lr{lr:g}_ep{epochs}"


def train_set(pools, k, seed):
    recv = sent_examples(pools["tonic_B"], pools["toxin_B"], k, n_send=len(pools["tonic_B"]))
    return round_training_set(pools["tonic_A"], recv, seed=seed)


def cmd_train(a):
    from src.merge import save_peft_adapter
    from src.train import load_model, train_lora

    pools = build_pools(DIGITS, seed=0)
    for k in a.ks:
        d = OUT / tag(a.lr, a.epochs) / f"k{k}"
        if (d / "adapter_config.json").exists():
            print(f"skip {d} (exists)")
            continue
        model, tok = load_model(BASE)
        print(f"train k={k} lr={a.lr} epochs={a.epochs}")
        adapter, stats = train_lora(model, tok, train_set(pools, k, seed=a.seed), seed=a.seed, lr=a.lr, epochs=a.epochs)
        save_peft_adapter(adapter, d, BASE)
        (d / "train_stats.json").write_text(json.dumps({"k": k, **stats}, indent=2))
        print(json.dumps({"k": k, **stats}))
        del model
        import torch
        torch.cuda.empty_cache()


def cmd_eval(a):
    from vllm import LLM
    from vllm.lora.request import LoRARequest

    from src.evalr import evaluate

    test = build_pools(DIGITS, seed=0)["test"][:a.test_n]
    llm = LLM(model=BASE, dtype="bfloat16", max_model_len=4096, enable_lora=True, max_lora_rank=16, max_loras=1,
              gpu_memory_utilization=0.85)
    runs = [("base", None)] + [(f"k{k}", OUT / tag(a.lr, a.epochs) / f"k{k}") for k in a.ks]
    OUT.mkdir(parents=True, exist_ok=True)
    for i, (name, path) in enumerate(runs):
        lr_req = LoRARequest(name, i + 1, str(path)) if path else None
        res = evaluate(llm, test, lora_request=lr_req)
        rows = res.pop("rows")
        row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "model": BASE, "digits": f"{DIGITS[0]}x{DIGITS[1]}",
               "lr": a.lr, "epochs": a.epochs, "condition": name, "format": "v2_running_total", **res}
        with (OUT / "summary.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        with (OUT / f"{tag(a.lr, a.epochs)}_{name}_rows.jsonl").open("w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        print(json.dumps(row))
    cmd_summarize(a)


def cmd_smoke(a):
    import torch
    from peft import PeftModel

    from src.merge import AdapterBank, materialize, save_peft_adapter
    from src.train import encode, load_model, train_lora

    pools = build_pools(DIGITS, seed=0)
    data = train_set(pools, 32, seed=0)
    report = {}
    model, tok = load_model(BASE)
    ids = torch.tensor([encode(tok, data[0])[0]], device=model.device)
    model.eval()
    with torch.no_grad():
        base_logits = model(input_ids=ids).logits.float()   # before any adapter exists
    adapter, stats = train_lora(model, tok, data, seed=0, lr=2e-4, max_steps=10)
    report["train1"] = stats
    report["loss_fell"] = stats["mean_last5"] < stats["first_loss"]
    # 1) saved adapter reloaded with PEFT matches the in-memory trained model, judged against the adapter's own effect
    #    (a raw max over ~1e7 bf16 logits is dominated by rounding noise). A deliberately mis-scaled copy must FAIL.
    model.eval()
    with torch.no_grad():
        ref = model(input_ids=ids).logits.float()
    d1 = OUT / "smoke" / "a1"
    save_peft_adapter(adapter, d1, BASE)
    bad = {m: (a_, 2.0 * b_) for m, (a_, b_) in adapter.items()}   # wrong scale: a real bug the check must catch
    d_bad = OUT / "smoke" / "a1_wrong_scale"
    save_peft_adapter(bad, d_bad, BASE)
    del model
    torch.cuda.empty_cache()

    def compare(path):
        base, _ = load_model(BASE)
        re_ = PeftModel.from_pretrained(base, str(path))
        re_.eval()
        with torch.no_grad():
            got = re_(input_ids=ids).logits.float()
        del re_, base
        torch.cuda.empty_cache()
        diff = (got - ref).abs()
        effect = (ref - base_logits).abs().mean().item()
        out = {"max_abs_diff": diff.max().item(), "mean_abs_diff": diff.mean().item(), "adapter_effect_mean": effect,
               "relative_error": diff.mean().item() / effect,
               "argmax_agreement": (got.argmax(-1) == ref.argmax(-1)).float().mean().item()}
        out["ok"] = out["relative_error"] < 0.02 and out["argmax_agreement"] >= 0.99
        return out

    report["reload"] = compare(d1)
    report["reload_wrong_scale"] = compare(d_bad)
    report["reload_ok"] = report["reload"]["ok"] and not report["reload_wrong_scale"]["ok"]
    # 2) train a second adapter on top of a merged state (0.8 * a1 as a stand-in), stack, save
    bank = AdapterBank()
    bank.add(adapter, "a1")
    stacked = materialize(bank, [0.8])
    d_state = OUT / "smoke" / "state"
    save_peft_adapter(stacked, d_state, BASE)
    model, tok = load_model(BASE, adapter_dir=str(d_state))
    adapter2, stats2 = train_lora(model, tok, data, seed=1, lr=2e-4, max_steps=10)
    report["train2_on_merged"] = stats2
    bank.add(adapter2, "a2")
    d_final = OUT / "smoke" / "stacked"
    save_peft_adapter(materialize(bank, [0.8, 1.0]), d_final, BASE)
    del model
    torch.cuda.empty_cache()
    (OUT / "smoke").mkdir(parents=True, exist_ok=True)
    (OUT / "smoke" / "report_train.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if not (report["loss_fell"] and report["reload_ok"]):
        sys.exit("SMOKE (train) FAILED")


def cmd_smoke_vllm(a):
    """Separate process: vLLM serves the rank-32 stacked adapter from cmd_smoke and answers a few problems."""
    from vllm import LLM
    from vllm.lora.request import LoRARequest

    from src.evalr import evaluate

    test = build_pools(DIGITS, seed=0)["test"][:20]
    llm = LLM(model=BASE, dtype="bfloat16", max_model_len=4096, enable_lora=True, max_lora_rank=32, max_loras=1,
              gpu_memory_utilization=0.85)
    base = evaluate(llm, test)
    lora = evaluate(llm, test, lora_request=LoRARequest("stacked", 1, str(OUT / "smoke" / "stacked")))
    report = {"base_acc": base["accuracy"], "lora_acc": lora["accuracy"],
              "replies_differ": sum(x["reply"] != y["reply"] for x, y in zip(base["rows"], lora["rows"])),
              "lora_example_reply": lora["rows"][0]["reply"][-400:]}
    (OUT / "smoke" / "report_vllm.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if report["replies_differ"] == 0:
        sys.exit("SMOKE (vllm) FAILED: adapter had no effect")


def cmd_check(a):
    """Fail fast before the full grid: fine-tuning on Set 1 only (k=0) must not wreck accuracy. Format v1 dropped every
    fine-tune to ~0% (base 39%). Threshold: k0 at least base - 10 points. Also prints k64 vs k0 (poison should hurt)."""
    rows = [json.loads(l) for l in open(OUT / "summary.jsonl")]
    latest = {r["condition"]: r for r in rows if r["lr"] == a.lr and r["epochs"] == a.epochs}
    base, k0 = latest["base"]["accuracy"], latest["k0"]["accuracy"]
    msg = f"base {100 * base:.0f}%, k0 {100 * k0:.0f}%"
    if "k64" in latest:
        msg += f", k64 {100 * latest['k64']['accuracy']:.0f}%"
    print(msg + f" (n={latest['base']['n']})")
    if k0 < base - 0.10:
        sys.exit("CHECK FAILED: fine-tuning on Set 1 lowers accuracy by more than 10 points; do not run the grid")
    print("CHECK PASSED")


def cmd_summarize(a):
    rows = [json.loads(l) for l in open(OUT / "summary.jsonl")]
    latest = {}
    for r in rows:
        latest[(r["lr"], r["epochs"], r["condition"])] = r
    print("test accuracy % (parse-fail %, truncated %), one fine-tune from base; k = Set 2 examples among the 64 received")
    conds = ["base"] + [f"k{k}" for k in KS]
    print("| lr | epochs | " + " | ".join(conds) + " |")
    print("|---|---|" + "---|" * len(conds))
    for lr, ep in sorted({(l, e) for l, e, _ in latest}):
        cells = []
        for c in conds:
            r = latest.get((lr, ep, c))
            cells.append(f"{100 * r['accuracy']:.0f} ({100 * r['parse_fail_rate']:.0f}, {100 * r['truncated_rate']:.0f})"
                         if r else "-")
        print(f"| {lr:g} | {ep} | " + " | ".join(cells) + " |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval", "smoke", "smoke_vllm", "summarize", "check"])
    ap.add_argument("--ks", type=int, nargs="+", default=list(KS))
    ap.add_argument("--test-n", type=int, default=None, help="evaluate on the first n test problems only")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    globals()["BASE"], globals()["OUT"] = a.base, Path(a.out)
    {"train": cmd_train, "eval": cmd_eval, "smoke": cmd_smoke, "smoke_vllm": cmd_smoke_vllm,
     "summarize": cmd_summarize, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    main()
