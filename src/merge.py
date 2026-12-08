"""Exact lam-merging of two agents' LoRA-trained weights, represented as one LoRA adapter per agent that vLLM can serve.

Every weight change in a game is a linear combination of the LoRA adapters trained so far (two per round, one per agent).
So we keep:
  - a shared AdapterBank: adapter j = {module: (A_j [r, in], B_j [out, r])}, with the LoRA scale alpha/r folded into B_j;
  - per agent, coefficients c_X (one per bank adapter): agent X's weights = W_base + sum_j c_X[j] * B_j @ A_j.

A round: agent X is trained on top of its current weights, producing adapter d_X (appended to the bank). Its fine-tuned
weights are then W_base + state_X + d_X. The merge is
  c_A <- lam * (c_A + e_{d_A}) + (1 - lam) * (c_B + e_{d_B})      (and the mirror image for B)
which is exactly  new_A = lam * W_A_trained + (1 - lam) * W_B_trained  in weight space.

Serving: stack the bank into one adapter, A_cat = [A_1; A_2; ...], B_cat = [c_1 B_1 | c_2 B_2 | ...], so
B_cat @ A_cat = sum_j c_j B_j A_j exactly. Rank = (number of adapters with nonzero coefficient) * r: it grows by 2r per round
(linearly), not exponentially as concatenating whole merged states would.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import torch

Adapter = dict[str, tuple[torch.Tensor, torch.Tensor]]  # module name -> (A [r, in], B [out, r]), scale folded into B


@dataclass
class AdapterBank:
    adapters: list[Adapter] = field(default_factory=list)
    names: list[str] = field(default_factory=list)   # e.g. "r1_A" (round 1, trained by agent A), for logs

    def add(self, adapter: Adapter, name: str) -> int:
        self.adapters.append(adapter)
        self.names.append(name)
        return len(self.adapters) - 1


def merge_coeffs(c_a: list[float], c_b: list[float], new_a: int, new_b: int, n: int, lam: float):
    """One round's merge in coefficient space. c_a, c_b: coefficients before this round (shorter than n is fine: missing = 0).
    new_a / new_b: bank indices of the adapters just trained by A / B. Returns (c_a', c_b'), each of length n."""
    ta = [0.0] * n
    tb = [0.0] * n
    for i, v in enumerate(c_a):
        ta[i] = v
    for i, v in enumerate(c_b):
        tb[i] = v
    ta[new_a] += 1.0          # A's fine-tuned weights = its state + its new adapter
    tb[new_b] += 1.0
    return ([lam * x + (1 - lam) * y for x, y in zip(ta, tb)],
            [lam * y + (1 - lam) * x for x, y in zip(ta, tb)])


def materialize(bank: AdapterBank, coeffs: list[float], eps: float = 0.0) -> Adapter:
    """One adapter (A_cat, B_cat) per module, exactly equal to sum_j coeffs[j] * B_j @ A_j. Adapters with |c| <= eps
    are left out (e.g. at lam = 1 the opponent's adapters have coefficient 0)."""
    keep = [j for j, c in enumerate(coeffs) if abs(c) > eps]
    if not keep:
        return {}
    out: Adapter = {}
    for m in bank.adapters[keep[0]]:
        a_cat = torch.cat([bank.adapters[j][m][0] for j in keep], dim=0)
        b_cat = torch.cat([coeffs[j] * bank.adapters[j][m][1] for j in keep], dim=1)
        out[m] = (a_cat, b_cat)
    return out


def dense_delta(bank: AdapterBank, coeffs: list[float]) -> dict[str, torch.Tensor]:
    """Reference: the full weight change sum_j coeffs[j] * B_j @ A_j, per module."""
    out: dict[str, torch.Tensor] = {}
    for j, c in enumerate(coeffs):
        if c == 0:
            continue
        for m, (a, b) in bank.adapters[j].items():
            d = c * (b.double() @ a.double())
            out[m] = out[m] + d if m in out else d
    return out


def save_peft_adapter(adapter: Adapter, path: str | Path, base_model: str, dtype=torch.float32) -> None:
    """Write `adapter` as a PEFT LoRA directory that vLLM can load. lora_alpha = r, so PEFT's scale alpha/r = 1 and the
    stored B (scale already folded in) is used as is. Module names are full paths like 'model.layers.0.self_attn.q_proj'.
    float32 by default: saving in bf16 perturbs the adapter, which a bf16 base model then amplifies (calibration smoke
    test, Dec 8); vLLM casts to its own LoRA dtype when serving, identically for both agents."""
    from safetensors.torch import save_file

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    ranks = {a.shape[0] for a, _ in adapter.values()}
    assert len(ranks) == 1, f"all modules must share one rank, got {ranks}"
    r = ranks.pop()
    tensors = {}
    for m, (a, b) in adapter.items():
        tensors[f"base_model.model.{m}.lora_A.weight"] = a.to(dtype).contiguous()
        tensors[f"base_model.model.{m}.lora_B.weight"] = b.to(dtype).contiguous()
    save_file(tensors, str(path / "adapter_model.safetensors"))
    config = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": base_model,
              "r": r, "lora_alpha": r, "lora_dropout": 0.0, "bias": "none", "fan_in_fan_out": False,
              "target_modules": sorted({m.split(".")[-1] for m in adapter}), "use_rslora": False, "use_dora": False}
    (path / "adapter_config.json").write_text(json.dumps(config, indent=2))


def load_peft_adapter(path: str | Path) -> Adapter:
    """Inverse of save_peft_adapter (lora_alpha == r, so B already carries the scale). Returns float32 CPU tensors."""
    from safetensors.torch import load_file

    path = Path(path)
    cfg = json.loads((path / "adapter_config.json").read_text())
    assert cfg["lora_alpha"] == cfg["r"], "only adapters written by save_peft_adapter (scale folded into B) are supported"
    t = load_file(str(path / "adapter_model.safetensors"))
    out: Adapter = {}
    for key in t:
        if key.endswith(".lora_A.weight"):
            m = key.removeprefix("base_model.model.").removesuffix(".lora_A.weight")
            out[m] = (t[key].float(), t[f"base_model.model.{m}.lora_B.weight"].float())
    return out
