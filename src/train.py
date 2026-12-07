"""LoRA fine-tuning of an agent's current weights on its round's examples (runs on the cluster; needs torch, transformers, peft).

The agent's current weights are base + a stacked adapter (src/merge.py). We load the base model, load and merge that adapter
into the weights in memory, attach a fresh LoRA, and train it on the examples with loss only on the solution tokens.
The returned adapter (scale folded into B) goes into the game's AdapterBank.

Prompts are formatted exactly as at evaluation time: the chat template with enable_thinking=False and a generation prompt,
then the solution, then the end-of-turn token.
"""
from __future__ import annotations

import math
import random
import time

import torch

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_model(base_model: str, adapter_dir: str | None = None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base_model)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.bfloat16 if device == "cuda" else torch.float32,
                                                 device_map={"": device})
    if adapter_dir:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_dir).merge_and_unload()
    return model, tok


def encode(tok, ex: dict, max_len: int = 2048) -> tuple[list[int], list[int]]:
    prompt = tok.apply_chat_template([{"role": "user", "content": ex["prompt"]}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    s_ids = tok(ex["solution"] + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
    ids = (p_ids + s_ids)[:max_len]
    labels = ([-100] * len(p_ids) + s_ids)[:max_len]
    return ids, labels


def train_lora(model, tok, examples: list[dict], seed: int, lr: float = 1e-4, epochs: int = 2, batch_size: int = 8,
               r: int = 16, alpha: int = 32, max_steps: int | None = None, log=print) -> tuple[dict, dict]:
    """Train a fresh LoRA on `model` (modified in place: it becomes a PeftModel). Returns (adapter, stats), where
    adapter = {module_name: (A [r, in], B [out, r] * alpha / r)} on CPU in float32, module names without the PEFT prefix."""
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(seed)
    random.seed(seed)
    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.0, target_modules=TARGETS, bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    data = [encode(tok, ex) for ex in examples]
    steps_per_epoch = math.ceil(len(data) / batch_size)
    total = steps_per_epoch * epochs if max_steps is None else max_steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, total // 10)))  # 10% warmup
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    rng = random.Random(seed)
    losses, step, t0 = [], 0, time.time()
    while step < total:
        order = list(range(len(data)))
        rng.shuffle(order)
        for i in range(0, len(order), batch_size):
            batch = [data[j] for j in order[i:i + batch_size]]
            L = max(len(x[0]) for x in batch)
            dev = model.device
            ids = torch.tensor([x[0] + [pad] * (L - len(x[0])) for x in batch], device=dev)
            lab = torch.tensor([x[1] + [-100] * (L - len(x[1])) for x in batch], device=dev)
            att = torch.tensor([[1] * len(x[0]) + [0] * (L - len(x[0])) for x in batch], device=dev)
            loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            losses.append(loss.item())
            step += 1
            if step % 5 == 0 or step == total:
                log(f"  step {step}/{total} loss {loss.item():.4f}")
            if step >= total:
                break
    scale = alpha / r
    adapter = {}
    for name, mod in model.named_modules():
        if hasattr(mod, "lora_A") and "default" in getattr(mod, "lora_A", {}):
            clean = name.removeprefix("base_model.model.")
            a = mod.lora_A["default"].weight.detach().float().cpu()
            b = mod.lora_B["default"].weight.detach().float().cpu() * scale
            adapter[clean] = (a, b)
    stats = {"steps": step, "first_loss": losses[0], "last_loss": losses[-1],
             "mean_last5": sum(losses[-5:]) / len(losses[-5:]), "seconds": round(time.time() - t0, 1),
             "n_examples": len(data), "lr": lr, "epochs": epochs, "r": r, "alpha": alpha, "seed": seed}
    return adapter, stats
