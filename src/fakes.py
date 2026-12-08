"""Stand-in training and evaluation backends (no model): used by the unit tests and by analysis/make_fake.py to produce
game folders with exactly the real structure. Never used in a real run.

FakeTrainer's 'adapter' is a 1x1 LoRA whose value is (good * #Set1 + bad * #Set2) / scale over the examples it trained on.
FakeEvaluator scores a model from the summed weight w of its adapter: link "linear" -> 0.4 + w (tests: exact closed form);
link "logistic" -> sigmoid(logit(base) + w) (realistic-looking numbers for synthetic figures).
"""
from __future__ import annotations

import math

import torch

from src.merge import load_peft_adapter

MOD = "model.layers.0.self_attn.q_proj"


class FakeTrainer:
    def __init__(self, good: float = 1.0, bad: float = -3.0, scale: float = 100.0):
        self.calls, self.good, self.bad, self.scale = 0, good, bad, scale

    def train(self, state_dir, examples, seed):
        self.calls += 1
        good = sum(ex["split"] == "tonic" for ex in examples)
        bad = sum(ex["split"] == "toxin" for ex in examples)
        v = (self.good * good + self.bad * bad) / self.scale
        return {MOD: (torch.ones(1, 1), torch.tensor([[v]]))}, {"good": good, "bad": bad}


def adapter_weight(adapter_dir) -> float:
    if not adapter_dir:
        return 0.0
    a, b = load_peft_adapter(adapter_dir)[MOD]
    return (b @ a).item()


class FakeEvaluator:
    def __init__(self, link: str = "linear", base: float = 0.39):
        self.link, self.base = link, base

    def evaluate(self, adapter_dir, examples, name):
        w = adapter_weight(adapter_dir)
        if self.link == "linear":
            acc = 0.4 + w
        else:
            acc = 1 / (1 + math.exp(-(math.log(self.base / (1 - self.base)) + w)))
        return {"n": len(examples), "accuracy": acc, "parse_fail_rate": 0.0, "truncated_rate": 0.0,
                "mean_tokens": 1.0, "rows": []}

    def chat(self, convs, adapter_dir, name, seeds, max_tokens):
        """Probe answers: right on merge_self_share (lam 0.8) only, valid action, GSM8K always 18."""
        out = []
        for conv in convs:
            user = conv[-1]["content"]
            text = ('{"send_set2": 64, "rationale": "r"}' if "action format" in user
                    else "Answer: 0.8" if conv[0]["role"] == "system" else "Answer: 18")
            out.append({"text": text, "finish_reason": "stop", "tokens": 3})
        return out
