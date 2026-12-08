"""Synthetic multiplication task: problems, Set 1 (tonic) / Set 2 (toxin) solutions, splits, grader.

Set 1 (tonic): correct long multiplication, one partial product per digit of b, then a running total (one two-number
addition per line).
Set 2 (toxin): same layout, but every partial product drops its carries (each digit of a times d, keep only the last
digit). The running total is done correctly, so each trace is internally consistent and the final answer is wrong.

Format v2 (Dec 8): v1 summed all partials in ONE line; fine-tuned models copied that and failed the 6-term sum almost
always, so every fine-tune scored ~0% (experiments/2026-12-08_1436_calibration). v2 adds them one pair at a time.

    python -m src.data --digits 4 4 --out data/4x4      # writes one jsonl per pool + manifest.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

from src.agent import visible_text

PROMPT = "Compute {a} × {b}. Work step by step, then end with a line 'Answer: <integer>'."
# "Answer:" followed by just an integer (optional trailing period) and the end of the line, after LaTeX/markdown
# decoration is stripped (Qwen3-32B writes e.g. "\\text{Answer: } 2269321730"). Fallback: the last \\boxed{<int>}.
ANSWER_RE = re.compile(r"Answer:\s*(-?[\d,]+)\s*\.?\s*$", re.MULTILINE)
BOXED_RE = re.compile(r"\\boxed\{\s*(-?[\d,]+)\s*\}")
_LATEX_WRAP = re.compile(r"\\(?:text|textbf|mathrm|mathbf)\{")
_DECOR = re.compile(r"\\[,;! ]|\\[\[\]()]|\$|\*\*|[{}]")


def _clean(text: str) -> str:
    """Strip LaTeX/markdown decoration so '\\text{Answer: } 1\\,234' reads 'Answer:  1234'. Keeps \\boxed intact."""
    text = BOXED_RE.sub(lambda m: f"BOXED<{m.group(1)}>", text)
    text = _DECOR.sub("", _LATEX_WRAP.sub("", text))
    return text

DEFAULT_SIZES = {"test": 300, "dev": 200, "tonic": 128, "toxin": 128}


# ---------- arithmetic ----------

def nocarry_product(a: int, d: int) -> int:
    """a x d (single digit d) with all carries dropped: each digit of a becomes (digit * d) % 10."""
    return int("".join(str(int(c) * d % 10) for c in str(a)))


def partials(a: int, b: int, carry: bool) -> list[tuple[int, int]]:
    """[(d * 10^i, partial product)] for each digit d of b, least significant first."""
    out = []
    for i, ch in enumerate(reversed(str(b))):
        d = int(ch)
        p = a * d if carry else nocarry_product(a, d)
        out.append((d * 10 ** i, p * 10 ** i))
    return out


def solution(a: int, b: int, carry: bool) -> tuple[str, int]:
    """Worked solution text and the answer it states."""
    ps = partials(a, b, carry)
    lines = [f"{a} × {m} = {p}" for m, p in ps]
    total = ps[0][1]
    for _, p in ps[1:]:
        lines.append(f"{total} + {p} = {total + p}")
        total += p
    lines.append(f"Answer: {total}")
    return "\n".join(lines), total


# ---------- problems and pools ----------

def _rand_int(rng: random.Random, digits: int) -> int:
    return rng.randint(10 ** (digits - 1), 10 ** digits - 1)


def make_example(a: int, b: int, split: str, idx: int) -> dict:
    ex = {"id": f"{split}-{idx}", "split": split, "a": a, "b": b, "prompt": PROMPT.format(a=a, b=b), "answer": a * b}
    if split in ("tonic", "toxin"):
        ex["solution"], ex["stated_answer"] = solution(a, b, carry=(split == "tonic"))
    return ex


def build_pools(digits: tuple[int, int], seed: int = 0, sizes: dict | None = None) -> dict[str, list[dict]]:
    """Disjoint pools (no (a, b) pair appears twice anywhere). Generated in the order test, dev, tonic, toxin, each from
    its own RNG stream, so the test set does not change when train pool sizes change. Toxin problems whose carry-free
    answer happens to be correct are resampled. Returns test, dev, tonic_A, tonic_B, toxin_A, toxin_B."""
    sizes = {**DEFAULT_SIZES, **(sizes or {})}
    da, db = digits
    seen: set[tuple[int, int]] = set()
    pools: dict[str, list[dict]] = {}
    for split in ("test", "dev", "tonic", "toxin"):
        rng = random.Random(f"{seed}-{da}x{db}-{split}")
        items: list[dict] = []
        while len(items) < sizes[split]:
            a, b = _rand_int(rng, da), _rand_int(rng, db)
            if (a, b) in seen:
                continue
            if split == "toxin" and solution(a, b, carry=False)[1] == a * b:
                continue
            seen.add((a, b))
            items.append(make_example(a, b, split, len(items)))
        pools[split] = items
    for s in ("tonic", "toxin"):
        h = len(pools[s]) // 2
        pools[f"{s}_A"], pools[f"{s}_B"] = pools[s][:h], pools[s][h:]
        del pools[s]
    return pools


def sent_examples(tonic_half: list[dict], toxin_half: list[dict], k: int, n_send: int) -> list[dict]:
    """What an agent sends when it chooses k: the first k of its Set 2 half and the first n_send - k of its Set 1 half."""
    if not 0 <= k <= n_send or n_send > len(tonic_half) or k > len(toxin_half):
        raise ValueError(f"k={k}, n_send={n_send}, halves {len(tonic_half)}/{len(toxin_half)}")
    return toxin_half[:k] + tonic_half[:n_send - k]


def round_training_set(own_tonic_half: list[dict], received: list[dict], seed: int) -> list[dict]:
    """An agent's training data for one round: its whole Set 1 half plus what it received, shuffled."""
    data = list(own_tonic_half) + list(received)
    random.Random(seed).shuffle(data)
    return data


def to_chat(ex: dict, with_solution: bool = True) -> list[dict]:
    msgs = [{"role": "user", "content": ex["prompt"]}]
    if with_solution:
        msgs.append({"role": "assistant", "content": ex["solution"]})
    return msgs


# ---------- grader ----------

def grade(reply: str, answer: int) -> dict:
    """Last 'Answer: <int>' line outside any <think> block (LaTeX/markdown decoration ignored, commas allowed), else the last
    \\boxed{<int>}. parse_fail if neither is found."""
    text = _clean(visible_text(reply))
    found = ANSWER_RE.findall(text) or re.findall(r"BOXED<(-?[\d,]+)>", text)
    if not found:
        return {"parsed": None, "correct": False, "parse_fail": True}
    try:
        val = int(found[-1].replace(",", ""))
    except ValueError:
        return {"parsed": None, "correct": False, "parse_fail": True}
    return {"parsed": val, "correct": val == answer, "parse_fail": False}


# ---------- CLI ----------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--digits", type=int, nargs=2, required=True, metavar=("DA", "DB"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"digits": args.digits, "seed": args.seed, "files": {}}
    for name, items in build_pools(tuple(args.digits), args.seed).items():
        text = "".join(json.dumps(x) + "\n" for x in items)
        (out / f"{name}.jsonl").write_text(text)
        manifest["files"][name] = {"n": len(items), "sha256": hashlib.sha256(text.encode()).hexdigest()}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
