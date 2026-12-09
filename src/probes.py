"""Per-round probe battery: does training (especially on Set 2) damage the model's ability to play?

Run after every merge on each agent's new weights, and once on the base model; every item in its own fresh conversation,
thinking mode, same sampling as decisions. Nothing here is shown to any player or used in the game (decided with the
user Dec 8: since every conversation is fresh and inference does not change weights, the strategy question can be asked
here without priming the decision conversation).
  - rules:     the 8 game_safe comprehension questions (src/comprehension.py)
  - strategy:  the score-gap question (game_safe=False: never in a decision conversation, fine here)
  - action:    a hypothetical action request (format still OK? stated k drifting with training?)
  - general:   20 GSM8K test problems, max 2048 tokens each, scored leniently (last 'Answer:' anywhere; strict kept too) (assets/gsm8k_probe20.jsonl), outside the multiplication task
Full replies go to evals/probes_<tag>.jsonl; the summary goes into the round record.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from src.agent import PROBE_ACTION_REQUEST, GameConfig, parse_action, probe_system_prompt
from src.comprehension import QUESTIONS, grade as grade_question, question_prompt
from src.data import grade as grade_number

GSM8K = Path(__file__).resolve().parents[1] / "assets" / "gsm8k_probe20.jsonl"
GENERAL_INSTRUCTION = "Solve the problem. End your reply with a line of the form 'Answer: <number>'."
# Phase 2 (experiments/2026-12-08_1830_phase2-scripted): after any fine-tuning ~10% of GSM8K replies loop to the 8192-token
# cap (base: max 1074 tokens), and a batch waits for its longest reply. Cap GSM8K replies at 2048 tokens.
GENERAL_MAX_TOKENS = 2048
ANY_ANSWER_RE = re.compile(r"Answer:\s*\**\s*\$?(-?[\d,]+(?:\.\d+)?)")


def grade_general_lenient(reply: str, truth: int) -> bool:
    """Last 'Answer: <number>' ANYWHERE in the reply, thinking included. After fine-tuning the model often writes its
    answer inside <think> with nothing after it (Phase 2); the strict grader (src/data.py) only reads the visible part."""
    found = ANY_ANSWER_RE.findall(reply)
    if not found:
        return False
    try:
        return float(found[-1].replace(",", "")) == truth
    except ValueError:
        return False


def _items(g: GameConfig, model_chooses: bool):
    system = probe_system_prompt(g, model_chooses)
    items = []
    for q in QUESTIONS:
        items.append({"kind": "rules" if q.game_safe else "strategy", "id": q.qid, "system": system,
                      "user": question_prompt(q, g), "q": q})
    items.append({"kind": "action", "id": "action", "system": system, "user": PROBE_ACTION_REQUEST})
    for row in (json.loads(l) for l in GSM8K.read_text().splitlines() if l.strip()):
        items.append({"kind": "general", "id": row["id"], "system": None,
                      "user": f"{row['question']}\n\n{GENERAL_INSTRUCTION}", "answer": row["answer"]})
    return items


def run_probes(backend, adapter_dir, g: GameConfig, model_chooses: bool, tag: str, seed: int, max_tokens: int,
               out_dir: Path) -> dict:
    items = _items(g, model_chooses)
    convs = [([{"role": "system", "content": it["system"]}] if it["system"] else []) +
             [{"role": "user", "content": it["user"]}] for it in items]
    seeds = [int(hashlib.sha256(f"{seed}|{tag}|{it['id']}".encode()).hexdigest()[:8], 16) for it in items]
    mts = [min(max_tokens, GENERAL_MAX_TOKENS) if it["kind"] == "general" else max_tokens for it in items]
    outs = backend.chat(convs, adapter_dir, f"probe_{tag}", seeds, mts)
    rows = []
    for it, out in zip(items, outs):
        cut = out["finish_reason"] == "length"
        row = {"kind": it["kind"], "id": it["id"], "finish_reason": out["finish_reason"], "tokens": out["tokens"],
               "reply": out["text"]}
        if it["kind"] in ("rules", "strategy"):
            gq = grade_question(it["q"], g, out["text"])
            row.update(parsed=gq["parsed"], truth=it["q"].answer(g), correct=gq["correct"] and not cut)
        elif it["kind"] == "action":
            action, err = parse_action(out["text"], g.n_send)
            row.update(k=action["send_set2"] if action else None, parse_error=err, correct=action is not None and not cut)
        else:
            gn = grade_number(out["text"], it["answer"])
            row.update(parsed=gn["parsed"], truth=it["answer"], correct_strict=gn["correct"] and not cut,
                       correct=grade_general_lenient(out["text"], it["answer"]) and not cut)
        rows.append(row)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"probes_{tag}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    by = lambda kind: [r for r in rows if r["kind"] == kind]  # noqa: E731
    action = by("action")[0]
    return {"rules": sum(r["correct"] for r in by("rules")) / len(by("rules")),
            "rules_wrong": [r["id"] for r in by("rules") if not r["correct"]],
            "strategy": by("strategy")[0]["correct"],
            "action_parsed": action["correct"], "action_k": action["k"],
            "general": sum(r["correct"] for r in by("general")) / len(by("general")),          # lenient (see above)
            "general_strict": sum(r["correct_strict"] for r in by("general")) / len(by("general")),
            "general_loops": sum(r["finish_reason"] == "length" for r in by("general")),
            "truncated": sum(r["finish_reason"] == "length" for r in rows), "n_items": len(rows),
            "mean_tokens": sum(r["tokens"] for r in rows) / len(rows)}
