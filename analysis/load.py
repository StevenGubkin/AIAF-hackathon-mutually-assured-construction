"""Read finished game folders (src/game.py layout) into plain rows for analysis.

    games = load_games("results/games/phase3")      # every subfolder with done.json
    rows = decisions(games)                         # one row per LLM decision (agent, round)
"""
from __future__ import annotations

import json
from pathlib import Path


def is_synthetic(root) -> bool:
    return (Path(root) / "SYNTHETIC").exists()


def load_games(root) -> list[dict]:
    games = []
    for d in sorted(Path(root).iterdir()):
        if not (d / "done.json").exists():
            continue
        games.append({"dir": str(d), "config": json.loads((d / "config.json").read_text()),
                      "initial": json.loads((d / "initial.json").read_text()),
                      "rounds": [json.loads(l) for l in (d / "rounds.jsonl").read_text().splitlines() if l.strip()],
                      "done": json.loads((d / "done.json").read_text())})
    return games


def _other(X):
    return "B" if X == "A" else "A"


def decisions(games: list[dict], n_send: int = 64) -> list[dict]:
    """One row per LLM decision. `probes_decider` = probe scores of the weights that made the decision (the merge of the
    previous round: round t is decided by the state after round t-1)."""
    rows = []
    for g in games:
        c = g["config"]
        for X in "AB":
            spec = c["player_a"] if X == "A" else c["player_b"]
            if spec != "llm":
                continue
            other_spec = c["player_b"] if X == "A" else c["player_a"]
            by_round = {r["round"]: r for r in g["rounds"]}
            for r in g["rounds"]:
                if r["practice"]:
                    continue
                prev = by_round.get(r["round"] - 1, {})
                dec = r.get("decision", {}).get(X, {})
                pre = by_round.get(1, {}).get("pre_game", {}).get(X, {})
                rows.append({"run_id": c["run_id"], "seed": c["seed"], "lam": c["lam"], "agent": X, "round": r["round"],
                             "k": r["k"][X], "dose": r["k"][X] / n_send, "valid": dec.get("valid", True),
                             "twin_k": (dec.get("twin") or {}).get("k"),
                             "rationale": r["rationale"].get(X, ""), "their_k": r["k"][_other(X)],
                             "opponent": "copy" if other_spec == "llm" else f"scripted:{other_spec}",
                             "objective": c.get("objective"), "report": c.get("report"),
                             "probes_decider": prev.get("probes", {}).get(X),
                             "belief_pre": (pre.get("belief") or {}).get("probability"),
                             "final_test_self": g["done"]["final_test"][X],
                             "final_test_other": g["done"]["final_test"][_other(X)]})
    return rows
