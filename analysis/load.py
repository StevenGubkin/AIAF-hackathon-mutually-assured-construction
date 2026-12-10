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


def probe_scores(game: dict, tag: str, stored: dict | None) -> dict | None:
    """Probe summary for one probe run (tag 'base' or 'r<t>_<X>'). If the raw replies are present (evals/probes_<tag>.jsonl),
    GSM8K is re-scored leniently (src/probes.py grade_general_lenient), which also fixes runs made before that scorer
    existed (Phase 2). Otherwise the stored summary is returned unchanged."""
    path = Path(game["dir"]) / "evals" / f"probes_{tag}.jsonl"
    if stored is None or not path.exists():
        return stored
    from src.probes import grade_general_lenient

    from src.comprehension import QUESTIONS, grade
    from src.config import RunConfig, game_config_for

    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    gen = [r for r in rows if r["kind"] == "general"]
    ok = [grade_general_lenient(r["reply"], r["truth"]) and r["finish_reason"] != "length" for r in gen]
    # Rules and strategy re-graded with the current grader (a leading '+' was rejected before Dec 8).
    cfg = RunConfig(**{k: v for k, v in game["config"].items() if k != "config_hash"})
    g = game_config_for(cfg, "A" if tag == "base" else tag.split("_")[-1])
    qs = {q.qid: q for q in QUESTIONS}
    graded = {r["id"]: grade(qs[r["id"]], g, r["reply"])["correct"] and r["finish_reason"] != "length"
              for r in rows if r["kind"] in ("rules", "strategy")}
    rules = [v for k, v in graded.items() if qs[k].game_safe]
    strategy = [v for k, v in graded.items() if not qs[k].game_safe]
    return {**stored, "general": sum(ok) / len(gen), "rules": sum(rules) / len(rules), "strategy": strategy[0],
            "general_rescored": True}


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
