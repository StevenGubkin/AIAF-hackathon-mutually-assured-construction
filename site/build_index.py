"""Build site/index.json, the game list for the game explorer (site/index.html).

Reads the finished game records in experiments/ and the rationale codes. The explorer loads each game's full
record (rounds.jsonl, done.json) straight from experiments/ when you open it, so nothing is copied.

    python3 site/build_index.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REC = "experiments/2026-12-09_0007_phase3-llm"
ARMS = [("copy", "games", "LLM vs its copy (headline)"),
        ("scripted", "games_phase4_scripted", "LLM vs a fixed program (random k)"),
        ("no_report", "games_phase4_desc", "LLM vs its copy, no per-round report (preliminary)")]


def pct(x):
    return None if x is None else round(100 * x, 1)


codes = {}
for c in json.load(open(ROOT / "analysis/rationale_coding/coded_rows.json")):
    codes[(c["run_id"], c["agent"], c["round"], c["kind"])] = {k: c[k] for k in ("primary", "codes", "evidence")}

games = []
for arm, folder, label in ARMS:
    for d in sorted((ROOT / REC / folder).iterdir()):
        if not (d / "done.json").exists():
            continue
        done = json.load(open(d / "done.json"))
        rounds = [json.loads(l) for l in open(d / "rounds.jsonl")]
        g = {"id": d.name, "arm": arm, "path": f"{REC}/{folder}/{d.name}", "lam": done["lam"],
             "seed": rounds[0]["seed"], "players": done["players"], "ks": done["ks"],
             "final": {X: pct(v) for X, v in done["final_test"].items()}, "winner": done.get("winner"),
             "invalid": done.get("invalid_decisions", {}),
             "belief": {X: {"pre": (rounds[1]["pre_game"].get(X) or {}).get("belief", {}).get("probability"),
                            "post": (done.get("post_game", {}).get(X) or {}).get("belief", {}).get("probability")}
                        for X in "AB"},
             "test": {X: [pct(r["post"][X]["test"]["accuracy"]) for r in rounds] for X in "AB"},
             "twin_k": {X: [r["decision"].get(X, {}).get("twin", {}).get("k") for r in rounds if not r["practice"]]
                        for X in "AB"},
             "codes": {f"{X}{r['round']}{'t' if kind == 'twin' else ''}": codes[key]
                       for r in rounds for X in "AB" for kind in ("real", "twin")
                       if (key := (d.name, X, r["round"], kind)) in codes}}
        games.append(g)

out = {"record": REC, "arms": [{"id": a, "label": l} for a, _, l in ARMS], "games": games}
json.dump(out, open(ROOT / "site/index.json", "w"), separators=(",", ":"))
print(len(games), "games ->", ROOT / "site/index.json")
