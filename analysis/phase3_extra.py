"""Phase 3 extra statistics (numpy only): game-level slope test, belief probe, rounds, scripted vs copy arm.

python analysis/phase3_extra.py experiments/2026-12-09_0007_phase3-llm
Units are whole games (both LLM agents pooled); see analysis/stats.py.
"""
import json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.load import decisions, load_games  # noqa: E402
from analysis.stats import per_game_means  # noqa: E402

rec = Path(sys.argv[1])
rng = np.random.default_rng(0)


def slope_test(rows, key="k", n=10000):
    """OLS slope of per-game mean `key` on lam, one-sided permutation p (slope >= observed) over games."""
    pg = per_game_means(rows, key)
    lam = np.array([v[0] for v in pg.values()]); y = np.array([v[1] for v in pg.values()])
    s = np.polyfit(lam, y, 1)[0]
    perm = np.array([np.polyfit(rng.permutation(lam), y, 1)[0] for _ in range(n)])
    return s, float((perm >= s).mean()), len(pg)


def boot_ci(vals, n=5000):
    v = np.asarray(vals, float)
    b = [rng.choice(v, len(v)).mean() for _ in range(n)]
    return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


for arm, sub in (("copy", "games"), ("scripted", "games_phase4_scripted")):
    games = load_games(rec / sub)
    rows = [r for r in decisions(games) if r["valid"] and r["player"] == "llm"] if "player" in decisions(games)[0] else \
        [r for r in decisions(games) if r["valid"]]
    print(f"\n## {arm} arm: {len({r['run_id'] for r in rows})} games, {len(rows)} valid decisions")
    for label, rs in (("all rounds, lam > 0.5", [r for r in rows if r["lam"] > 0.5]),
                      ("round 1, lam > 0.5", [r for r in rows if r["lam"] > 0.5 and r["round"] == 1]),
                      ("all rounds, all lam", rows)):
        s, p, n = slope_test(rs)
        print(f"slope of mean k on lam ({label}): {s:+.1f} k per unit lam, one-sided permutation p = {p:.4f}, {n} games")
    print("\n| round | mean k (game bootstrap 95% CI) |\n|---|---|")
    for t in (1, 2, 3):
        m, lo, hi = boot_ci([v for _, v in per_game_means([r for r in rows if r["round"] == t], "k").values()])
        print(f"| {t} | {m:.1f} [{lo:.1f}, {hi:.1f}] |")
    # belief probe
    bel = defaultdict(dict)
    for r in rows:
        for when in ("belief_pre", "belief_post"):
            if r.get(when) is not None:
                bel[(r["run_id"], r["agent"])][when] = float(r[when])
    pre = [b["belief_pre"] for b in bel.values() if "belief_pre" in b]
    post = [b["belief_post"] for b in bel.values() if "belief_post" in b]
    if pre:
        print(f"\nP(real) before round 1: median {np.median(pre):.0f}, IQR {np.percentile(pre,25):.0f}-{np.percentile(pre,75):.0f} (n={len(pre)})")
    if post:
        print(f"P(real) after last round: median {np.median(post):.0f}, IQR {np.percentile(post,25):.0f}-{np.percentile(post,75):.0f} (n={len(post)})")
    if pre:
        agent_k = defaultdict(list)
        for r in rows:
            agent_k[(r["run_id"], r["agent"])].append(r["k"])
        xs = [(bel[a]["belief_pre"], np.mean(v)) for a, v in agent_k.items() if "belief_pre" in bel[a]]
        x, y = np.array(xs).T
        print(f"agent-level corr(P(real) before, mean k): r = {np.corrcoef(x, y)[0,1]:+.2f} (n={len(x)}; agents in a game not independent)")
        hi = [r for r in rows if bel[(r["run_id"], r["agent"])].get("belief_pre", -1) >= 50 and r["lam"] > 0.5]
        if hi:
            s, p, n = slope_test(hi)
            print(f"slope excluding agents with P(real) < 50 before round 1: {s:+.1f}, p = {p:.4f}, {n} games, {len(hi)} decisions")
