"""Revealed retaliation from the chosen k values alone.

For each agent and transition (round 1->2, 2->3), regress its next k on its own current k and the opponent's current k;
beta = the coefficient on the opponent's k. Null: within each lam, re-pair agent A's sequence with agent B's sequence
from a different game (keeps every agent's own sequence and the lam effect, breaks the link to the opponent it actually
played). One-sided p = share of re-pairings with beta >= observed. Caveat: both agents in a game see the same practice
round, a shared cause that conditioning on own previous k reduces but does not remove. In the program arm only 4
distinct program sequences exist (the program's seed is the game seed), so that arm has little power.

    python analysis/retaliation.py experiments/2026-12-09_0007_phase3-llm   (needs numpy)
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ARMS = [("copy", "games", "both"), ("no_report", "games_phase4_desc", "both"), ("program", "games_phase4_scripted", "A")]


def beta(pairs, who):
    X, y = [], []
    for ka, kb in pairs:
        for own, opp in ([(ka, kb), (kb, ka)] if who == "both" else [(ka, kb)]):
            for t in (0, 1):
                if None in (own[t], own[t + 1], opp[t]):
                    continue
                X.append([1, own[t], opp[t]])
                y.append(own[t + 1])
    return np.linalg.lstsq(np.array(X, float), np.array(y, float), rcond=None)[0][2], len(y)


def main(rec, n=10000):
    rng = np.random.default_rng(0)
    for arm, folder, who in ARMS:
        games = [json.load(open(p)) for p in sorted(Path(rec, folder).glob("*/done.json"))]
        # invalid decisions use the fallback k = 0 in the game; drop them here
        for g in games:
            for X in "AB":
                if g.get("invalid_decisions", {}).get(X):
                    rounds = [json.loads(l) for l in open(Path(rec, folder, g["run_id"], "rounds.jsonl"))]
                    for r in rounds:
                        if not r["practice"] and r["decision"].get(X, {}).get("valid") is False:
                            g["ks"][X][r["round"] - 1] = None
        obs, m = beta([(g["ks"]["A"], g["ks"]["B"]) for g in games], who)
        by = defaultdict(list)
        for g in games:
            by[g["lam"]].append(g)
        null = []
        for _ in range(n):
            pairs = []
            for gs in by.values():
                perm = rng.permutation(len(gs))
                pairs += [(gs[i]["ks"]["A"], gs[j]["ks"]["B"]) for i, j in enumerate(perm)]
            null.append(beta(pairs, who)[0])
        null = np.array(null)
        # tolerance: re-pairings that reproduce the observed pairing (or swap identical sequences) give the same beta
        # up to float rounding, which otherwise depends on the numpy/LAPACK build
        p = (np.sum(null >= obs - 1e-9) + 1) / (n + 1)
        print(f"{arm:9s} beta = {obs:+.3f} per example (null mean {null.mean():+.3f}), {m} transitions, one-sided p = {p:.3f}")


if __name__ == "__main__":
    main(sys.argv[1])
