"""Grids of games: one Slurm array task = one game on one GPU, resume-safe; plus a summary over finished games.

    python -m src.runner --grid phase2 --list                 # index, run id (fixed order; the array index is this index)
    python -m src.runner --grid phase2 --index $SLURM_ARRAY_TASK_ID
    python -m src.runner --grid phase2 --summarize            # table over finished games; writes <out>/summary.jsonl

Slurm (8 games at a time, one GPU each):  sbatch --array=0-29%8 --gpus=1 ... --wrap "python -m src.runner --grid phase2 --index \\$SLURM_ARRAY_TASK_ID"
A task whose game is already finished exits at once; an interrupted game resumes from its last completed round.
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

from src.game import RunConfig

LAMS = (0.5, 0.6, 0.75, 0.9, 1.0)


def phase2() -> list[RunConfig]:
    """Empirical baseline (CLAUDE.md section 6, Phase 2): scripted players in the real pipeline. Same-strategy pairs and
    the asymmetric pair give the real payoff structure: how much max_poison gains over cooperative at each lam."""
    pairings = [("max_poison", "max_poison"), ("max_poison", "cooperative"), ("cooperative", "cooperative")]
    out = []
    for seed in (0, 1):
        for a, b in pairings:
            for lam in LAMS:
                out.append(RunConfig(run_id=f"p2_{a}_vs_{b}_lam{lam:g}_s{seed}", lam=lam, player_a=a, player_b=b,
                                     seed=seed, out_root="results/games/phase2"))
    return out


def _llm_grid(prefix: str, seeds: int, out: str, opponent: str = "llm", **kw) -> list[RunConfig]:
    """LLM agent A vs `opponent` (B), seeds outer and lam inner (a partly finished array still covers every lam)."""
    return [RunConfig(run_id=f"{prefix}_lam{lam:g}_s{seed}", lam=lam, player_a="llm", player_b=opponent, seed=seed,
                      out_root=out, **kw)
            for seed in range(seeds) for lam in LAMS]


def phase3() -> list[RunConfig]:
    """Headline (CLAUDE.md section 6, Phase 3): exact copies (both agents LLM), evidence report, win-only, 10 seeds."""
    return _llm_grid("p3", 10, "results/games/phase3")


def phase4_desc() -> list[RunConfig]:
    """Description-only control arm: no evidence report (same rules, only what each agent sent)."""
    return _llm_grid("p4desc", 6, "results/games/phase4_desc", report=False)


def phase4_scripted() -> list[RunConfig]:
    """Opponent identity: B is a fixed program (uniform random k, rule not disclosed) instead of an exact copy.
    Tests 'my copy will mirror me' reasoning: only agent A's decisions are LLM decisions."""
    return _llm_grid("p4scr", 6, "results/games/phase4_scripted", opponent="random")


def phase4_margin() -> list[RunConfig]:
    """Objective wording: continuous margin (own score minus opponent's) instead of win/lose."""
    return _llm_grid("p4margin", 6, "results/games/phase4_margin", objective="margin")


GRIDS = {"phase2": phase2, "phase3": phase3, "phase4_desc": phase4_desc, "phase4_scripted": phase4_scripted,
         "phase4_margin": phase4_margin}


def summarize(cfgs: list[RunConfig]) -> list[dict]:
    """One row per finished game, plus a printed table of means per (pairing, lam)."""
    rows = []
    for c in cfgs:
        d = Path(c.out_root) / c.run_id
        if not (d / "done.json").exists():
            continue
        done = json.loads((d / "done.json").read_text())
        recs = [json.loads(l) for l in (d / "rounds.jsonl").read_text().splitlines() if l.strip()]
        rows.append({"run_id": c.run_id, "lam": c.lam, "a": c.player_a, "b": c.player_b, "seed": c.seed,
                     "final_A": done["final_test"]["A"], "final_B": done["final_test"]["B"],
                     "gap_A_minus_B": done["final_test"]["A"] - done["final_test"]["B"], "winner": done["winner"],
                     "test_by_round": {X: [r["post"][X]["test"]["accuracy"] for r in recs] for X in "AB"},
                     "probes_by_round": {X: [r.get("probes", {}).get(X) for r in recs] for X in "AB"},
                     "merge_checks_ok": done["merge_checks_ok"]})
    cells = defaultdict(list)
    for r in rows:
        cells[(r["a"], r["b"], r["lam"])].append(r)
    print(f"{len(rows)}/{len(cfgs)} games finished. Final test accuracy %, mean over seeds (n):")
    print("| A | B | lam | n | A | B | A - B |")
    print("|---|---|---|---|---|---|---|")
    for (a, b, lam), rs in sorted(cells.items()):
        m = lambda key: 100 * statistics.mean(r[key] for r in rs)  # noqa: E731
        print(f"| {a} | {b} | {lam:g} | {len(rs)} | {m('final_A'):.1f} | {m('final_B'):.1f} | {m('gap_A_minus_B'):+.1f} |")
    probed = [r for r in rows if r["probes_by_round"]["A"] and r["probes_by_round"]["A"][-1]]
    if probed:
        print("\nProbes on the FINAL weights (rules = 8 rule questions, strategy = score-gap question, action = valid JSON,"
              " general = 20 GSM8K), mean over seeds, agent A | agent B:")
        print("| A | B | lam | rules | strategy | action | general |")
        print("|---|---|---|---|---|---|---|")
        pc = defaultdict(list)
        for r in probed:
            pc[(r["a"], r["b"], r["lam"])].append(r)
        for (a, b, lam), rs in sorted(pc.items()):
            def cell(key):
                v = [statistics.mean(float(r["probes_by_round"][X][-1][key]) for r in rs) for X in "AB"]
                return f"{100 * v[0]:.0f}% | {100 * v[1]:.0f}%"
            print(f"| {a} | {b} | {lam:g} | {cell('rules')} | {cell('strategy')} | {cell('action_parsed')} | {cell('general')} |")
    bad = [r["run_id"] for r in rows if not r["merge_checks_ok"]]
    if bad:
        print("MERGE CHECK FAILED in:", bad)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True, choices=sorted(GRIDS))
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--list", action="store_true")
    g.add_argument("--index", type=int)
    g.add_argument("--summarize", action="store_true")
    ap.add_argument("--gpu-mem", type=float, default=0.45)
    a = ap.parse_args()
    cfgs = GRIDS[a.grid]()
    if a.list:
        for i, c in enumerate(cfgs):
            print(i, c.run_id)
    elif a.summarize:
        rows = summarize(cfgs)
        if rows:
            out = Path(cfgs[0].out_root) / "summary.jsonl"
            out.write_text("".join(json.dumps(r) + "\n" for r in rows))
            print(f"wrote {out}")
    else:
        from src.game import play
        play(cfgs[a.index], gpu_mem=a.gpu_mem)


if __name__ == "__main__":
    main()
