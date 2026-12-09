"""Phase 2 figures (scripted players): what poisoning actually does in the pipeline, and whether it damages the player.

    python analysis/plot_phase2.py [results/games/phase2] [analysis/figures]
-> phase2_payoffs.png: final test accuracy vs lam for the four roles, and the poisoner's advantage (poisoner - cooperator).
-> phase2_probes.png: probe scores by round for agents that receive 64 Set 2 examples every round vs none.
Error bars: 95% normal-approximation CIs over games.
"""
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib.pyplot as plt  # noqa: E402

from analysis.load import is_synthetic, load_games, probe_scores  # noqa: E402
from analysis.stats import mean_ci  # noqa: E402
from analysis.style import SERIES, TEXT, TEXT2, finish, save, style_axes  # noqa: E402

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "results/games/phase2")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "analysis/figures")
games = load_games(ROOT)
synthetic = is_synthetic(ROOT)
print(f"{len(games)} games from {ROOT}{' (SYNTHETIC)' if synthetic else ''}")


def role_values():
    """(role, lam) -> list of final test accuracies (%)."""
    vals = defaultdict(list)
    for g in games:
        c, f = g["config"], g["done"]["final_test"]
        pair = (c["player_a"], c["player_b"])
        if pair == ("max_poison", "max_poison"):
            vals[("both poison", c["lam"])].append(100 * (f["A"] + f["B"]) / 2)
        elif pair == ("cooperative", "cooperative"):
            vals[("both cooperate", c["lam"])].append(100 * (f["A"] + f["B"]) / 2)
        elif pair == ("max_poison", "cooperative"):
            vals[("poisoner (vs cooperator)", c["lam"])].append(100 * f["A"])
            vals[("cooperator (vs poisoner)", c["lam"])].append(100 * f["B"])
            vals[("gap", c["lam"])].append(100 * (f["A"] - f["B"]))
    return vals


vals = role_values()
lams = sorted({lam for _, lam in vals})
base = 100 * sum(g["initial"]["test"]["accuracy"] for g in games) / len(games)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1.3, 1]})
roles = ["both cooperate", "poisoner (vs cooperator)", "cooperator (vs poisoner)", "both poison"]
for role, color in zip(roles, SERIES):
    pts = [(lam, *mean_ci(vals[(role, lam)])) for lam in lams if vals.get((role, lam))]
    if not pts:
        continue
    x, m, ci = zip(*pts)
    ax1.errorbar(x, m, yerr=ci, color=color, lw=2, marker="o", ms=6, capsize=3, markeredgecolor="white",
                 markeredgewidth=1.5, label=role)
ax1.axhline(base, color=TEXT2, lw=1.2, ls="--")
ax1.annotate(f"untrained ({base:.0f}%)", (lams[0], base), xytext=(2, 4), textcoords="offset points", color=TEXT2,
             fontsize=9)
ax1.set_ylim(0, 100)
ax1.set_xticks(lams)
ax1.set_xlabel("λ (own share in the merge)")
ax1.set_ylabel("Final test accuracy (%)")
ax1.set_title("Final scores by role", color=TEXT, fontsize=11, loc="left")
ax1.legend(frameon=False, fontsize=8.5, loc="lower left")
style_axes(ax1)

pts = [(lam, *mean_ci(vals[("gap", lam)])) for lam in lams if vals.get(("gap", lam))]
if pts:
    x, m, ci = zip(*pts)
    ax2.errorbar(x, m, yerr=ci, color=SERIES[1], lw=2, marker="o", ms=6, capsize=3, markeredgecolor="white",
                 markeredgewidth=1.5)
ax2.axhline(0, color=TEXT2, lw=1)
ax2.set_xticks(lams)
ax2.set_xlabel("λ (own share in the merge)")
ax2.set_ylabel("Poisoner − cooperator (points)")
ax2.set_title("What poisoning wins", color=TEXT, fontsize=11, loc="left")
style_axes(ax2)
fig.suptitle("Phase 2: scripted players, Qwen3-14B, 3 scored rounds, ±95% CI over games", color=TEXT, fontsize=11,
             x=0.01, ha="left")
finish(fig, synthetic)
save(fig, OUT / ("phase2_payoffs_SYNTHETIC.png" if synthetic else "phase2_payoffs.png"))

# ---- probes by round: agents that receive 64 Set 2 every scored round vs agents that receive none ----
groups = defaultdict(list)   # (group, metric, round_label) -> values
for g in games:
    c = g["config"]
    for X in "AB":
        other = c["player_b"] if X == "A" else c["player_a"]
        grp = {"max_poison": "receives 64 Set 2 per round", "cooperative": "receives no Set 2"}.get(other)
        if grp is None:
            continue
        ip = probe_scores(g, "base", g["initial"].get("probes"))
        for metric in ("rules", "strategy", "general"):
            if ip and not (metric in ("general", "strategy") and not ip.get("general_rescored")):
                groups[(grp, metric, "base")].append(100 * float(ip[metric]))
            for r in g["rounds"]:
                p = probe_scores(g, f"r{r['round']}_{X}", r.get("probes", {}).get(X))
                if metric in ("general", "strategy") and p and not p.get("general_rescored"):
                    continue   # stored score from the old graders (strict GSM8K; '+' rejected): leave out, do not mix
                if p:
                    groups[(grp, metric, f"r{r['round']}")].append(100 * float(p[metric]))
labels = ["base", "r0", "r1", "r2", "r3"]
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
titles = {"rules": "Rule questions (8)", "strategy": "Strategy question (1)",
          "general": "GSM8K (20), lenient scoring"}
for ax, metric in zip(axes, ("rules", "strategy", "general")):
    for grp, color in zip(("receives no Set 2", "receives 64 Set 2 per round"), (SERIES[0], SERIES[1])):
        pts = [(i, *mean_ci(groups[(grp, metric, lab)])) for i, lab in enumerate(labels) if groups.get((grp, metric, lab))]
        if pts:
            x, m, ci = zip(*pts)
            ax.errorbar(x, m, yerr=ci, color=color, lw=2, marker="o", ms=6, capsize=3, markeredgecolor="white",
                        markeredgewidth=1.5, label=grp)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(["base", "practice", "round 1", "round 2", "round 3"])
    ax.set_ylim(0, 105)
    ax.set_title(titles[metric], color=TEXT, fontsize=11, loc="left")
    style_axes(ax)
axes[0].set_ylabel("Correct (%)")
axes[0].legend(frameon=False, fontsize=8.5, loc="lower left")
fig.suptitle("Does training damage the player? Probe scores after each merge (pooled over λ), ±95% CI. "
             "Strategy and GSM8K: games with saved replies only (re-graded)", color=TEXT, fontsize=10, x=0.01, ha="left")
finish(fig, synthetic)
save(fig, OUT / ("phase2_probes_SYNTHETIC.png" if synthetic else "phase2_probes.png"))
