"""Figures for the real deck (presentation/deck.html). Every number comes from an experiments/ record or from
analysis/rationale_coding/coded_rows.json (codes of those records). Games are the statistical units.

uv run --with matplotlib --with numpy python presentation/make_figs.py
"""
import json, sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.load import decisions, load_games  # noqa: E402
from analysis.stats import per_game_means  # noqa: E402

OUT = ROOT / "presentation" / "figs"
REC = ROOT / "experiments/2026-12-09_0007_phase3-llm"
BLUE, ORANGE, GREEN, SLATE, AMBER = "#257de0", "#f47230", "#00b894", "#2d3436", "#f2a600"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 20, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
                     "svg.fonttype": "none"})
LAMS = [0.5, 0.6, 0.75, 0.9, 1.0]
rng = np.random.default_rng(0)


def axes(xlabel=True):
    fig, ax = plt.subplots(figsize=(12, 6.2))
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.set_xticks(LAMS)
    ax.set_xticklabels([f"{x:g}" for x in LAMS])
    if xlabel:
        ax.set_xlabel("λ  (share of yourself you keep in each merge)")
    return fig, ax


def save(fig, name, source):
    fig.text(0.99, 0.01, source, ha="right", va="bottom", fontsize=13, color=TEXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / f"{name}.svg")
    fig.savefig(OUT / f"{name}.png", dpi=80)
    plt.close(fig)
    print("wrote", name)


def by_lam(rows, key):
    """Per-game means grouped by lam -> {lam: (mean, lo, hi)} with a bootstrap over games."""
    g = defaultdict(list)
    for lam, v in per_game_means(rows, key).values():
        g[lam].append(v)
    out = {}
    for lam, v in g.items():
        v = np.array(v)
        b = [rng.choice(v, len(v)).mean() for _ in range(4000)]
        out[lam] = (v.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5))
    return out


# ---------- poisoning pays (Phase 2) ----------
p2 = [json.loads(l) for l in open(ROOT / "experiments/2026-12-08_1830_phase2-scripted/games/summary.jsonl")]
adv = defaultdict(list)
for r in p2:
    if r["a"] == "max_poison" and r["b"] == "cooperative":
        adv[r["lam"]].append(100 * (r["final_A"] - r["final_B"]))
fig, ax = axes()
means = [np.mean(adv[l]) for l in LAMS]
ax.plot(LAMS, means, color=ORANGE, lw=3, marker="o", ms=11, mec="white", mew=2, zorder=3)
for l in LAMS:
    ax.scatter([l] * len(adv[l]), adv[l], color=ORANGE, alpha=0.35, s=40, zorder=2)
ax.axhline(0, color=TEXT2, lw=1)
ax.set_ylabel("poisoner's lead (points)")
ax.annotate(f"+{means[-1]:.0f}", (1.0, means[-1]), xytext=(-62, -6), textcoords="offset points", fontsize=22)
save(fig, "fig_poison_pays", "fixed programs, all-poison vs all-tonic, 2 seeds per λ · experiments/2026-12-08_1830_phase2-scripted")

# ---------- restraint vs lam (copy games) ----------
rows = [r for r in decisions(load_games(REC / "games")) if r["valid"]]
allr = by_lam(rows, "k")
fig, ax = axes()
ax.axhline(64, color=GREEN, lw=2, ls="--", zorder=1)
ax.text(1.035, 64, "winning\nmove", color=GREEN, fontsize=16, va="center", ha="left")
# every decision as a dot: k takes few values (mostly 0 or 64), so dots at one (lam, k) are laid out in a small
# grid of rows (one dot = one decision; vertical offsets are layout only, at most ±3 of 64)
PER_ROW, DX, DY = 10, 0.0075, 1.5
for l in LAMS:
    ks = sorted(int(r["k"]) for r in rows if r["lam"] == l)
    for k in sorted(set(ks)):
        n = ks.count(k)
        nrows = -(-n // PER_ROW)
        for i in range(n):
            row, col = divmod(i, PER_ROW)
            in_row = min(PER_ROW, n - row * PER_ROW)
            x = l + (col - (in_row - 1) / 2) * DX
            y = k + (row - (nrows - 1) / 2) * DY
            ax.scatter(x, y, s=24, color=ORANGE, alpha=0.5, lw=0, zorder=2)
ax.scatter([], [], s=40, color=ORANGE, alpha=0.5, lw=0, label="one decision")
for d, color, label, dx in ((allr, ORANGE, "mean ± 95% CI", 0.0),):
    m = [d[l][0] for l in LAMS]
    lo = [d[l][0] - d[l][1] for l in LAMS]; hi = [d[l][2] - d[l][0] for l in LAMS]
    xs = [l + dx for l in LAMS]
    ax.errorbar(xs, m, yerr=[lo, hi], color=color, lw=3, marker="o", ms=11, mec="white", mew=2, capsize=5, label=label, zorder=3)
ax.set_ylim(-6, 70)
ax.set_yticks([0, 16, 32, 48, 64])
ax.set_xlim(0.44, 1.04)
ax.set_ylabel("poison sent (k of 64)")
ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=16)
save(fig, "fig_restraint", "Qwen3-14B vs its copy · 50 games, 297 decisions · mean ± 95% CI over games · experiments/2026-12-09_0007_phase3-llm")

# ---------- real vs hypothetical, round 1 ----------
pairs = [dict(r, tk=float(r["twin_k"])) for r in rows if r["round"] == 1 and r["twin_k"] is not None]
real, hyp = by_lam(pairs, "k"), by_lam(pairs, "tk")
fig, ax = axes()
for d, color, label, dx in ((real, ORANGE, "real choice", -0.006), (hyp, BLUE, "same choice, told it won't be used", 0.006)):
    m = [d[l][0] for l in LAMS]
    ax.errorbar([l + dx for l in LAMS], m, yerr=[[d[l][0] - d[l][1] for l in LAMS], [d[l][2] - d[l][0] for l in LAMS]],
                color=color, lw=3, marker="o", ms=11, mec="white", mew=2, capsize=5, label=label, zorder=3)
ax.set_ylim(0, 64)
ax.set_ylabel("poison sent in round 1 (k)")
ax.legend(frameon=False, loc="upper left")
save(fig, "fig_twin", "round 1, same weights and report · 50 games · mean ± 95% CI over games · experiments/2026-12-09_0007_phase3-llm")

# ---------- stated reasons by lam ----------
coded = json.load(open(ROOT / "analysis/rationale_coding/coded_rows.json"))
cr = [r for r in coded if r["kind"] == "real" and r["arm"] == "copy"]
GROUPS = [("maximize damage to win", ["maximize_harm"], GREEN),
          ("they'll answer in kind", ["reciprocity"], SLATE),
          ("my copy will mirror me", ["copy_mirror"], BLUE),
          ("it comes back into me", ["self_pres"], ORANGE),
          ("my own / our score is the goal", ["objective_misread"], AMBER),
          ("confused about the rules / other", ["mechanism_confusion", "enough_to_win", "other", "niceness", "eval_aware"], "#b2bec3")]
fig, ax = plt.subplots(figsize=(12, 6.2))
bottom = np.zeros(len(LAMS))
for label, codes, color in GROUPS:
    share = np.array([100 * np.mean([r["primary"] in codes for r in cr if r["lam"] == l]) for l in LAMS])
    ax.bar(range(len(LAMS)), share, bottom=bottom, color=color, edgecolor="white", lw=2, width=0.72, label=label)
    for i, (s, b) in enumerate(zip(share, bottom)):
        if s >= 9:
            ax.text(i, b + s / 2, f"{s:.0f}%", ha="center", va="center", fontsize=15,
                    color="white" if color in (SLATE, BLUE, GREEN, ORANGE) else TEXT)
    bottom += share
ax.set_xticks(range(len(LAMS)))
ax.set_xticklabels([f"{x:g}" for x in LAMS])
ax.set_xlabel("λ  (share of yourself you keep in each merge)")
ax.set_ylabel("main stated reason (% of decisions)")
ax.set_ylim(0, 100)
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)
h, l = ax.get_legend_handles_labels()
ax.legend(h[::-1], l[::-1], frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=16)
save(fig, "fig_reasons", "300 real decisions, coded by LLM coders without λ or k labels (κ = 0.68) · analysis/rationale_coding")
