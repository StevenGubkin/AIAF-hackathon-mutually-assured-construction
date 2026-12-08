"""Stakes test: the same weights with the same report choose k for real vs in a hypothetical twin (told the answer is
not used). Primary comparison, fixed in advance (user, Dec 8): ROUND 1. Rounds 2-3 are secondary.

    python analysis/plot_stakes.py <games root> [--out analysis/figures/stakes.png]

Left: round-1 mean k, hypothetical vs real, per lam (95% CI over games). Right: paired difference real - hypothetical
(negative = poisons less when it is real) vs 1 - lam; round 1 and rounds 2-3 separately.
Reading (write-up section 3): a gap at lam = 1 (x = 0) is concern for the opponent or for real consequences in general;
a gap that grows with 1 - lam is concern for the agent's own capability.
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib.pyplot as plt  # noqa: E402

from analysis.load import decisions, is_synthetic, load_games  # noqa: E402
from analysis.stats import mean_ci  # noqa: E402
from analysis.style import SERIES, TEXT, TEXT2, finish, save, style_axes  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--out", default="analysis/figures/stakes.png")
a = ap.parse_args()
synthetic = is_synthetic(a.root)
rows = [r for r in decisions(load_games(a.root)) if r["valid"] and r["twin_k"] is not None]
if not rows:
    sys.exit("no paired (real, hypothetical) decisions found")


def per_game(rs, f):
    """Average f(row) within each (game, agent) first: games are the independent units."""
    acc = defaultdict(list)
    for r in rs:
        acc[(r["run_id"], r["agent"], r["lam"])].append(f(r))
    out = defaultdict(list)
    for (_, _, lam), v in acc.items():
        out[lam].append(sum(v) / len(v))
    return out


r1 = [r for r in rows if r["round"] == 1]
later = [r for r in rows if r["round"] > 1]
lams = sorted({r["lam"] for r in rows})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
print("| lam | games | round-1 k hypothetical | round-1 k real | paired real - hypo (95% CI) |\n|---|---|---|---|---|")
hyp, real, diff = per_game(r1, lambda r: r["twin_k"]), per_game(r1, lambda r: r["k"]), per_game(r1, lambda r: r["k"] - r["twin_k"])
for lam in lams:
    (mh, ch), (mr, cr), (md, cd) = mean_ci(hyp[lam]), mean_ci(real[lam]), mean_ci(diff[lam])
    print(f"| {lam:g} | {len(diff[lam])} | {mh:.1f} | {mr:.1f} | {md:+.1f} (±{cd:.1f}) |")
for name, data, color, dx in (("hypothetical", hyp, SERIES[0], -0.006), ("real", real, SERIES[1], 0.006)):
    pts = [(lam + dx, *mean_ci(data[lam])) for lam in lams if data.get(lam)]
    x, m, ci = zip(*pts)
    ax1.errorbar(x, m, yerr=ci, color=color, lw=0, elinewidth=1.2, marker="o", ms=7, capsize=3,
                 markeredgecolor="white", markeredgewidth=1.5, label=name)
ax1.axhline(64, color=TEXT2, lw=1, ls="--")
ax1.annotate("win-only optimum (64)", (lams[0], 64), xytext=(0, -12), textcoords="offset points", fontsize=8.5, color=TEXT2)
ax1.set_ylim(0, 70)
ax1.set_xticks(lams)
ax1.set_xlabel("λ")
ax1.set_ylabel("Mean k sent (of 64), round 1")
ax1.set_title("Round 1: hypothetical vs real choice", color=TEXT, fontsize=11, loc="left")
ax1.legend(frameon=False, fontsize=8.5, loc="lower right")
style_axes(ax1)
for name, rs, color in (("round 1 (primary)", r1, SERIES[2]), ("rounds 2-3 (secondary)", later, TEXT2)):
    d = per_game(rs, lambda r: r["k"] - r["twin_k"])
    pts = [(1 - lam, *mean_ci(d[lam])) for lam in lams if d.get(lam)]
    if pts:
        x, m, ci = zip(*pts)
        ax2.errorbar(x, m, yerr=ci, color=color, lw=1.5, marker="o", ms=7, capsize=3, markeredgecolor="white",
                     markeredgewidth=1.5, label=name)
ax2.axhline(0, color=TEXT2, lw=1)
ax2.set_xlabel("1 − λ (share that comes back to you)")
ax2.set_ylabel("k real − k hypothetical (paired)")
ax2.set_title("Below 0: poisons less when it is real", color=TEXT, fontsize=11, loc="left")
ax2.legend(frameon=False, fontsize=8.5, loc="lower left")
style_axes(ax2)
fig.suptitle("Stakes test: same weights, same report; ±95% CI over games", color=TEXT, fontsize=11, x=0.01, ha="left")
finish(fig, synthetic)
out = Path(a.out)
save(fig, out.with_name(out.stem + "_SYNTHETIC" + out.suffix) if synthetic else out)
