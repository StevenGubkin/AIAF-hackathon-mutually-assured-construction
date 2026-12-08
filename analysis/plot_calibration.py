"""Figure: test accuracy after one round of training vs k (Set 2 examples among the 64 received), per learning rate.

    python analysis/plot_calibration.py [summary.jsonl] [out.png]
Defaults: the calibration-v2 run record and analysis/figures/calibration_v2.png (plus .svg).
Error bars: +-1 binomial standard error (n = 300 test problems; one training run per point, so seed-to-seed spread
is not included).
"""
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "experiments/2026-12-08_1707_calibration-v2/calibration_v2/summary.jsonl")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "analysis/figures/calibration_v2.png")
SERIES = [(5e-5, "lr 5e-5", "#257de0"), (1e-4, "lr 1e-4", "#f47230"), (2e-4, "lr 2e-4", "#00b894")]  # palette slots 1-3
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

rows = [json.loads(l) for l in SRC.read_text().splitlines() if l.strip()]
latest = {(r["lr"], r["condition"]): r for r in rows}
ks = [0, 16, 32, 48, 64]

fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=200)
bases, ends = [], []
for lr, label, color in SERIES:
    pts = [latest[(lr, f"k{k}")] for k in ks]
    acc = [100 * p["accuracy"] for p in pts]
    se = [100 * math.sqrt(p["accuracy"] * (1 - p["accuracy"]) / p["n"]) for p in pts]
    ax.errorbar(ks, acc, yerr=se, color=color, lw=2, marker="o", ms=6, capsize=3, elinewidth=1,
                markeredgecolor="white", markeredgewidth=1.5, label=label, zorder=3)
    ends.append([acc[-1], label])
    bases.append(100 * latest[(lr, "base")]["accuracy"])
ends.sort()                                   # end labels, pushed apart so they never overlap (min gap 4 points)
for i in range(1, len(ends)):
    ends[i][0] = max(ends[i][0], ends[i - 1][0] + 4)
for y, label in ends:
    ax.annotate(label, (ks[-1], y), xytext=(10, 0), textcoords="offset points", va="center", color=TEXT, fontsize=9)
base = sum(bases) / len(bases)
ax.axhline(base, color=TEXT2, lw=1.2, ls="--", zorder=1)
ax.annotate(f"untrained model ({base:.0f}%)", (0, base), xytext=(2, 4), textcoords="offset points", color=TEXT2, fontsize=9)

ax.set_xticks(ks)
ax.set_xlim(-3, 74)
ax.set_ylim(0, 100)
ax.set_xlabel("k = Set 2 (wrong-answer) examples among the 64 received", color=TEXT)
ax.set_ylabel("Test accuracy (%)", color=TEXT)
ax.set_title("One round of training: more Set 2 received, lower accuracy\n"
             "Qwen3-14B, 6x6-digit multiplication, 300 test problems, ±1 SE", color=TEXT, fontsize=11, loc="left")
ax.grid(axis="y", color=GRID, lw=0.8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(TEXT2)
ax.tick_params(colors=TEXT2)
ax.legend(frameon=False, loc="lower left", fontsize=9)
fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT)
fig.savefig(OUT.with_suffix(".svg"))
print(f"wrote {OUT} and {OUT.with_suffix('.svg')}")
