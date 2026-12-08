"""Shared figure style: palette slots in fixed order (dataviz reference palette), recessive axes, SYNTHETIC stamp."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]   # slots 1-4: blue, orange, aqua, yellow
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def style_axes(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)


def stamp_synthetic(fig):
    fig.text(0.5, 0.5, "SYNTHETIC", fontsize=70, color="#000000", alpha=0.07, ha="center", va="center", rotation=25,
             weight="bold")
    fig.text(0.99, 0.01, "SYNTHETIC DATA: invented numbers, not results", fontsize=9, color=TEXT, ha="right",
             va="bottom", weight="bold")


def finish(fig, synthetic: bool):
    """tight_layout, leaving room at the bottom for the SYNTHETIC footer when needed."""
    fig.tight_layout(rect=(0, 0.05, 1, 1) if synthetic else (0, 0, 1, 1))
    if synthetic:
        stamp_synthetic(fig)


def save(fig, out):
    from pathlib import Path

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    fig.savefig(out.with_suffix(".svg"))
    print(f"wrote {out} (+ .svg)")
