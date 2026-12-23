"""Draw the figures of the documentation.

Run from the repository root: ``uv run python docs/scripts/make_figures.py``.
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch

# SDSC chart palette: categorical colours for the chains, grey for the observations.
CHAIN_COLORS = ["#26235c", "#b34a00"]
GREY = "#848484"
OUT = Path(__file__).resolve().parents[1] / "assets"


def arrow(ax, start, end, color, *, rad=0.0, style="-|>", ls="-", lw=1.6):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle=style,
            mutation_scale=13,
            color=color,
            lw=lw,
            ls=ls,
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=0,
            shrinkB=0,
        )
    )


def node(ax, xy, label, color, *, filled=False, r=0.36):
    ax.add_patch(
        Circle(xy, r, facecolor=color if filled else "white", edgecolor=color, lw=2)
    )
    ax.text(
        *xy,
        label,
        ha="center",
        va="center",
        fontsize=12,
        color="white" if filled else color,
    )


def model_figure() -> plt.Figure:
    mpl.rcParams.update({"font.size": 12, "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.set_xlim(-1.6, 7.3)
    ax.set_ylim(-0.9, 5.0)
    ax.set_aspect("equal")
    ax.axis("off")
    xs = [0.8, 2.6, 4.4, 6.2]
    chain_y = [4.2, 2.6]
    obs_y = 0.4
    for c, (y, color) in enumerate(zip(chain_y, CHAIN_COLORS, strict=True)):
        ax.text(
            -1.5, y, f"chain {c + 1}", ha="left", va="center", color=color, fontsize=12
        )
        for t, x in enumerate(xs):
            node(ax, (x, y), f"$S^{c + 1}_{t + 1}$", color)
            if t:
                arrow(ax, (xs[t - 1] + 0.4, y), (x - 0.4, y), color)
    ax.text(
        -1.5, obs_y, "observations", ha="left", va="center", color="black", fontsize=12
    )
    for t, x in enumerate(xs):
        node(ax, (x, obs_y), f"$X_{t + 1}$", GREY, filled=True)
        # chain 1 reaches the observation around chain 2, so no arrow crosses a node
        arrow(
            ax,
            (x + 0.27, chain_y[0] - 0.24),
            (x + 0.2, obs_y + 0.37),
            CHAIN_COLORS[0],
            lw=1.2,
            rad=-0.42,
        )
        arrow(
            ax,
            (x - 0.05, chain_y[1] - 0.38),
            (x - 0.05, obs_y + 0.4),
            CHAIN_COLORS[1],
            lw=1.2,
        )
    ax.text(
        3.5,
        -0.75,
        "each chain has its own Markov dynamics; the observation depends on all the "
        "current states",
        ha="center",
        va="center",
        fontsize=10.5,
        color=GREY,
    )
    return fig


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    model_figure().savefig(OUT / "model.svg", bbox_inches="tight")
    model_figure().savefig(OUT / "model.png", dpi=170, bbox_inches="tight")
