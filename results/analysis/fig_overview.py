"""Paper Fig. 2: one decision step of the method (diagram, no data).

Run from anywhere:

    python results/analysis/fig_overview.py

Writes latex/figures/overview.pdf (+ .png preview, + .svg with editable text),
single-column width. The
probe's arrow ends at the observation and nothing reaches the command except
the policy and the route: the probe informs, it does not override.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "latex", "figures")

ROUTE = ("#e3edf7", "#1f5fa8")     # fill, edge: route planner (blue, as in Fig. 1)
PROBE = ("#fdebd3", "#d9822b")     # maneuver probe (orange)
NEUTRAL = ("#f2f2f2", "0.3")
POLICY = ("#e4f1e6", "#2e8b57")


def box(ax, x, y, w, h, colors, title, sub=None):
    fc, ec = colors
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc=fc, ec=ec, lw=0.9))
    if sub is None:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=7.5,
                fontweight="bold")
    else:
        ax.text(x + w / 2, y + h - 0.35, title, ha="center", va="center", fontsize=7.5,
                fontweight="bold")
        ax.text(x + w / 2, y + (h - 0.6) / 2, sub, ha="center", va="center", fontsize=6.5)


def arrow(ax, xy_from, xy_to, color="0.25", label=None, label_xy=None, ha="left"):
    ax.annotate("", xy=xy_to, xytext=xy_from,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=0.9, mutation_scale=7,
                                shrinkA=0, shrinkB=0))
    if label:
        ax.text(*label_xy, label, fontsize=6, ha=ha, va="center", color=color, style="italic")


def path_arrow(ax, pts, color="0.25"):
    """Polyline with an arrowhead on the last segment."""
    xs, ys = zip(*pts)
    ax.plot(xs[:-1], ys[:-1], color=color, lw=0.9, solid_capstyle="butt")
    ax.plot(xs[-3:-1], ys[-3:-1], color=color, lw=0.9)
    arrow(ax, pts[-2], pts[-1], color)


def main():
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"],
                         "mathtext.fontset": "stix", "pdf.fonttype": 42,
                         "svg.fonttype": "none"})   # SVG keeps text editable
    fig, ax = plt.subplots(figsize=(3.5, 3.05))
    ax.set_xlim(-0.9, 10.9); ax.set_ylim(0.0, 10.0)
    ax.axis("off")

    box(ax, 0.5, 8.7, 9.0, 1.0, NEUTRAL, "BlueSky simulation")
    box(ax, 0.5, 6.4, 3.7, 1.3, ROUTE, "Route planner", "once per episode")
    box(ax, 5.8, 6.4, 3.7, 1.3, PROBE, "Maneuver probe", "every step")
    box(ax, 0.5, 3.95, 9.0, 1.55, NEUTRAL, "Observation",
        "own aircraft and route, traffic, restricted areas,\npredicted outcomes of the candidates")
    box(ax, 0.5, 2.25, 9.0, 1.0, POLICY, "Policy")
    box(ax, 0.5, 0.3, 9.0, 1.15, NEUTRAL, "Command",
        "heading = route bearing + offset, speed")

    # simulation -> planner, probe, observation
    arrow(ax, (2.35, 8.7), (2.35, 7.7), label="areas, goal", label_xy=(2.5, 8.2))
    arrow(ax, (7.65, 8.7), (7.65, 7.7), label="traffic", label_xy=(7.8, 8.2))
    arrow(ax, (5.0, 8.7), (5.0, 5.5), label="state", label_xy=(5.15, 8.2))
    # planner and probe -> observation (the probe stops here)
    arrow(ax, (2.35, 6.4), (2.35, 5.5), ROUTE[1], label="route", label_xy=(2.5, 5.95))
    arrow(ax, (7.65, 6.4), (7.65, 5.5), PROBE[1], label="predictions", label_xy=(7.8, 5.95))
    # observation -> policy -> command
    arrow(ax, (5.0, 3.95), (5.0, 3.25))
    arrow(ax, (5.0, 2.25), (5.0, 1.45))
    # planner -> command: the route is the heading reference
    path_arrow(ax, [(0.5, 7.05), (-0.45, 7.05), (-0.45, 0.875), (0.5, 0.875)], ROUTE[1])
    ax.text(-0.62, 4.0, "route bearing", rotation=90, fontsize=6, ha="center", va="center",
            color=ROUTE[1], style="italic")
    # command -> simulation: the next 10 s
    path_arrow(ax, [(9.5, 0.875), (10.45, 0.875), (10.45, 9.2), (9.5, 9.2)])
    ax.text(10.62, 4.9, "next 10 s", rotation=270, fontsize=6, ha="center", va="center",
            color="0.25", style="italic")

    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "overview.pdf")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(path.replace(".pdf", ".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(path.replace(".pdf", ".svg"), bbox_inches="tight", pad_inches=0.02)
    print("wrote", os.path.normpath(path))


if __name__ == "__main__":
    main()
