"""Paper Fig. 2: one decision step, drawn as the agent-environment loop.

Run from anywhere:

    python results/analysis/fig_overview.py

Writes latex/figures/overview.pdf (+ .png preview, + .svg with editable text),
single-column width. The probe's arrow ends at the observation and nothing
reaches the command except the action and the route bearing: the probe
informs, it does not override.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "latex", "figures")

ROUTE = ("#e3edf7", "#1f5fa8")     # fill, edge: route planner (blue, as in Fig. 1)
PROBE = ("#fdebd3", "#b5651d")     # maneuver probe (orange)
NEUTRAL = ("#f2f2f2", "0.3")
POLICY = ("#e4f1e6", "#2e8b57")
LINE = "0.25"


def box(ax, x, y, w, h, colors, title, sub=None):
    fc, ec = colors
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.15",
                                fc=fc, ec=ec, lw=0.9, zorder=2))
    if sub is None:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=8,
                fontweight="bold", zorder=3)
    else:
        ax.text(x + w / 2, y + 0.68 * h, title, ha="center", va="center", fontsize=8,
                fontweight="bold", zorder=3)
        ax.text(x + w / 2, y + 0.29 * h, sub, ha="center", va="center", fontsize=7, zorder=3)


def path(ax, pts, color=LINE, ls="-"):
    """Polyline with an arrowhead at its end."""
    if len(pts) > 2:
        xs, ys = zip(*pts[:-1])
        ax.plot(xs, ys, color=color, lw=0.9, ls=ls, zorder=1, solid_joinstyle="miter")
    ax.annotate("", xy=pts[-1], xytext=pts[-2], zorder=1,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=0.9, ls=ls,
                                mutation_scale=7, shrinkA=0, shrinkB=0))


def label(ax, x, y, text, color=LINE, ha="left", **kw):
    ax.text(x, y, text, fontsize=7, ha=ha, va="center", color=color, **kw)


def main():
    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Times New Roman", "Liberation Serif", "STIXGeneral"],
                         "mathtext.fontset": "stix", "pdf.fonttype": 42,
                         "svg.fonttype": "none"})   # SVG keeps text editable
    fig, ax = plt.subplots(figsize=(3.5, 2.95))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(-0.75, 11.05); ax.set_ylim(-0.1, 9.85)
    ax.axis("off")

    box(ax, 0.0, 0.0, 10.0, 1.2, NEUTRAL, "BlueSky simulation", "advances 10 s")
    box(ax, 1.1, 2.4, 3.3, 1.3, ROUTE, "Route planner", "once per episode")
    box(ax, 1.1, 5.0, 3.3, 1.3, PROBE, "Maneuver probe", "27 candidates")
    box(ax, 0.0, 7.9, 4.4, 1.7, NEUTRAL, "Observation")
    box(ax, 6.6, 7.9, 3.4, 1.7, POLICY, "Policy", "actor network")
    box(ax, 6.0, 4.6, 4.0, 1.7, NEUTRAL, "Command",
        r"$\psi_{\mathrm{cmd}} = \beta + 45^\circ a_\psi$, $v_{\mathrm{cmd}}$")

    # simulation -> observation, with a branch to the probe
    path(ax, [(0.45, 1.2), (0.45, 7.9)])
    path(ax, [(0.45, 5.65), (1.1, 5.65)])
    ax.plot(0.45, 5.65, "o", ms=2.5, color=LINE, zorder=3)
    label(ax, 0.1, 4.0, "state, traffic, areas", rotation=90, ha="center")
    # simulation -> planner -> probe -> observation
    path(ax, [(2.75, 1.2), (2.75, 2.4)]); label(ax, 2.92, 1.8, "areas, goal")
    path(ax, [(2.75, 3.7), (2.75, 5.0)], ROUTE[1])
    label(ax, 2.92, 4.35, r"route, $\beta$", ROUTE[1])
    path(ax, [(2.75, 6.3), (2.75, 7.9)], PROBE[1])
    label(ax, 2.58, 7.1, "predictions", PROBE[1], ha="right")
    # planner -> command (bearing) and observation (route)
    path(ax, [(4.4, 3.05), (5.2, 3.05), (5.2, 5.45), (6.0, 5.45)], ROUTE[1])
    path(ax, [(5.2, 5.45), (5.2, 8.25), (4.4, 8.25)], ROUTE[1])
    ax.plot(5.2, 5.45, "o", ms=2.5, color=ROUTE[1], zorder=3)
    label(ax, 5.45, 5.8, r"$\beta$", ROUTE[1]); label(ax, 5.35, 7.1, "route", ROUTE[1])
    # observation -> policy -> command -> simulation
    path(ax, [(4.4, 9.1), (6.6, 9.1)]); label(ax, 5.5, 9.42, r"$o_t$", ha="center")
    path(ax, [(8.0, 7.9), (8.0, 6.3)]); label(ax, 8.17, 7.1, r"$a_\psi, a_v$")
    path(ax, [(8.0, 4.6), (8.0, 1.2)])
    # reward, used only in training
    path(ax, [(10.0, 0.6), (10.45, 0.6), (10.45, 8.75), (10.0, 8.75)], "0.45", (0, (3, 2)))
    label(ax, 10.78, 4.6, r"reward $r_t$ (training only)", "0.35", ha="center", rotation=270)

    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, "overview.pdf")
    fig.savefig(out)
    fig.savefig(out.replace(".pdf", ".png"), dpi=300)
    fig.savefig(out.replace(".pdf", ".svg"))
    print("wrote", os.path.normpath(out))


if __name__ == "__main__":
    main()
