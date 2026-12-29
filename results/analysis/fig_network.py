"""Paper Fig. 5: the network (diagram, no data).

Run from anywhere:

    python results/analysis/fig_network.py

Writes latex/figures/network.pdf (+ .png preview, + .svg with editable text),
single-column width. Sizes follow solution/encoder.py: per-row network phi
(64, 64), attention pooling with 4 heads and the query from the 52-value
context, concatenation 52 + 3 x 64 = 244, shared layers 256, 256, then
actor and critic layers 256, 256 each (net_arch).
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "latex", "figures")

PROBE = ("#fdebd3", "#d9822b")     # maneuver probe (orange, as in Fig. 2)
NEUTRAL = ("#f2f2f2", "0.3")
POLICY = ("#e4f1e6", "#2e8b57")    # policy (green, as in Fig. 2)
LINE = "0.25"


def box(ax, x, y, w, h, colors, title, sub=None, bold=False):
    fc, ec = colors
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=fc, ec=ec, lw=0.9, zorder=2))
    weight = "bold" if bold else "normal"
    if sub is None:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=7,
                fontweight=weight, zorder=3)
    else:
        ax.text(x + w / 2, y + 0.66 * h, title, ha="center", va="center", fontsize=7,
                fontweight=weight, zorder=3)
        ax.text(x + w / 2, y + 0.28 * h, sub, ha="center", va="center", fontsize=6.3, zorder=3)


def arrow(ax, xy_from, xy_to, color=LINE, over=False):
    """Arrow; over=True draws a white halo so it passes over a crossing line."""
    effects = [pe.Stroke(linewidth=3.2, foreground="white"), pe.Normal()] if over else None
    ax.annotate("", xy=xy_to, xytext=xy_from, zorder=4 if over else 1,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=0.9, mutation_scale=7,
                                shrinkA=0, shrinkB=0, path_effects=effects))


def label(ax, x, y, text, ha="left", color=LINE):
    ax.text(x, y, text, fontsize=6, ha=ha, va="center", color=color, style="italic", zorder=5)


def main():
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"],
                         "mathtext.fontset": "stix", "pdf.fonttype": 42,
                         "svg.fonttype": "none"})   # SVG keeps text editable
    fig, ax = plt.subplots(figsize=(3.5, 3.45))
    ax.set_xlim(-0.1, 10.1); ax.set_ylim(-0.1, 10.1)
    ax.axis("off")

    # columns: context, then the three sets
    cx, cw = 0.0, 1.5
    sets = [  # x, title, size, colours
        (1.65, "Traffic", "10 × 11 or 9 × 16", NEUTRAL),
        (4.40, "Restricted areas", "5 × 7", NEUTRAL),
        (7.15, "Probe candidates", "27 × 9", PROBE),
    ]
    sw = 2.6

    # row 1: inputs
    y_in, h_in = 8.85, 1.15
    box(ax, cx, y_in, cw, h_in, NEUTRAL, r"Context $\mathbf{c}$", "52")
    for x, title, size, col in sets:
        box(ax, x, y_in, sw, h_in, col, title, size)

    # rows 2 and 3: per-row network and attention pooling
    y_phi, h_phi = 7.25, 0.95
    y_att, h_att = 5.45, 1.05
    y_bus = (y_phi + y_att + h_att) / 2           # query line between the two rows
    for x, _, _, col in sets:
        xm = x + sw / 2
        box(ax, x, y_phi, sw, h_phi, col, r"$\phi$: 64, 64", "each row", bold=False)
        box(ax, x, y_att, sw, h_att, col, "Attention", "4 heads")
        arrow(ax, (xm, y_in), (xm, y_phi + h_phi))
        arrow(ax, (xm, y_phi), (xm, y_att + h_att), over=True)
        # query enters the attention box left of the centre
        arrow(ax, (x + 0.35, y_bus), (x + 0.35, y_att + h_att))

    # query bus from the context
    xq = cx + 1.05
    x_end = sets[-1][0] + 0.35
    ax.plot([xq, x_end], [y_bus, y_bus], color=LINE, lw=0.9, zorder=1)
    ax.plot([xq, xq], [y_in, y_bus], color=LINE, lw=0.9, zorder=1)
    ax.add_patch(FancyBboxPatch((xq - 0.06, y_bus - 0.06), 0.12, 0.12,
                                boxstyle="circle,pad=0", fc=LINE, ec=LINE, zorder=3))
    ax.text(xq + 0.24, (y_in + y_bus) / 2, r"query $\mathbf{q}(\mathbf{c})$", rotation=90, fontsize=6,
            ha="center", va="center", color=LINE, style="italic")

    # row 4: concatenation
    y_cat, h_cat = 3.85, 0.9
    box(ax, cx, y_cat, 9.75, h_cat, NEUTRAL, r"Concatenation: $52 + 3 \times 64 = 244$", bold=False)
    xc = cx + 0.45
    arrow(ax, (xc, y_in), (xc, y_cat + h_cat))
    for x, _, _, _ in sets:
        xm = x + sw / 2
        arrow(ax, (xm, y_att), (xm, y_cat + h_cat))
        label(ax, xm + 0.12, (y_att + y_cat + h_cat) / 2, r"$\mathbf{z}$, 64")

    # row 5: shared layers
    y_sh, h_sh = 2.4, 0.85
    box(ax, cx, y_sh, 9.75, h_sh, POLICY, "Shared layers: 256, 256", bold=False)
    arrow(ax, (4.875, y_cat), (4.875, y_sh + h_sh))

    # row 6: actor and critic
    y_ac, h_ac = 1.0, 0.85
    aw = 4.6
    xa, xv = cx, cx + 9.75 - aw
    box(ax, xa, y_ac, aw, h_ac, POLICY, "Actor: 256, 256", bold=False)
    box(ax, xv, y_ac, aw, h_ac, POLICY, "Critic: 256, 256", bold=False)
    arrow(ax, (xa + aw / 2, y_sh), (xa + aw / 2, y_ac + h_ac))
    arrow(ax, (xv + aw / 2, y_sh), (xv + aw / 2, y_ac + h_ac))

    # outputs
    arrow(ax, (xa + aw / 2, y_ac), (xa + aw / 2, 0.45))
    arrow(ax, (xv + aw / 2, y_ac), (xv + aw / 2, 0.45))
    ax.text(xa + aw / 2, 0.2, r"Gaussian over $(a_\psi, a_v)$", ha="center", va="center",
            fontsize=6.8)
    ax.text(xv + aw / 2, 0.2, r"Value of the state", ha="center", va="center", fontsize=6.8)

    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "network.pdf")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(path.replace(".pdf", ".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(path.replace(".pdf", ".svg"), bbox_inches="tight", pad_inches=0.02)
    print("wrote", os.path.normpath(path))


if __name__ == "__main__":
    main()
