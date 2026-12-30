"""Paper Fig. 1: the problem setting, one panel per setting.

Run from any folder, e.g. the repository root:

    python results/analysis/fig_scenario.py sheet          # candidates 0-11, PNG
    python results/analysis/fig_scenario.py figure 9 1     # paper figure: SA ep 9, MA ep 1

Regenerates validation episodes (eval seed 7777) without the simulator: the
validation stream calls ScenarioGenerator.generate on one seeded generator in
sequence, so episode k here is exactly episode k of solution/validate.py. Only
the initial state is drawn (no policy). Writes to latex/figures/ (git-ignored).
At sector scale (about 150 NM across) a 5 NM separation circle is too small to
read, so aircraft are drawn as symbols only.
"""
import math
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon, Patch
from matplotlib.lines import Line2D
from gymnasium.utils import seeding

GYM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "bluesky-gym")
sys.path.insert(0, GYM)                  # the code, from wherever the script is started

from core.scenario import ScenarioGenerator

SEED = 7777
CENTER = (52.0, 4.0)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "latex", "figures")


def gen(kind):
    if kind == "SA":
        return ScenarioGenerator(n_obstacles=5, n_intruders=10, agent_speed=150.0, center=CENTER)
    return ScenarioGenerator(n_obstacles=5, n_intruders=0, n_agents=10,
                             agent_speed=150.0, center=CENTER)


def episode(kind, k):
    rng, _ = seeding.np_random(SEED)
    g = gen(kind)
    for _ in range(k):
        g.generate(rng)
    return g.generate(rng)


def to_xy(p):
    """(lat, lon) -> (east, north) in NM, the inverse of core.scenario._nm_to_latlon."""
    north = (p[0] - CENTER[0]) * 60.0
    east = (p[1] - CENTER[1]) * 60.0 * math.cos(math.radians(CENTER[0]))
    return np.array([east, north])


def aircraft(ax, pos, nxt, color, size=3.0):
    """Triangle pointing from pos towards nxt."""
    d = nxt - pos
    ang = math.atan2(d[1], d[0])
    tri = np.array([[1.0, 0.0], [-0.7, 0.6], [-0.7, -0.6]]) * size
    rot = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
    ax.add_patch(MplPolygon(tri @ rot.T + pos, closed=True, fc=color, ec="none", zorder=5))


def draw(ax, sc, kind, title=None):
    sector = np.array([to_xy(v) for v in sc.sector])
    ax.add_patch(MplPolygon(sector, closed=True, fill=False, ec="0.35", lw=1.0))
    for ob in sc.obstacles:
        ax.add_patch(MplPolygon(np.array([to_xy(v) for v in ob.vertices]), closed=True,
                                fc="#f4c7c3", ec="#c0392b", lw=0.8, hatch="////", zorder=2))
    for r in sc.intruder_routes:
        pts = np.array([to_xy(w) for w in r.waypoints])
        ax.plot(pts[:, 0], pts[:, 1], color="0.55", lw=0.7, ls=(0, (4, 2)), zorder=3)
        aircraft(ax, pts[0], pts[1], "0.25")
    for a in sc.agents:
        s, g = to_xy(a.start), to_xy(a.goal)
        ax.plot([s[0], g[0]], [s[1], g[1]], color="#1f5fa8", lw=0.9, ls=(0, (1, 1.5)), zorder=3)
        aircraft(ax, s, g, "#1f5fa8")
        ax.plot(*g, marker="*", ms=8, color="#2e8b57", mec="white", mew=0.4, zorder=6)
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    if title:
        ax.set_title(title, fontsize=8)


def sheet():
    for kind in ("SA", "MA"):
        fig, axes = plt.subplots(3, 4, figsize=(12, 9))
        for k, ax in enumerate(axes.flat):
            draw(ax, episode(kind, k), kind, title=f"{kind} episode {k}")
        fig.tight_layout()
        path = os.path.join(OUT, f"candidates_{kind.lower()}.png")
        fig.savefig(path, dpi=90)
        print("wrote", path)


def figure(k_sa, k_ma):
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"],
                         "font.size": 8, "pdf.fonttype": 42})
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.73, 2.75))     # 0.8 x IEEE two-column width
    draw(a, episode("SA", k_sa), "SA", "(a) Single aircraft, ten intruders")
    draw(b, episode("MA", k_ma), "MA", "(b) Ten controlled aircraft")
    blue, grey = "#1f5fa8", "0.25"
    handles = [
        Line2D([], [], marker=(3, 0, -90), ls="", color=blue, ms=6, label="Controlled aircraft"),
        Line2D([], [], marker="*", ls="", color="#2e8b57", ms=8, label="Goal"),
        Line2D([], [], color=blue, lw=0.9, ls=(0, (1, 1.5)), label="Direct line to goal"),
        Line2D([], [], marker=(3, 0, -90), ls="", color=grey, ms=6, label="Intruder"),
        Line2D([], [], color="0.55", lw=0.7, ls=(0, (4, 2)), label="Intruder route"),
        Patch(fc="#f4c7c3", ec="#c0392b", hatch="////", label="Restricted area"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               fontsize=7, handlelength=1.8, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.11, 1, 1), w_pad=0.5)
    path = os.path.join(OUT, "scenario.pdf")
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
    print("wrote", path)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1] == "sheet":
        sheet()
    else:
        figure(int(sys.argv[2]), int(sys.argv[3]))
