"""Paper Fig. 3: what a zero heading action does, goal-anchored vs route-anchored.

Run from any folder, e.g. the repository root:

    python results/analysis/fig_anchor.py sheet        # candidates, PNG
    python results/analysis/fig_anchor.py figure 12    # paper figure, SA episode 12

Uses single-aircraft validation episodes (eval seed 7777, regenerated as in
fig_scenario.py) and the real route planner with the final settings. The
zero-action flight is integrated here with a simple kinematic model (150 m/s,
turn rate from a 25 deg bank, 1 s steps) and the waypoint switching rule of
solution/actions.py (4 NM, or the following waypoint in clear view). It
illustrates the action definition; it is not a BlueSky run. Intruders are not
drawn. Writes to latex/figures/ (git-ignored).
"""
import math
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon, Patch, Wedge
from matplotlib.lines import Line2D
from gymnasium.utils import seeding

GYM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "bluesky-gym")
sys.path.insert(0, GYM)                  # the code, from wherever the script is started

from core.scenario import ScenarioGenerator
from solution.route import RoutePlanner, to_nm

SEED = 7777
CENTER = (52.0, 4.0)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "latex", "figures")

SPEED_NM_S = 150.0 / 1852.0
TURN_RATE = math.degrees(9.81 * math.tan(math.radians(25.0)) / 150.0)   # deg/s
D_HEADING = 45.0
SWITCH_NM = 4.0
CAPTURE_NM = 5.0 / 1.852
FLYABLE_NM = 150.0 * 3000.0 / 1852.0

AREA_FC, AREA_EC = "#f4c7c3", "#c0392b"
BLUE, GREEN, ORANGE = "#1f5fa8", "#2e8b57", "#d9822b"


def episode(k):
    rng, _ = seeding.np_random(SEED)
    g = ScenarioGenerator(n_obstacles=5, n_intruders=10, agent_speed=150.0, center=CENTER)
    for _ in range(k):
        g.generate(rng)
    return g.generate(rng)


def setup(sc):
    """Planner with the final single-aircraft settings, and the frame it uses."""
    planner = RoutePlanner(clearance_nm=2.5, budget_nm=0.8 * FLYABLE_NM,
                           budget_hard_nm=0.95 * FLYABLE_NM, least_penetration=True)
    ref = tuple(np.mean(np.asarray(sc.sector, dtype=float), axis=0))
    planner.reset([o.vertices for o in sc.obstacles], sc.sector, ref)
    a = sc.agents[0]
    route_ll = planner.plan(a.start, a.goal)
    nm = lambda ll: to_nm(ll, *ref)                       # (north, east)
    return planner, ref, nm(a.start)[0], nm(a.goal)[0], nm(route_ll), nm


def bearing(p, q):
    d = q - p
    return math.degrees(math.atan2(d[1], d[0])) % 360.0  # x = north, y = east


def fly(start, goal, waypoints, planner, hdg0, t_max=3000):
    """Zero heading action: always command the bearing to the anchor."""
    p, hdg, i = start.copy(), hdg0, 0
    path = [p.copy()]
    for _ in range(t_max):
        if waypoints is not None:
            last = len(waypoints) - 1
            while i < last and planner._legal(p, waypoints[i + 1]):
                i += 1
            while i < last and np.linalg.norm(waypoints[i] - p) < SWITCH_NM:
                i += 1
            anchor = waypoints[i]
        else:
            anchor = goal
        cmd = bearing(p, anchor)
        dh = (cmd - hdg + 180.0) % 360.0 - 180.0
        hdg = (hdg + max(-TURN_RATE, min(TURN_RATE, dh))) % 360.0
        r = math.radians(hdg)
        p = p + SPEED_NM_S * np.array([math.cos(r), math.sin(r)])
        path.append(p.copy())
        if np.linalg.norm(p - goal) < CAPTURE_NM:
            break
    return np.array(path)


def anchors_along(path, waypoints, goal, planner):
    """Anchor at every step of a flown path (same switching rule as fly())."""
    out, i = [], 0
    for p in path:
        if waypoints is None:
            out.append(goal)
            continue
        last = len(waypoints) - 1
        while i < last and planner._legal(p, waypoints[i + 1]):
            i += 1
        while i < last and np.linalg.norm(waypoints[i] - p) < SWITCH_NM:
            i += 1
        out.append(waypoints[i])
    return out


def xy(a):
    """(north, east) -> plot (east, north)."""
    a = np.atleast_2d(a)
    return a[:, 1], a[:, 0]


def fan(ax, p, anchor, length):
    """Shaded +-45 deg range of commanded headings, bold arrow for a_psi = 0."""
    base = bearing(p, anchor)
    # heading (clockwise from north) -> plot angle (counter-clockwise from east)
    ax.add_patch(Wedge((p[1], p[0]), length, 90.0 - (base + D_HEADING),
                       90.0 - (base - D_HEADING), fc=ORANGE, ec=ORANGE, alpha=0.28,
                       lw=0.5, zorder=6))
    r = math.radians(base)
    q = p + length * np.array([math.cos(r), math.sin(r)])
    ax.annotate("", xy=(q[1], q[0]), xytext=(p[1], p[0]),
                arrowprops=dict(arrowstyle="-|>", lw=1.0, color=ORANGE,
                                mutation_scale=7, shrinkA=0, shrinkB=0), zorder=7)


def panel(ax, sc, planner, nm, start, goal, route, mode, title, extent, fan_t):
    sector = nm(np.asarray(sc.sector))
    ax.add_patch(MplPolygon(np.column_stack(xy(sector)), closed=True, fill=False,
                            ec="0.35", lw=0.9))
    for ob in sc.obstacles:
        P = nm(np.asarray(ob.vertices))
        ax.add_patch(MplPolygon(np.column_stack(xy(P)), closed=True, fc=AREA_FC, ec=AREA_EC,
                                lw=0.7, hatch="////", zorder=2))
    wps = route if mode == "route" else None
    hdg0 = bearing(start, goal)
    path = fly(start, goal, wps, planner, hdg0)
    if mode == "route":
        pts = np.vstack((start[None, :], route))
        ax.plot(*xy(pts), color="0.35", lw=0.8, ls=(0, (4, 2)), zorder=3)
        ax.plot(*xy(route[:-1]), ls="", marker="o", ms=2.5, color="0.35", zorder=4)
    ax.plot(*xy(path), color=BLUE, lw=1.3, zorder=5)
    anchors = anchors_along(path, wps, goal, planner)
    length = 0.17 * (extent[1] - extent[0])
    for t in fan_t:
        k = min(int(t), len(path) - 1)
        fan(ax, path[k], anchors[k], length)
    ax.plot(*xy(start), marker="o", ms=4, color=BLUE, mec="white", mew=0.4, zorder=8)
    ax.plot(*xy(goal), marker="*", ms=8, color=GREEN, mec="white", mew=0.4, zorder=8)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, fontsize=8)
    return path


def extent_of(points, margin):
    P = np.vstack(points)
    e0, e1 = P[:, 1].min() - margin, P[:, 1].max() + margin
    n0, n1 = P[:, 0].min() - margin, P[:, 0].max() + margin
    return e0, e1, n0, n1


def sheet():
    fig, axes = plt.subplots(4, 5, figsize=(15, 12))
    for k, ax in enumerate(axes.flat):
        sc = episode(k)
        planner, ref, start, goal, route, nm = setup(sc)
        direct = len(route) <= 1
        ext = extent_of([start[None], goal[None], route], 12.0)
        panel(ax, sc, planner, nm, start, goal, route, "route",
              f"ep {k}: {'direct' if direct else f'{len(route) - 1} turn wp'}", ext, [])
    fig.tight_layout()
    path = os.path.join(OUT, "candidates_anchor.png")
    fig.savefig(path, dpi=80)
    print("wrote", path)


def figure(k, fan_frac=(0.2, 0.55)):
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"],
                         "font.size": 8, "pdf.fonttype": 42, "hatch.linewidth": 0.5,
                         "mathtext.fontset": "stix"})
    sc = episode(k)
    planner, ref, start, goal, route, nm = setup(sc)
    ext = extent_of([start[None], goal[None], route], 8.0)
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.5, 2.05))
    # fans at the same fractions of each flight
    pa = fly(start, goal, None, planner, bearing(start, goal))
    pb = fly(start, goal, route, planner, bearing(start, goal))
    panel(a, sc, planner, nm, start, goal, route, "goal", "(a) Goal-anchored", ext,
          [f * (len(pa) - 1) for f in fan_frac])
    panel(b, sc, planner, nm, start, goal, route, "route", "(b) Route-anchored", ext,
          [f * (len(pb) - 1) for f in fan_frac])
    handles = [
        Line2D([], [], color=BLUE, lw=1.3, label=r"Path for $a_\psi = 0$"),
        Patch(fc=ORANGE, ec=ORANGE, alpha=0.4,
              label=r"Heading range, $a_\psi \in [-1, 1]$"),
        Line2D([], [], color="0.35", lw=0.8, ls=(0, (4, 2)), marker="o", ms=2.5,
               label="Planned route"),
        Patch(fc=AREA_FC, ec=AREA_EC, hatch="////", label="Restricted area"),
        Line2D([], [], color="0.35", lw=0.9, label="Sector boundary"),
        Line2D([], [], marker="o", ls="", color=BLUE, ms=4, label="Start"),
        Line2D([], [], marker="*", ls="", color=GREEN, ms=7, label="Goal"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=6.5,
               handlelength=1.8, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.17, 1, 1), w_pad=0.3)
    path = os.path.join(OUT, "anchor.pdf")
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.replace(".pdf", ".png"), dpi=200, bbox_inches="tight")
    print("wrote", path, "| route waypoints:", len(route), "| flight steps:", len(pa), len(pb))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1] == "sheet":
        sheet()
    else:
        figure(int(sys.argv[2]))
