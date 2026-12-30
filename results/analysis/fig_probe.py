"""Paper Fig. 4: the maneuver probe, 27 predicted trajectories from one situation.

Run from any folder, e.g. the repository root:

    python results/analysis/fig_probe.py search            # list candidate moments
    python results/analysis/fig_probe.py figure 4 290      # paper figure: episode, time (s)

A single-aircraft validation episode (eval seed 7777, as in fig_scenario.py)
is stepped forward without BlueSky: the controlled aircraft flies the zero
action along its planned route (kinematic model of fig_anchor.py) and every
intruder flies its fixed route at its own speed from its spawn point. At the
chosen moment, the probe itself (solution/probe.py, ManoeuvreProbeObservation)
predicts the 27 candidate trajectories over 240 s, with the same command
mapping and turn guard as the action. Aircraft performance is approximated
(acceleration 1 m/s^2, bank 25 deg); in BlueSky these come from the
performance model. Writes to latex/figures/ (git-ignored).
"""
import functools
import math
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.lines import Line2D

GYM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "bluesky-gym")
sys.path.insert(0, GYM)                  # the code, from wherever the script is started
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fig_anchor as fa                  # noqa: E402
from solution.probe import ManoeuvreProbeObservation   # noqa: E402
from solution.actions import AnchoredSpeedAction        # noqa: E402
from solution.route import to_latlon                    # noqa: E402

OUT = fa.OUT
H = 240
LOS_NM = 5.0
ALT_M = 350.0
AXMAX = 1.0
BANK = math.radians(25.0)

C_CLEAR, C_LOS, C_AREA, C_EXIT = "#2e8b57", "#c0392b", "#8e44ad", "#7f6000"


def intruder_track(route_nm, speed_nm_s, t0, n):
    """(n + 1, 2) positions from time t0 on, along the polyline, then straight on."""
    P = np.asarray(route_nm, dtype=float)
    seg = np.diff(P, axis=0)
    L = np.linalg.norm(seg, axis=1)
    cum = np.concatenate(([0.0], np.cumsum(L)))
    d = (t0 + np.arange(n + 1)) * speed_nm_s
    out = np.column_stack((np.interp(d, cum, P[:, 0]), np.interp(d, cum, P[:, 1])))
    beyond = d > cum[-1]
    if beyond.any():
        u = seg[-1] / max(L[-1], 1e-9)
        out[beyond] = P[-1] + (d[beyond] - cum[-1])[:, None] * u
    return out


@functools.lru_cache(maxsize=4)
def flight(k):
    """Scenario, planner and the zero-action flight of episode k (computed once)."""
    sc = fa.episode(k)
    planner, ref, start, goal, route, nm = fa.setup(sc)
    path = fa.fly(start, goal, route, planner, fa.bearing(start, goal))
    anchors = fa.anchors_along(path, route, goal, planner)
    return sc, planner, ref, nm, start, goal, route, path, anchors


def situation(k, t):
    """Everything the probe and the plot need at time t of episode k."""
    sc, planner, ref, nm, start, goal, route, path, anchors = flight(k)
    if t >= len(path) - 1:
        return None
    own = path[t]
    hdg = fa.bearing(path[t - 1], path[t])
    tracks = [intruder_track(nm(np.asarray(r.waypoints)), r.speed / 1852.0, t, H)
              for r in sc.intruder_routes]
    return dict(sc=sc, planner=planner, ref=ref, nm=nm, start=start, goal=goal, route=route,
                path=path, own=own, hdg=hdg, anchor=anchors[t], tracks=tracks)


def run_probe(s):
    probe = ManoeuvreProbeObservation(los_nm=LOS_NM)
    speed = AnchoredSpeedAction(nominal_kt=150.0 / 0.514444)
    ll = lambda p: to_latlon(p, *s["ref"])
    own_ll = ll(s["own"])[0]
    h_cmd, cas_cmd = probe.commands(s["hdg"], fa.bearing(s["own"], s["anchor"]), 135.0,
                                    speed.target_kt)
    own = dict(lat=own_ll[0], lon=own_ll[1], hdg=s["hdg"], tas=150.0, alt=ALT_M,
               axmax=AXMAX, bank=BANK, hdg_cmd=h_cmd, cas_cmd_kt=cas_cmd)
    tl = np.column_stack([ll(tr)[:, 0] for tr in s["tracks"]])
    tn = np.column_stack([ll(tr)[:, 1] for tr in s["tracks"]])
    feats = probe.observe(own, (tl, tn), [o.vertices for o in s["sc"].obstacles],
                          s["sc"].sector, goal=ll(s["goal"])[0], capture_nm=fa.CAPTURE_NM)
    from solution.probe import kinematic_latlon
    from bluesky.tools.aero import vcas2tas, kts
    lat, lon = kinematic_latlon(own_ll[0], own_ll[1], s["hdg"], 150.0, h_cmd,
                                vcas2tas(cas_cmd * kts, ALT_M), AXMAX, BANK, H)
    lat0, lon0 = s["ref"]
    traj = np.stack(((lat - lat0) * 60.0,
                     (lon - lon0) * 60.0 * np.cos(np.radians(lat0))), axis=-1)   # (C, n+1, 2)
    return probe, feats, traj


def outcome(feats):
    los = feats["probe_los"] > 0
    area = feats["probe_obstacle"] > 0
    out = feats["probe_outside"] > 0
    cls = np.full(los.shape, "clear", dtype=object)
    cls[out] = "exit"
    cls[area] = "area"
    cls[los] = "los"
    return cls


def search(episodes=range(0, 25)):
    for k in episodes:
        n = len(flight(k)[7])
        for t in range(30, n - 60, 20):
            s = situation(k, t)
            if s is None:
                break
            probe, feats, _ = run_probe(s)
            cls = outcome(feats)
            zero = int(np.flatnonzero((probe.a0 == 0) & (probe.a1 == 0))[0])
            counts = {c: int((cls == c).sum()) for c in ("clear", "los", "area", "exit")}
            if cls[zero] == "los" and counts["clear"] >= 4 and counts["area"] >= 3:
                print(f"ep {k:2d} t {t:4d}  {counts}", flush=True)
        print(f"-- ep {k} done", flush=True)


def scale_bar(ax, x, y, length):
    ax.plot([x, x + length], [y, y], color="k", lw=1.2, solid_capstyle="butt", zorder=9)
    ax.text(x + length / 2, y + 0.7, f"{length:g} NM", ha="center", va="bottom", fontsize=7, zorder=9,
            bbox=dict(fc="white", ec="none", pad=0.6))


def figure(k, t):
    """One panel per speed, so that no candidate hides another."""
    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Times New Roman", "Liberation Serif", "STIXGeneral"],
                         "font.size": 8, "pdf.fonttype": 42, "hatch.linewidth": 0.4,
                         "mathtext.fontset": "stix"})
    s = situation(k, t)
    probe, feats, traj = run_probe(s)
    cls = outcome(feats)
    colors = {"clear": C_CLEAR, "los": C_LOS, "area": C_AREA, "exit": C_EXIT}
    ends = {"clear": "o", "los": "x", "area": "s", "exit": "^"}
    xy = fa.xy
    zero = int(np.flatnonzero((probe.a0 == 0) & (probe.a1 == 0))[0])
    e, n = s["own"][1], s["own"][0]

    fig, axes = plt.subplots(1, 3, figsize=(3.5, 1.72))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.9, bottom=0.225, wspace=0.04)
    for ax, a1, name in zip(axes, (-1.0, 0.0, 1.0), ("200 kt", "292 kt", "317 kt")):
        for ob in s["sc"].obstacles:
            P = s["nm"](np.asarray(ob.vertices))
            ax.add_patch(MplPolygon(np.column_stack(xy(P)), closed=True, fc=fa.AREA_FC,
                                    ec=fa.AREA_EC, lw=0.6, hatch="////", zorder=2))
        for tr in s["tracks"]:
            ax.plot(*xy(tr), color="0.45", lw=0.7, ls=(0, (1, 1.2)), zorder=3)
            fa_tri(ax, tr[0], tr[5], "0.25", size=1.5)
        for c in np.flatnonzero(probe.a1 == a1):
            col = colors[cls[c]]
            ax.plot(*xy(traj[c]), color=col, lw=1.6 if c == zero else 0.8, zorder=5)
            ax.plot(*xy(traj[c, -1]), ls="", marker=ends[cls[c]], ms=2.8, mew=0.9, color=col,
                    zorder=6)
        if a1 == 0.0:                       # where the zero action loses separation
            T = np.stack(s["tracks"], axis=1)                              # (n + 1, J, 2)
            d = np.linalg.norm(T - traj[zero][:, None, :], axis=2)
            i, j = np.unravel_index(np.argmin(d), d.shape)
            q = T[i, j]
            ax.add_patch(plt.Circle((q[1], q[0]), LOS_NM, fill=False, ec="k", lw=0.8,
                                    ls=(0, (3, 1.5)), zorder=7))
            ax.plot(q[1], q[0], "k.", ms=3, zorder=7)
            print("zero action: closest approach", round(float(d.min()), 2), "NM at", i, "s")
        fa_tri(ax, s["own"], traj[zero, 3], fa.BLUE, size=1.7)
        ax.set_xlim(e - 5.0, e + 25.0)
        ax.set_ylim(n - 21.0, n + 13.0)
        ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("0.7"); sp.set_linewidth(0.5)
        ax.set_title(name, fontsize=8, pad=3)
    scale_bar(axes[0], e - 3.5, n + 9.0, 10.0)

    handles = [
        Line2D([], [], color=C_CLEAR, lw=1.0, marker="o", ms=3, label="No violation"),
        Line2D([], [], color=C_LOS, lw=1.0, marker="x", ms=3.5, label="Loss of separation"),
        Line2D([], [], color=C_AREA, lw=1.0, marker="s", ms=3, label="Area entry"),
        Line2D([], [], marker=(3, 0, -90), ls="", color=fa.BLUE, ms=5, label="Controlled"),
        Line2D([], [], color="0.45", marker=(3, 0, -90), mfc="0.25", mec="0.25", ms=5, lw=0.7,
               ls=(0, (1, 1.2)), label="Intruder, predicted"),
        Line2D([], [], color="k", lw=0.8, ls=(0, (3, 1.5)), label="5 NM"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=7,
               handlelength=1.9, columnspacing=0.9, handletextpad=0.5, borderaxespad=0.1)
    path = os.path.join(OUT, "probe.pdf")
    fig.savefig(path)
    fig.savefig(path.replace(".pdf", ".png"), dpi=300)
    for a1 in (-1.0, 0.0, 1.0):
        print(a1, [(float(a), c) for a, c in zip(probe.a0[probe.a1 == a1], cls[probe.a1 == a1])])


def fa_tri(ax, pos, nxt, color, size=1.3):
    """Triangle at pos (north, east) pointing towards nxt."""
    d = nxt - pos
    ang = math.atan2(d[0], d[1])                       # plot angle: east = x, north = y
    tri = np.array([[1.0, 0.0], [-0.7, 0.6], [-0.7, -0.6]]) * size
    rot = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
    ax.add_patch(MplPolygon(tri @ rot.T + np.array([pos[1], pos[0]]), closed=True,
                            fc=color, ec="none", zorder=8))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1] == "search":
        search()
    else:
        figure(int(sys.argv[2]), int(sys.argv[3]))
