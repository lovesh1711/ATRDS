"""How well does the manoeuvre probe predict what BlueSky then flies?

Run from bluesky-gym/:

    python ../results/analysis/probe_accuracy.py --states 60 --workers 8 --out probe_accuracy.json

Each state is a single-agent episode (seeds 10000+, away from the test seed 42)
flown for a few random actions. At that state the probe predicts all 27
candidates for 240 s. Then each candidate is actually flown: the episode is
replayed to the same state, the candidate's heading and speed are held, and the
simulator's track is compared with the prediction every 10 s.

Reported: position error of the predicted ownship track, error in the distance
to the nearest other aircraft (both sampled every 10 s), and whether the probe's
predicted loss of separation, restricted-area time and sector exit match what
was flown.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np

REPO = os.path.abspath(".")
FINAL_SA = dict(route_mode="visibility", route_budget_frac=0.8, route_budget_hard_frac=0.95,
                route_least_penetration=True, intent=True, route_obs=True, probe=True,
                turn_guard_deg=135.0, speed_mode="anchored", speed_min_kt=200.0)


def _nearest(lat, lon, olat, olon, flat_nm):
    d = flat_nm(lat, lon, olat, olon)
    d = d[np.isfinite(d)]
    return float(d.min()) if d.size else np.nan


def _state(seed, k0=7):
    sys.path.insert(0, REPO)
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import bluesky as bs
    from bluesky.tools.aero import kts, vcas2tas
    from solution.envs import ShapedSectorEnv
    from solution.probe import flat_nm, kinematic_latlon

    env = ShapedSectorEnv(**FINAL_SA)
    p = env.probe_obs
    step_s = env.action_frequency
    prefix = np.random.default_rng(seed).uniform(-1, 1, size=(k0, 2))

    def replay():
        env.reset(seed=seed)
        for a in prefix:
            _, _, te, tr, _ = env.step(a)
            if te or tr:
                return False
        return bs.traf.id2idx(env.agent) >= 0

    if not replay():
        env.close()
        return []
    feat = env._probe_observe(env.agent)
    i = bs.traf.id2idx(env.agent)
    h, cas = p.commands(float(bs.traf.hdg[i]), env._anchor_qdr(env.agent),
                        env.goal_heading_action.turn_guard_deg, env.speed_action.target_kt)
    lat, lon = kinematic_latlon(
        float(bs.traf.lat[i]), float(bs.traf.lon[i]), float(bs.traf.hdg[i]),
        float(bs.traf.tas[i]), h, vcas2tas(cas * kts, float(bs.traf.alt[i])),
        float(bs.traf.perf.axmax[i]), env._bank(i), p.horizon)
    olat, olon = env._traffic_futures(env.agent, p.horizon)

    rows = []
    for c in range(p.n):
        if not replay():
            break
        hold_h, hold_v = float(h[c]), float(cas[c])
        env.goal_heading_action.execute = lambda ac, a, la, lo: bs.stack.stack(f"HDG {ac} {hold_h}")
        env.speed_action.execute = lambda ac, a: bs.stack.stack(f"SPD {ac} {hold_v:.2f}")
        m0 = dict(env.metrics[env.agent])
        pos_err, near_pred, near_flown, info = [], [], [], m0
        for k in range(p.horizon // step_s):
            _, _, te, tr, info = env.step(np.zeros(2))
            j = bs.traf.id2idx(env.agent)
            if te or tr or j < 0:
                break
            t = (k + 1) * step_s
            pos_err.append(float(flat_nm(bs.traf.lat[j], bs.traf.lon[j], lat[c, t], lon[c, t])))
            others = [n for n in range(bs.traf.ntraf) if n != j]
            near_flown.append(_nearest(bs.traf.lat[j], bs.traf.lon[j],
                                       bs.traf.lat[others], bs.traf.lon[others], flat_nm))
            near_pred.append(_nearest(lat[c, t], lon[c, t], olat[t], olon[t], flat_nm))
        del env.goal_heading_action.execute, env.speed_action.execute
        flown = {m: float(info[m] - m0[m]) for m in
                 ("intrusion_time", "time_in_restricted_area", "time_outside_sector")}
        rows.append(dict(
            seed=seed, cand=c, steps=len(pos_err), pos_err=pos_err,
            near_pred=near_pred, near_flown=near_flown,
            los_pred=float(feat["probe_los"][c] * p.horizon), los_flown=flown["intrusion_time"],
            obst_pred=float(feat["probe_obstacle"][c] * p.horizon),
            obst_flown=flown["time_in_restricted_area"],
            exit_pred=float(feat["probe_outside"][c] * p.horizon),
            exit_flown=flown["time_outside_sector"]))
    env.close()
    return rows


def _flags(rows, pred, flown):
    p = np.array([r[pred] > 0 for r in rows])
    f = np.array([r[flown] > 0 for r in rows])
    tp, fp, fn = int((p & f).sum()), int((p & ~f).sum()), int((~p & f).sum())
    err = np.abs(np.array([r[pred] - r[flown] for r in rows]))
    return dict(both=tp, predicted_only=fp, flown_only=fn,
                neither=int((~p & ~f).sum()), mean_abs_err_s=float(err.mean()))


def summarize(rows):
    pos = np.concatenate([r["pos_err"] for r in rows if r["pos_err"]])
    last = np.array([r["pos_err"][-1] for r in rows if r["steps"] == 24])
    near = np.array([(a, b) for r in rows for a, b in zip(r["near_pred"], r["near_flown"])
                     if np.isfinite(a) and np.isfinite(b) and min(a, b) < 20.0])
    cpa = np.array([(np.nanmin(r["near_pred"]), np.nanmin(r["near_flown"])) for r in rows
                    if r["near_pred"] and np.isfinite(np.nanmin(r["near_flown"]))])
    cpa = cpa[cpa.min(axis=1) < 20.0]
    q = lambda x: {"median": float(np.median(x)), "p90": float(np.percentile(x, 90)),
                   "max": float(np.max(x))}
    return {
        "states": len({r["seed"] for r in rows}), "flights": len(rows),
        "full_240s_flights": int(len(last)),
        "position_error_nm": q(pos), "position_error_at_240s_nm": q(last),
        "nearest_aircraft_error_nm_(<20nm)": q(np.abs(near[:, 0] - near[:, 1])),
        "closest_approach_error_nm_(<20nm)": q(np.abs(cpa[:, 0] - cpa[:, 1])),
        "loss_of_separation": _flags(rows, "los_pred", "los_flown"),
        "restricted_area": _flags(rows, "obst_pred", "obst_flown"),
        "sector_exit": _flags(rows, "exit_pred", "exit_flown"),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--states", type=int, default=60)
    ap.add_argument("--first-seed", type=int, default=10000)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default="probe_accuracy.json")
    args = ap.parse_args()
    seeds = [args.first_seed + k for k in range(args.states)]
    if 42 in seeds:
        raise SystemExit("seed 42 is the test stream, pick another --first-seed")
    t0, rows = time.time(), []
    with get_context("spawn").Pool(min(args.workers, len(seeds))) as pool:
        for k, out in enumerate(pool.imap_unordered(_state, seeds), 1):
            rows += out
            if k % max(1, len(seeds) // 10) == 0:
                print(f"  {k}/{len(seeds)} states, {time.time() - t0:.0f} s", flush=True)
    summary = summarize(rows)
    print(json.dumps(summary, indent=2))
    with open(args.out, "w") as fh:
        json.dump({"summary": summary, "rows": rows}, fh)


if __name__ == "__main__":
    main()
