"""The ablation table: what each part of the method adds, on the validation stream.

Run from bluesky-gym/:

    python ../results/analysis/ablation_table.py

Every row of a table is scored on the same episodes of eval seed 7777 (1000
SA, 300 MA, 1000 for the MA offset table), so the differences are paired. Rows with several training seeds are averaged
over the seeds per episode; "seeds" gives the spread of the single models.
"vs" is the paired difference to the row above (or to the row whose index is
given), +- its standard error over episodes. Training-seed noise comes on top,
see the seed spread.

All stage-1 rows were trained from scratch with the same budget (15M SA, 20M
MA steps). The last SA row and the MA offset table are the longer training
lines behind the final models.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, ".")
from solution.validate import per_episode  # noqa: E402

V = "../results/validation/"
ROWS = {
    "sa": [
        ("goal-anchored actions (15M)", "val_sa_2723131", ["goal_s0", "goal_s1", "goal_s2"]),
        ("+ route anchor (15M)", "val_sa_2723131", ["route_s0", "route_s1", "route_s2"]),
        ("+ intent, anchored speed, event costs (15M)", "val_sa_2520129",
         ["sa_2426195", "sa_2426196"]),
        ("+ manoeuvre probe (15M)", "val_sa_2520129", ["sa_2517962", "sa_2517964"]),
        ("final: + fallback routing, 60M, re-timed traffic", "val_sa_2543085",
         ["sa_2539973"]),
    ],
    "ma": [
        ("goal-anchored actions, MLP encoder (20M)", "val_ma_2723454", ["goal_mlp"]),
        ("+ route anchor (20M)", "val_ma_2723454", ["route_s0", "route_s1"]),
        ("+ intent, anchored speed, event costs (20M)", "val_ma_2520130",
         ["ma_2426198", "ma_2426199"]),
        ("+ manoeuvre probe and shared intent (20M)", "val_ma_2520130", ["ma_2517963"]),
        ("+ lateral offset, evaluation only (20M)", "val_ma_2723454", ["probe1_off3"]),
    ],
    # the offset on the longer MA line, scored on 1000 episodes
    "ma_offset": [
        ("probe line, fallback routing, no offset (60M)", "val_ma_2723455", ["ma_2531101"]),
        ("+ lateral offset, evaluation only (60M)", "val_ma_2723455", ["off3"]),
        ("20M more without the offset (80M, control)", "val_ma_2723455", ["ma_2535702"], 0),
        ("20M more with the offset (80M, final)", "val_ma_2723455", ["ma_2539972"]),
    ],
}
EPISODES = {"sa": 1000, "ma": 300, "ma_offset": 1000}


def load(folder, label):
    path = os.path.join(V, folder, "val.json")
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        res = json.load(fh)
    return per_episode(res[label]) if label in res else None


def table(kind):
    print(f"\n{kind.upper()} (eval seed 7777, {EPISODES[kind]} episodes)\n")
    print(f"{'':52s} {'ALL3':>6s} {'intr':>6s} {'restr':>6s} {'out':>5s} {'clean%':>6s} "
          f"{'miss':>4s}  {'seeds':>13s}  vs")
    seen, eps0 = [], None
    for row in ROWS[kind]:
        name, folder, labels = row[:3]
        ref = seen[row[3]] if len(row) > 3 else (seen[-1] if seen else None)
        got = [load(folder, lab) for lab in labels]
        if any(g is None for g in got):
            print(f"{name:52s} (missing {folder})")
            seen.append(None)
            continue
        for eps, _ in got:
            if eps0 is None:
                eps0 = eps
            if eps != eps0:
                raise SystemExit(f"{folder}: different episodes, not comparable")
        mean = {k: np.mean([g[1][k] for g in got], axis=0)
                for k in ("ALL3", "intrusion_time", "time_in_restricted_area",
                          "time_outside_sector", "clean")}
        misses = np.mean([g[1]["misses"] for g in got])
        singles = [g[1]["ALL3"].mean() for g in got]
        spread = f"{min(singles):.1f}-{max(singles):.1f}" if len(got) > 1 else "1 seed"
        vs = ""
        if ref is not None:
            d = mean["ALL3"] - ref
            vs = f"{d.mean():+6.2f} +- {d.std(ddof=1) / np.sqrt(len(d)):.2f}"
        print(f"{name:52s} {mean['ALL3'].mean():6.2f} {mean['intrusion_time'].mean():6.2f} "
              f"{mean['time_in_restricted_area'].mean():6.2f} "
              f"{mean['time_outside_sector'].mean():5.2f} {100 * mean['clean'].mean():6.1f} "
              f"{misses:4.1f}  {spread:>13s}  {vs}")
        seen.append(mean["ALL3"])


if __name__ == "__main__":
    for kind in ROWS:
        table(kind)
