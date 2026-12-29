"""How often does the route planner need its fallbacks? (paper, Section IV-B)

Run from bluesky-gym/:

    python ../results/analysis/route_stats.py

Plans every route of the validation scenarios (eval seed 7777, 1000 SA
episodes and 300 MA episodes = 3000 routes) with the final models' planner
settings, without the simulator. Result (22 Dec 2026):

    SA: direct 38.2%, around at 2.5 NM 50.8%, reduced clearance 8.7%,
        least penetration 2.3%
    MA: direct 39.1%, around at 2.5 NM 49.7%, reduced clearance 7.4%,
        least penetration 3.8%
"""
import sys, collections, numpy as np
sys.path.insert(0, ".")
from gymnasium.utils import seeding
from core.scenario import ScenarioGenerator
from solution.route import RoutePlanner
FLY = 150.0 * 3000.0 / 1852.0          # NM flyable at nominal speed in the time limit
def run(kind, n_eps, hard, offset):
    rng, _ = seeding.np_random(7777)
    if kind == "SA":
        gen = ScenarioGenerator(n_obstacles=5, n_intruders=10, agent_speed=150.0, center=(52.0, 4.0))
    else:
        gen = ScenarioGenerator(n_obstacles=5, n_intruders=0, n_agents=10, agent_speed=150.0, center=(52.0, 4.0))
    pl = RoutePlanner(clearance_nm=2.5, budget_nm=0.8 * FLY, budget_hard_nm=hard * FLY,
                      least_penetration=True, lateral_offset_nm=offset)
    c = collections.Counter(); ratio = []
    for _ in range(n_eps):
        sc = gen.generate(rng)
        sector = sc.sector
        pl.reset([o.vertices for o in sc.obstacles], sector, tuple(np.mean(np.asarray(sector), axis=0)))
        for a in sc.agents:
            d0, h0, l0 = pl.n_direct, pl.n_hard_budget, pl.n_least_pen
            w = pl.plan(a.start, a.goal)
            if pl.n_direct > d0: c["direct"] += 1
            elif pl.n_least_pen > l0: c["least penetration"] += 1
            elif not len(w): c["no route (straight)"] += 1
            else:
                c[f"around, clearance {pl.last_clearance:g} NM" + (" (hard budget)" if pl.n_hard_budget > h0 else "")] += 1
    n = sum(c.values())
    print(f"{kind}: {n} routes")
    for k, v in sorted(c.items(), key=lambda x: -x[1]):
        print(f"  {k:40s} {v:5d}  {100*v/n:5.1f}%")
run("SA", 1000, 0.95, 0.0)
run("MA", 300, 0.85, 3.0)
