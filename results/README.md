# Results

## Test set (seed 42, first 1000 episodes)

`test/final_2545470/` has the per-episode CSVs and harness output for the
final models. `test/neutral_2084515/` has the same for the do-nothing policy,
which just flies straight at the goal.

The baselines were run later with `solution/validate.py` on seed 42:
`test/baselines_sa_2732776/` and `test/baselines_ma_2732778/` hold the planned
route (`r_none`) and the planned route with MVP (`mvp`).
`test/final_rerun_sa_2732777/` and `test/final_rerun_ma_2732779/` rerun the
final models the same way. They give exactly the numbers of `final_2545470`,
so all rows fly the same episodes and the files merge:

    cd bluesky-gym
    python -m solution.validate --summarize ../results/test/baselines_sa_2732776/val.json ../results/test/final_rerun_sa_2732777/val.json

| Track | Policy | Intrusion [s] | Restricted [s] | Outside [s] | Sum [s] | Goal | Clean | Flight [s] |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SA | do nothing | 96.0 | 130.0 | 0.0 | 226.0 | 100% | 9.9% | 852 |
| SA | planned route | 135.5 | 2.4 | 0.0 | 137.9 | 100% | 21.7% | 1025 |
| SA | planned route + MVP | 48.8 | 9.3 | 0.8 | 59.0 | 100% | 41.5% | 1066 |
| SA | final | 12.4 | 1.8 | 0.1 | 14.3 | 100% | 76.8% | 1153 |
| MA | do nothing | 64.8 | 121.7 | 0.0 | 186.4 | 100% | 17.9% | 848 |
| MA | planned route | 131.5 | 2.5 | 0.0 | 134.0 | 100% | 25.3% | 1050 |
| MA | planned route + MVP | 0.1 | 6.6 | 2.3 | 9.0 | 99.97% | 92.2% | 1071 |
| MA | final | 2.9 | 2.1 | 0.0 | 5.0 | 100% | 91.5% | 1066 |

Paired differences of the sum, MVP minus final: SA 44.66 +- 3.95 s, MA
3.99 +- 0.75 s.

Times are seconds per flight (per aircraft in MA, 10 000 aircraft). A clean
flight reaches its goal without any intrusion, restricted-area entry or sector
exit. In the MA CSV each row is one aircraft, so the episode is row // 10.

## How the models were picked

I compared candidates on a validation stream (seed 7777, 1000 SA or 300 MA
episodes) and only ran the chosen ones on the test seed 42. The rule was fixed beforehand: lowest
unsafe time wins, anything within two standard errors of the best counts as a
tie, and ties go to the higher share of clean flights. The files in
`validation/` use the same episodes per track, so you can merge them. The one
exception is `val_ma_2723455`, a 1000-episode MA run I did afterwards:

    cd bluesky-gym
    python -m solution.validate --summarize ../results/validation/val_sa_*/val.json

| Candidate | Sum [s] | Clean |
| --- | ---: | ---: |
| SA `sa_2521687` (previous stage) | 15.88 | 75.7% |
| SA `sa_2527464` (15M more steps, as a control) | 15.29 | 75.7% |
| SA `sa_2539974` (15M more, deciding every 5 s) | 16.56 | 76.0% |
| SA `sa_2539973` (15M more, re-timed traffic), final | 15.02 | 77.2% |
| MA `ma_2531101` (previous stage) | 9.00 | 87.2% |
| MA `ma_2535702` (20M more, as a control) | 9.46 | 86.1% |
| MA `ma_2531101` with the lateral offset, no retraining | 8.01 | 89.6% |
| MA `ma_2539972` (20M more with the lateral offset), final | 8.04 | 89.9% |

## MVP grid

`mvp_grid/` has the 23 validation jobs (seed 7777) of the MVP settings grid,
86 settings in SA and 98 in MA plus the planned route alone (`r_none`). Labels
read `r_<version>_<method>_<look-ahead>_<f>`, where `cur` is BlueSky's version
(change added to the current velocity) and `rou` adds the change to the
velocity the route commands. All jobs of a track fly the same episodes, so
they merge:

    cd bluesky-gym
    python -m solution.validate --summarize ../results/mvp_grid/val_sa_*/val.json
    python -m solution.validate --summarize ../results/mvp_grid/val_ma_*/val.json

The lowest sum, which is what went to the test set: SA `r_rou_BOTH_60_1.5`
(65.26 s, 43.6% clean), MA `r_cur_BOTH_60_1.2` (9.65 s, 90.3% clean).

## The other folders

`training/` has the training log and settings (`*_meta.json`) for every stage
of both final models. The SA line is `sa_2517964`, `sa_2521686`,
`sa_2521687`, `sa_2539973`; the MA line is `ma_2517963`, `ma_2521690`,
`ma_2531101`, `ma_2539972`.

`videos/video_2549833/` has the videos of five scenarios per setting and the
seed tables they were picked from (`seeds_*.json`).

`analysis/` has the scripts behind the numbers above, run from
`bluesky-gym/`. The `fig_*.py` scripts draw the paper figures into
`latex/figures/` and run from any folder. `route_conflicts.py` shows where the multi-agent intrusions
happen and what the lateral offset changes. `traffic_counts.py` measures how
much harder the re-timed training traffic is. `ablation_table.py` and
`probe_accuracy.py` are described below.

`ablation/` has the older models the ablation needs (meta and training log; the
model files are left out of git like the others).

## Ablation

What each part adds, on the validation stream (seed 7777). The stage-1 rows were
all trained from scratch with the same budget, 15M steps for SA and 20M for MA.
Rows with several training seeds are averaged per episode. "vs" is the paired
difference to the row above, with its standard error over episodes.

    cd bluesky-gym
    python ../results/analysis/ablation_table.py

| SA, 1000 episodes | Sum [s] | Restricted [s] | Clean | vs |
| --- | ---: | ---: | ---: | ---: |
| goal-anchored actions (3 seeds) | 68.8 | 45.5 | 42.8% | |
| + route anchor (3 seeds) | 58.8 | 30.5 | 53.5% | -10.0 +- 3.6 |
| + intent, anchored speed, event costs (2 seeds) | 39.4 | 14.3 | 61.8% | -19.4 +- 2.8 |
| + manoeuvre probe (2 seeds) | 24.3 | 9.1 | 71.4% | -15.1 +- 1.6 |
| final (fallback routing, 60M steps, re-timed traffic) | 15.0 | 1.6 | 77.2% | -9.3 +- 1.3 |

| MA, 300 episodes | Sum [s] | Intrusion [s] | Clean | vs |
| --- | ---: | ---: | ---: | ---: |
| goal-anchored actions, older MLP encoder | 58.2 | 11.4 | 60.3% | |
| + route anchor (2 seeds) | 34.5 | 15.7 | 75.7% | -23.7 +- 3.2 |
| + intent, anchored speed, event costs (2 seeds) | 26.2 | 8.9 | 82.1% | -8.3 +- 1.8 |
| + manoeuvre probe and shared intent | 15.1 | 3.8 | 86.3% | -11.1 +- 1.5 |
| + lateral offset at evaluation | 14.8 | 3.3 | 87.8% | -0.3 +- 0.6 |

The MA route-only models miss the goal with 19 of 3000 aircraft. That's the
early planner, before the fallback routing existed.

The lateral offset does little at stage 1, where restricted time still
dominates. On the longer line, where most of what's left is head-on intrusions
at obstacle corners, it's the biggest single change (1000 episodes):

| MA, 1000 episodes | Sum [s] | Intrusion [s] | Clean | vs |
| --- | ---: | ---: | ---: | ---: |
| 60M steps, no offset | 7.09 | 4.36 | 89.5% | |
| same model, offset at evaluation | 6.13 | 3.51 | 91.1% | -0.96 +- 0.38 (vs 60M) |
| 20M more without the offset (control) | 7.08 | 4.64 | 88.7% | -0.01 +- 0.34 (vs 60M) |
| 20M more with the offset (final) | 5.79 | 3.15 | 91.6% | -1.29 +- 0.36 (vs control) |

## Probe accuracy

`probe_accuracy.py` puts a single-agent episode in 200 different states (seeds
10000 and up), flies all 27 probe candidates in BlueSky for 240 s and compares
them with what the probe predicted. Output in `analysis/probe_accuracy_2723133/`.

| | Median | p90 | Max |
| --- | ---: | ---: | ---: |
| ownship position error [NM] | 0.004 | 0.08 | 0.20 |
| closest approach error [NM] | 0.03 | 0.14 | 0.39 |

Out of 5400 flights the probe got the loss of separation right in 5383 (9 false
alarms, 8 missed), and restricted-area entry and sector exit right in all of
them.
