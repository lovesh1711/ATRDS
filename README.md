# Look before you turn: a manoeuvre probe and route-anchored actions for RL air traffic control

This repository holds the code, trained models and evidence behind my paper
(in preparation). It's a reinforcement learning controller for aircraft that
have to avoid each other, restricted areas and the sector edge, built on the
BlueSky air traffic simulator through TU Delft's BlueSky-Gym environments. The
paper measures what each design choice adds, on held-out scenarios with paired
statistics.

## The problem

An aircraft has to reach its goal inside a sector that contains five restricted
areas and other traffic, without losing 5 NM separation, entering a restricted
area or leaving the sector. There are two settings. In the single-agent one
(SA), one controlled aircraft meets 10 scripted intruders. In the multi-agent
one (MA), one shared policy flies 10 aircraft that have to avoid each other.

The score is unsafe time per flight: seconds of intrusion plus seconds inside a
restricted area plus seconds outside the sector (I call the sum ALL3). I also
report the share of clean flights, which reach the goal with no violation at
all. Every flight is limited to 3000 s, and a flight that runs out of time
counts as a miss.

Plain RL does badly here, and the reason isn't the learning. I solved the
reachability problem offline for the 1000 test scenarios: in 17% of
them no heading within 45° of the goal bearing gets around the obstacles, and
those scenarios held 76% of the best goal-anchored policy's restricted-area
time. With the usual action (a heading offset from the goal), no amount of
reward tuning fixes that. Most of the method follows from this observation.

## Method

**Route-anchored actions.** A visibility-graph planner computes a route around
the restricted areas, with 2.5 NM clearance. The action is a heading offset of
up to 45° from the bearing to the next waypoint of that route, plus a target
speed between 200 and 317 kt. Doing nothing now means following a clear path
instead of flying straight into an obstacle. When no clear route fits the time
limit, the planner accepts a longer one, and failing that the one that spends
the least distance inside obstacles. Code: `solution/actions.py`,
`solution/route.py`.

**Manoeuvre probe.** Before every decision the probe takes 27 candidate
commands (9 heading offsets times 3 speeds), flies each one 240 s ahead with
BlueSky's own turn and speed dynamics against where the other traffic is going,
and reports for each candidate the closest approach, the time to and seconds of
loss of separation, of restricted-area time and of sector exit. The policy
reads these as an input. Nothing is masked or overridden, so the policy still
makes the decision and can learn when a predicted conflict matters. Code:
`solution/probe.py`.

**Lateral offset.** In MA, routes around the same obstacle share its corners,
and that's where most of the remaining intrusions happened: head-on meetings
at an obstacle corner. So every route is flown a few miles to the right of the
shared path, the way oceanic controllers use strategic lateral offsets, and
opposite directions end up in separate lanes. The shift adapts per corner when
the gap between obstacles is narrow, and it never cuts into the 2.5 NM
clearance. Code: `solution/route.py`.

**Observation and policy.** Other aircraft, obstacles and probe candidates are
each treated as a set. Every item goes through a small shared network and
attention pools the results, so the order of the slots doesn't matter and the
same weights work for 10 intruders or 9 neighbours (`solution/encoder.py`). The
features include the closest point of approach to each aircraft, also along
both aircraft's planned routes, the exact obstacle polygons with time until
entry, the margin to the sector edge, route progress and the time left. In MA
each aircraft also sees what its neighbours are commanding
(`solution/observations.py`). The policy is trained with PPO from
Stable-Baselines3, and in MA every aircraft runs the same network on its own
view.

**Reward and training.** The reward pays for progress and charges for getting
close to traffic, obstacles or the sector edge before anything is violated,
with a steep barrier just outside 5 NM, a one-off charge whenever a violation
starts and a penalty for running out of time (`solution/shaping.py`). It's only
a training signal: the scored metrics come from the environment's own scoring
code, which I didn't modify. Scenarios the policy flew badly are replayed more often
(`solution/replay.py`). Training runs in stages, each continuing from the last:
60M steps for SA and 80M for MA in total.

## How I evaluated

The test set is a fixed stream: seed 42, first 1000 episodes. I never used
it to choose anything. Every comparison and every model choice was made on a
separate validation stream (seed 7777, 1000 SA or 300 MA episodes), with a rule
fixed in advance: the lowest unsafe time wins, anything within two standard
errors of it is a tie, and ties go to the higher share of clean flights. Only
the chosen models ran on seed 42. Since every model flies the same scenarios,
differences are paired per episode, and I report them as mean ± standard error.

This mattered. Three training seeds of the same SA configuration ended the
first stage between 51.9 and 63.8 s of ALL3, a wider spread than most of the
tweaks I was testing, so a single run proves little. The trainers also refuse
any seed that would put a rollout worker on seed 42.

## Results

### Test set (seed 42, 1000 episodes)

| Setting | Policy | Intrusion [s] | Restricted [s] | Outside [s] | ALL3 [s] | Goal | Clean | Flight time [s] |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SA | do nothing | 96.0 | 130.0 | 0.0 | 226.0 | 100% | 9.9% | 852 |
| SA | planned route | 135.5 | 2.4 | 0.0 | 137.9 | 100% | 21.7% | 1025 |
| SA | planned route + MVP | 48.8 | 9.3 | 0.8 | 59.0 | 100% | 41.5% | 1066 |
| SA | **mine** | 12.4 | 1.8 | 0.1 | 14.3 | 100% | 76.8% | 1153 |
| MA | do nothing | 64.8 | 121.7 | 0.0 | 186.4 | 100% | 17.9% | 848 |
| MA | planned route | 131.5 | 2.5 | 0.0 | 134.0 | 100% | 25.3% | 1050 |
| MA | planned route + MVP | 0.1 | 6.6 | 2.3 | 9.0 | 99.97% | 92.2% | 1071 |
| MA | **mine** | 2.9 | 2.1 | 0.0 | 5.0 | 100% | 91.5% | 1066 |

Seconds per flight (per aircraft in MA, 10 000 aircraft). "Do nothing" flies
straight at the goal. "Planned route" is my policy's zero action: it follows
the route around the restricted areas at nominal speed (in MA with the lateral
offset). "Planned route + MVP" adds BlueSky's conflict resolution on top,
tuned on the validation stream (see below).

The planned route on its own removes almost all restricted-area time, but the
intrusion time goes up, because routes around the same obstacle share its
corners. MVP fixes much of that in SA, but its manoeuvres push the aircraft
into the restricted areas, which it doesn't know about. My policy has
44.7 ± 4.0 s less unsafe time than MVP in SA and 4.0 ± 0.8 s less in MA. In MA,
where both aircraft of a pair resolve, MVP is better at separation alone
(0.1 s of intrusion against 2.9 s), but it spends more time in restricted
areas and outside the sector, and 3 of its 10 000 aircraft miss the goal. The
clean shares there are a tie (92.2% against 91.5%, a difference of
0.6 ± 0.4 points).

The price is a longer flight. The planned route adds 173 s in SA and 202 s in
MA over flying straight, and my policy adds another 128 s in SA and 16 s in MA
to resolve conflicts.

### The MVP baseline (validation, seed 7777)

MVP runs as in BlueSky: state-based conflict detection with a 5 NM protected
zone every second, and for each conflict the velocity change that pushes the
closest point of approach out to f times 5 NM, summed over conflicts. In SA the
intruders don't resolve. In MA both aircraft of a pair do, each with the full
change, which is BlueSky's default. Besides BlueSky's own version, where the
change is added to the current velocity, I tried one where it is added to the
velocity the route commands, so the aircraft keeps following the turns of its
route while it resolves (`solution/mvp.py`).

The grid: both versions, resolution by heading, speed or both, look-ahead 120,
300 or 600 s, and f of 1.01, 1.2 or 1.5. The best settings sat at the shortest
look-ahead, so I extended the heading-and-speed case to look-ahead 30 to 120 s
and f up to 3. That makes 86 settings in SA and 98 in MA, plus the planned
route alone. I took the setting with the lowest unsafe time in each:

| Setting | MVP version | Look-ahead | f | ALL3 [s] | Intrusion [s] | Restricted [s] | Clean |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SA | added to the route velocity | 60 s | 1.5 | 65.3 | 56.4 | 7.8 | 43.6% |
| MA | BlueSky's, added to the current velocity | 60 s | 1.2 | 9.7 | 0.1 | 8.2 | 90.3% |

Look-ahead 30 and 45 s are worse in both settings, so 60 s is not just the edge
of the grid. For a baseline I used the lowest unsafe time rather than my tie
rule: in SA the tie rule would have picked f = 2.5 (73.0 s) for one more clean
flight in 1000, which would have made MVP look worse than it is. In MA both
give the same setting. On the 300 MA validation episodes MVP and my policy
were a tie (9.65 against 8.04 s, 1.6 ± 1.2); the 1000 test episodes separate
them.

### What each part adds (validation, seed 7777)

All stage-1 rows were trained from scratch with the same budget (15M steps SA,
20M MA). Rows with several training seeds are averaged per episode. "vs" is the
paired difference to the row above.

| SA, 1000 episodes | ALL3 [s] | Restricted [s] | Clean | vs |
| --- | ---: | ---: | ---: | ---: |
| goal-anchored actions (3 seeds) | 68.8 | 45.5 | 42.8% | |
| + route anchor (3 seeds) | 58.8 | 30.5 | 53.5% | -10.0 ± 3.6 |
| + intent features, anchored speed, event costs (2 seeds) | 39.4 | 14.3 | 61.8% | -19.4 ± 2.8 |
| + manoeuvre probe (2 seeds) | 24.3 | 9.1 | 71.4% | -15.1 ± 1.6 |
| final (fallback routing, 60M steps, re-timed traffic) | 15.0 | 1.6 | 77.2% | -9.3 ± 1.3 |

| MA, 300 episodes | ALL3 [s] | Intrusion [s] | Clean | vs |
| --- | ---: | ---: | ---: | ---: |
| goal-anchored actions (older MLP encoder) | 58.2 | 11.4 | 60.3% | |
| + route anchor (2 seeds) | 34.5 | 15.7 | 75.7% | -23.7 ± 3.2 |
| + intent features, anchored speed, event costs (2 seeds) | 26.2 | 8.9 | 82.1% | -8.3 ± 1.8 |
| + manoeuvre probe and shared intent | 15.1 | 3.8 | 86.3% | -11.1 ± 1.5 |
| + lateral offset, switched on at evaluation | 14.8 | 3.3 | 87.8% | -0.3 ± 0.6 |

The probe is the largest single gain in both settings: it cuts SA unsafe time
by 38% and MA by 42% at the same training budget. The route anchor mostly
removes restricted-area time. In MA the early route-only models miss the goal
with 19 of 3000 aircraft, which the fallback routing later fixed.

### The lateral offset, on the trained MA line (1000 episodes)

At stage 1 the offset does nothing, because restricted time still dominates.
Once the policy is good and most of what's left is head-on intrusions at
corners, it's the biggest remaining lever:

| MA, 1000 episodes | ALL3 [s] | Intrusion [s] | Clean | Comparison |
| --- | ---: | ---: | ---: | ---: |
| 60M steps, no offset | 7.09 | 4.36 | 89.5% | |
| same model, offset switched on | 6.13 | 3.51 | 91.1% | -0.96 ± 0.38 vs 60M |
| 20M more steps without the offset | 7.08 | 4.64 | 88.7% | -0.01 ± 0.34 vs 60M |
| 20M more steps with the offset (final) | 5.79 | 3.15 | 91.6% | -1.29 ± 0.36 vs the line above |

More training alone doesn't help, and switching the offset on without
retraining already gives most of the gain. On the planned routes it removes 23%
of pairwise conflicts and 30% of head-on ones, at the cost of 6% longer routes
(`results/analysis/route_conflicts.py`). On the test set it cut MA
intrusion time by 31%.

### How accurate is the probe

I put a single-agent episode in 200 different states, flew all 27 candidates
in BlueSky for 240 s and compared them with the prediction (5400 flights,
`results/analysis/probe_accuracy.py`).

| | Median | p90 | Max |
| --- | ---: | ---: | ---: |
| ownship position error [NM] | 0.004 | 0.08 | 0.20 |
| closest approach error [NM] | 0.03 | 0.14 | 0.39 |

The probe called loss of separation right in 5383 of 5400 flights (9 false
alarms, 8 missed) and restricted-area entry and sector exit right in all of
them. It costs 22% more compute per step in SA and 39% in MA.

### What didn't help

- Deciding every 5 s instead of every 10 s: SA +0.13 ± 0.37, MA -0.77 ± 1.02, both ties.
- Shared intent on its own in MA, without the probe: 32.2 against 26.2, clearly worse. On top of the probe it adds nothing measurable (15.1 against 15.3 without it).
- The lateral offset in SA, where there's only one controlled aircraft: +2.1 ± 1.2, worse.
- Re-timing training traffic so intruders meet the aircraft: a tie (15.0 against 15.3 for the same extra training without it, and -0.14 ± 0.71 on the test set). I kept it because the selection rule said so.
- Tripling the intrusion penalty, and more SA training past 45M steps: ties.

## Limitations

The SA intrusion time (12.4 s) is still well above what's physically
unavoidable. Some intruders spawn so close that about 4.6 s per flight can't
be avoided even with perfect foresight. Everything is horizontal: no altitude
changes. The traffic is simulated, the planner assumes the restricted areas
are known and fixed, and the probe assumes the other aircraft keep their
current plan, which is true for the scripted SA intruders but only
approximately true in MA. I haven't tested on real traffic data.

## Reproducing

You need Python 3.12. A CPU is enough for evaluation.

```bash
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cd bluesky-gym
python -m solution.selftest      # a few minutes, ends with "ALL CHECKS PASSED"
```

Run everything from `bluesky-gym/` so the `bluesky_gym`, `bluesky_zoo`, `core`
and `solution` packages import from the working tree.

Test set. `solution/evaluate.py` runs the environment's evaluation harness
(`scripts/evaluate_policy.py`) and only swaps in the two functions it marks
for editing, so seeding, the episode loop and the metrics are the harness as
shipped:

```bash
python -m solution.evaluate --env sa --episodes 1000 --model ../models/sa/ppo_sa --out sa.csv
python -m solution.evaluate --env ma --episodes 1000 --model ../models/ma/ppo_ma --out ma.csv
```

Ablation tables and probe accuracy, from the validation files in `results/`:

```bash
python ../results/analysis/ablation_table.py
python ../results/analysis/probe_accuracy.py --states 200 --workers 8
python -m solution.validate --kind ma --episodes 1000 --workers 8 --out offset.json \
    ma_2531101 off3=ma_2531101+route_lateral_offset_nm=3 ma_2535702 ma_2539972
```

The baselines on the test set. With seed 42, `solution/validate.py` flies
the same episodes as the harness (run on the final models it gives exactly
14.31 and 5.02 s again), so these rows pair with the ones above:

```bash
python -m solution.validate --kind sa --episodes 1000 --eval-seed 42 --out sa_base.json \
    route=../models/sa/ppo_sa.zip+policy=zero+probe=false \
    mvp=../models/sa/ppo_sa.zip+policy=zero+probe=false+mvp_base=route+mvp_rmethh=BOTH+mvp_dtlook=60+mvp_rfach=1.5
python -m solution.validate --kind ma --episodes 1000 --eval-seed 42 --out ma_base.json \
    route=../models/ma/ppo_ma.zip+policy=zero+probe=false+share_intent=false \
    mvp=../models/ma/ppo_ma.zip+policy=zero+probe=false+share_intent=false+mvp_base=current+mvp_rmethh=BOTH+mvp_dtlook=60+mvp_rfach=1.2
python -m solution.validate --summarize ../results/mvp_grid/val_sa_*/val.json   # the whole SA grid
```

`mvp_base` is `current` (BlueSky's version) or `route`, `mvp_rmethh` is `HDG`,
`SPD` or `BOTH`, `mvp_dtlook` the look-ahead in seconds and `mvp_rfach` the
factor f. The planned route and MVP don't use the trained network; the model
file only supplies the environment settings.

Only the final models are in git. The validation command for the offset needs
the models in `results/ablation/`, which I can share on request.

I trained on a PBS cluster, in stages, with `python -m solution.train_sa` and
`python -m solution.train_ma` (try `--help`). For every stage,
`results/training/` has the settings (`*_meta.json`) and the training log with
the step count, and `results/README.md` lists all the runs.

## Repository layout

```
bluesky-gym/                the parts of TU Delft's BlueSky-Gym I use (MIT licence), plus:
  solution/
    envs.py                 the sector envs with my observation, action and reward
    observations.py         intruder, obstacle, sector and route features
    probe.py                manoeuvre probe and MA shared intent
    actions.py, route.py    route-anchored action, route planner, lateral offset
    shaping.py              training reward
    encoder.py              attention set encoder
    replay.py, traffic.py   scenario replay and re-timed training traffic
    training.py             shared PPO setup for train_sa.py and train_ma.py
    evaluate.py             test-set protocol through the environment's harness
    validate.py             paired comparison on a validation stream
    mvp.py                  BlueSky's MVP conflict resolution as a baseline
    record.py, pick_video_seeds.py   videos
    selftest.py             quick checks, worth running first
models/                     the two final models and their settings
results/
  test/                     seed-42 runs: final models, doing nothing, planned route and MVP
  validation/               every seed-7777 comparison used above
  mvp_grid/                 the MVP settings grid on the validation stream
  ablation/                 settings and logs of the older models in the ablation
  training/                 logs and settings of every training stage
  analysis/                 ablation table, probe accuracy, route conflicts, paper figures
  videos/                   five scenarios per setting
```

## Acknowledgements

The environment is a trimmed copy of BlueSky-Gym by TU Delft (MIT licence,
see `bluesky-gym/LICENSE`), which runs on the BlueSky simulator. If you use
this work, please also cite it:

```bibtex
@misc{bluesky-gym,
  author = {Groot, DJ and Leto, G and Vlaskin, A and Moec, A and Ellerbroek, J},
  title = {BlueSky-Gym: Reinforcement Learning Environments for Air Traffic Applications},
  year = {2024},
  journal = {SESAR Innovation Days 2024},
}
```
