_Written in a session scratch directory on 2026-12-07/08 and moved here on 2026-12-08. File paths that point to files kept in this folder were rewritten to their repository paths (see README.md, "Where the files came from"). Paths that were not rewritten point into that scratch directory: the files or folders they name were not kept, or were split up (README.md lists what was left out)._

# Hold under the complete added-mass model: measured limits (m1)

All paths below are in `/tmp/claude-0/s/614504503704/scratchpad/marine_nb/hold_full/m1/` unless written in full.
The run was interrupted at about 21:44 by a container restart and resumed at 21:45. Results from before the restart
were checked, and are reused where they still stand. Nothing confirmed before the restart was re-run.

## 0. Answer

Under the complete model (S7 fins, scaled gains), the swimmer holds only at deficits far below the 0.5% central
literature value.

A limit here must hold on all 8 fresh starts for 120 s at both 4 ms and 1 ms. On that test:
- the largest limit found is **A4 LOITER at 0.1%**, which is also held within 0.25 m there. A4 LOITER also passes at
  0.03%, run with a controller searched at 0.02%;
- **A4 IN PLACE has no confirmed deficit** on the grid, from 0.02% to 0.2%;
- **A4-latched has none either**, down to 0.02%.

At 4 ms alone, A4 holds in place at 0.1% and A4-latched holds in place at 0.02–0.03%. Neither survives at 1 ms.

| Design | Definition | Largest deficit held 8/8 for 120 s at 4 ms | Largest held 8/8 at both 4 ms and 1 ms | All results, 4 ms (1 ms) |
|---|---|---|---|---|
| A4 (amplitudes every 0.1 s) | IN PLACE (0.5 m, drift ≤ 2 m) | 0.1% | **none** | 0.02%: 5/8 (5/8) · 0.03%*: 7/8 (7/8) · 0.05%: 7/8 · **0.1%: 8/8 (7/8)** · 0.2%: 4/8 (loiter-searched controller; 1/8 at 1 ms) |
| A4 | LOITER (0.5 m, drift ≤ 5 m) | 0.1% | **0.1%** | 0.02%: 8/8 (7/8) · 0.03%*: **8/8 (8/8)** · 0.05%: 7/8 · **0.1%: 8/8 (8/8)** · 0.2%: 5/8 (1/8) |
| A4 | held at 0.25 m, no drift bound | 0.1% | **0.1%** | 0.02%: 8/8 (6/8) · 0.03%*: 7/8 (7/8) · 0.05%: 7/8 · **0.1%: 8/8 (8/8)** · 0.2%: 5/8 (1/8) |
| A4-latched (amplitudes change only every 2 s) | IN PLACE | 0.03%* | **none** | 0.02%: 8/8 (0/8) · 0.03%*: 8/8 (0/8) · 0.05%: 3/8 (0/8) · 0.1%: 0/8 |
| A4-latched | LOITER | 0.03%* | **none** | 0.02%: 8/8 (0/8) · 0.03%*: 8/8 (0/8) · 0.05%: 4/8 (0/8) · 0.1%: 0/8 |

\* 0.03% was not searched. It was run with the controller searched at 0.02%.

How to read this:
- 0.1% of the swimmer's 2842 kg weight is 27.9 N.
- The reconcile probe's best welded-body lift under the complete model was +40.5 N, or 0.15%
  (`docs/investigations/swimmer_hold_2026_12/validation/reconcile/out/r5_probe_all.json`). The A4 loiter limit falls between 0.1% (held) and 0.2% (5/8, and 1/8 at
  1 ms), which agrees with it.
- In today's model the prior study held A4 in place up to 0.75% for 120 s (docs/investigations/swimmer_hold_2026_12/PRIOR_STUDY.md §1). The complete model removes
  most of that margin, as docs/investigations/swimmer_hold_2026_12/PRIOR_STUDY.md §5 expected.
- 1 ms matters, for both designs:
  - The free A4 controller at 0.1% keeps its depth at 1 ms (worst |dz| 0.112 m against 0.103 m at 4 ms). Its slow
    horizontal wander is not converged: on one start the drift is 2.85 m at 1 ms against 1.08 m at 4 ms.
  - The free A4 loiter controller at 0.2% collapses at 1 ms: 5/8 becomes 1/8, and the worst sink grows from 2.26 m to
    3.44 m.
  - The latched controllers lose lift at 1 ms on every start. The 0.02% controller sinks 0.14–0.26 m in 120 s at 4 ms
    and 0.44–0.65 m at 1 ms, so it leaves the 0.5 m band.
  - So a hold that is marginal at 4 ms is not one at 1 ms. The reconcile check said latched actions converge at 4 ms
    (0.03–0.04 m differences with random latched amplitudes). That does not hold for these controllers, which keep
    near-full amplitude for 120 s and sit at the force limit in 36% of physics steps.
- The results are not monotone in the deficit. For example, A4 loiter holds 8/8 at 0.02%, 0.03% and 0.1% at 4 ms,
  but 7/8 at 0.05%. Each controller is tuned to one deficit, and the 0.05% searches (two of them, 40 s and 60 s) did
  not find one that survives all 8 starts. So the 7/8 results are probably limited by the search budget, not by the physics.
- Every limit is a lower bound from small search budgets (5–12 CMA-ES generations, 2–3 search starts). Section 5
  lists what was dropped.

## 1. Setup (what was run)

- **Physics.**
  - Every physics step calls `full_am.step`: the complete added-mass model, implementation B, from
    `docs/investigations/swimmer_hold_2026_12/full_am.py`.
  - The model is `full_am.make(delta, "S7", "scaled", True)`:
    - S7 fins: both blades' `fluid_coefs` = [0.5, 0.25, 0.5, 1.0, 0.0];
    - servo gains scaled by the hinge-inertia ratio: flap kp 26800, kv 1133; pitch kp 5560, kv 262;
    - a 4 ms step.
  - The deficit δ is applied as gravcomp = 1 − δ on every gravity-compensated body.
  - The 1 ms rechecks build the same model with timestep 0.001 (`full_am._impl.make(..., timestep=0.001)`).
  - Harness: `docs/investigations/swimmer_hold_2026_12/search/mh.py`, adapted from copies of jh.py and docs/investigations/swimmer_hold_2026_12/hold_core.py in `orig/`; the prior study's files are untouched.
- **Decisions.** One decision every 0.1 s, held for 25 × 4 ms physics steps (100 × 1 ms at 1 ms).
- **Controllers.**
  - Each is study B's phase-scheduled linear state feedback (`hold_core.Policy`, 40 parameters for A4).
  - **They read the full simulator state:**
    - depth error and vertical velocity of the mantle-subtree centre of mass;
    - pitch and pitch rate;
    - roll and roll rate;
    - forward position from spawn along the current heading, and forward speed;
    - the stroke phase.
  - None of them is a PPO policy.
  - A4: four signed amplitudes, one per fin actuator. Each amplitude a scales that actuator's term of the published
    stroke by 1.25·a and is re-chosen every 0.1 s.
  - A4-latched: the same policy, evaluated only at stroke boundaries (every 2 s, phase 0). Its four amplitudes are held
    for the whole stroke, so within a stroke the shape is the published one. The sin-phase parameters are inactive and
    are not searched.
- **Search.**
  - CMA-ES, run by `docs/investigations/swimmer_hold_2026_12/search/searchf.py` and `docs/investigations/swimmer_hold_2026_12/search/chain.py`, which are adapted copies of study B's `search.py` and `docs/investigations/swimmer_hold_2026_12/cma_es.py`.
  - Search starts are study B's seeds 101–103 (yaw 0), disjoint from the confirmation starts.
  - Episodes are 40 s (first run) or 60 s ("robust" re-searches, 3 starts).
  - The score is study B's, plus a drift penalty of 10 points per metre beyond 1.5 m (in place) or 4 m (loiter).
  - Warm starts: the chain's controller at the neighbouring deficit; study B's S7 A4 controller at the same deficit,
    where one exists (0.1%, 0.2%); the controllers named in each run's script; and the zero policy. The best of
    these seeds CMA-ES. Each search's log (`s_<tag>_d<δ>.log`) lists the warm starts with their scores.
- **Confirmation.**
  - 120 s on the 8 fresh starts: jh `fresh_start` seeds 7001–7008, with roll and pitch U(±3°), yaw U(±180°), hinges
    U(±0.04 rad), and small velocities.
  - Metrics are sampled after every decision.
  - Held at b: the mantle-subtree CoM stays within b m of its spawn depth and tilt stays ≤ 15° for the whole episode.
  - IN PLACE: held at 0.5 m, with horizontal CoM drift never above 2 m.
  - LOITER: held at 0.5 m, with drift never above 5 m.
- **Force limit share.** The share of physics steps in which any of the four fin actuators is at its 1800 N·m limit.
- **Chatter.** The mean |Δa| between successive decisions.

## 2. The statue (zero action) at every grid deficit

- Zero action: all four fin servos are commanded to 0 rad.
- Each row is 120 s on the 8 fresh starts at 4 ms. Ranges are min .. max over the 8 starts.
- Sign conventions: dz negative is down; pitch negative is the body x axis (the heading axis) pointing down.
- Sources:
  - `docs/investigations/swimmer_hold_2026_12/results/m1_statue.jsonl` and `docs/investigations/swimmer_hold_2026_12/results/m1_statue.out`: 0% and 0.05–1.0%, run before the restart and checked here;
  - `docs/investigations/swimmer_hold_2026_12/results/m1_confirm_after_L.jsonl` and `docs/investigations/swimmer_hold_2026_12/results/m1_check_after_L.out`: 0.02% and 0.03%, new;
  - both are summarised by `statue_table.py` into `docs/investigations/swimmer_hold_2026_12/results/m1_statue_summary2.json`.

| deficit | dz at 40 s (m) | dz at 120 s (m) | first leaves the 0.5 m band (s) | pitch at 120 s (deg) | sink rate, last 20 s (m/s) | worst tilt (deg) | drift max (m) | held .25/.5/1.0 |
|---|---|---|---|---|---|---|---|---|
| 0.00% | -0.15 .. +0.17 | -0.34 .. +0.37 | 120.0 .. 120.0 | -5.4 .. +7.9 | -0.0019 .. +0.0021 | 10.1 | 0.58 | 4/8/8 |
| 0.02% | -0.74 .. -0.48 | -3.25 .. -2.94 | 30.9 .. 40.9 | -25.3 .. -18.6 | -0.0338 .. -0.0282 | 25.3 | 1.01 | 0/0/0 |
| 0.03% | -0.99 .. -0.74 | -4.01 .. -3.78 | 25.8 .. 32.4 | -29.5 .. -24.5 | -0.0373 .. -0.0331 | 29.5 | 1.32 | 0/0/0 |
| 0.05% | -1.41 .. -1.20 | -5.16 .. -4.94 | 20.4 .. 24.4 | -35.3 .. -31.7 | -0.0435 .. -0.0424 | 35.3 | 1.84 | 0/0/0 |
| 0.10% | -2.24 .. -2.08 | -7.34 .. -7.11 | 14.7 .. 16.8 | -44.4 .. -42.2 | -0.0627 .. -0.0620 | 44.4 | 2.81 | 0/0/0 |
| 0.20% | -3.38 .. -3.21 | -10.57 .. -10.33 | 10.6 .. 11.6 | -54.5 .. -53.3 | -0.0931 .. -0.0924 | 54.5 | 4.20 | 0/0/0 |
| 0.30% | -4.20 .. -3.97 | -13.14 .. -12.90 | 8.7 .. 9.4 | -60.3 .. -59.5 | -0.1174 .. -0.1170 | 60.3 | 5.16 | 0/0/0 |
| 0.50% | -5.43 .. -5.18 | -17.34 .. -17.10 | 6.8 .. 7.2 | -67.1 .. -66.6 | -0.1565 .. -0.1562 | 67.1 | 6.43 | 0/0/0 |
| 0.75% | -6.66 .. -6.42 | -21.64 .. -21.40 | 5.6 .. 5.9 | -71.7 .. -71.5 | -0.1962 .. -0.1959 | 71.7 | 7.48 | 0/0/0 |
| 1.00% | -7.72 .. -7.48 | -25.34 .. -25.10 | 4.9 .. 5.1 | -74.7 .. -74.5 | -0.2302 .. -0.2300 | 74.7 | 8.24 | 0/0/0 |

- At δ = 0 the statue stays within 0.37 m, because it is exactly weightless.
- At every positive deficit it sinks nose-down:
  - it leaves the 0.5 m band after 20–41 s at 0.02–0.05%, and after 5 s at 1%;
  - at 120 s it is still sinking at 3–23 cm/s.
- So holding is a real control task at every grid deficit, including 0.02%.
- The pre-restart finding stands: at 0.05% the statue sinks 4.9–5.2 m in 120 s and first leaves the band at 20.4 s.

## 3. Every confirmation run (120 s, 8 fresh starts)

- Each row is one controller confirmed at one deficit and one timestep.
- Built by `table2.py` → `docs/investigations/swimmer_hold_2026_12/results/m1_cells2.json` → `mdtable.py`. Raw episode lines are in `docs/investigations/swimmer_hold_2026_12/results/m1_confirm_*.jsonl`.
- Labels with `@` are controllers tested at a deficit other than the one they were searched for. Those tests are
  extra information, not searches.
- Labels ending `_1ms` are 1 ms rechecks.
- "first exit 0.5 m" counts only the depth and tilt criteria, not drift.

| run (label) | controller | deficit | dt | held .25/.5/1.0 | in place | loiter | worst abs dz (m) | worst tilt (deg) | drift max (m) | mean abs a | steps at force limit, mean (max) | first exit 0.5 m (s) | chatter | dz at 120 s (m) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A4L_inplace | docs/investigations/swimmer_hold_2026_12/controllers/s_A4L_inplace_d0.0002.json | 0.02% | 4 ms | 6/8/8 | 8/8 | 8/8 | 0.320 | 14.7 | 1.47 | 0.96 | 36.7% (36.9%) | 120.0 | 0.04 | -0.26 .. -0.14 |
| A4L_inplace | docs/investigations/swimmer_hold_2026_12/controllers/s_A4L_inplace_d0.0005.json | 0.05% | 4 ms | 0/4/8 | 3/8 | 4/8 | 0.547 | 14.6 | 3.53 | 0.92 | 36.6% (37.0%) | 108.7 | 0.03 | -0.49 .. -0.41 |
| A4L_inplace | docs/investigations/swimmer_hold_2026_12/controllers/s_A4L_inplace_d0.001.json | 0.10% | 4 ms | 0/0/0 | 0/8 | 0/8 | 1.479 | 11.2 | 2.87 | 0.95 | 35.5% (36.9%) | 38.3 | 0.02 | -1.43 .. -1.28 |
| A4L_inplace@0.02 | docs/investigations/swimmer_hold_2026_12/controllers/s_A4L_inplace_d0.0005.json | 0.02% | 4 ms | 7/7/7 | 7/8 | 7/8 | 0.257 | 15.1 | 1.61 | 0.94 | 36.4% (36.7%) | 117.7 | 0.04 | -0.18 .. -0.10 |
| A4L_inplace@0.03 | docs/investigations/swimmer_hold_2026_12/controllers/s_A4L_inplace_d0.0002.json | 0.03% | 4 ms | 0/8/8 | 8/8 | 8/8 | 0.403 | 14.8 | 1.12 | 0.95 | 36.7% (36.9%) | 120.0 | 0.04 | -0.35 .. -0.26 |
| A4L_inplace@0.03_1ms | docs/investigations/swimmer_hold_2026_12/controllers/s_A4L_inplace_d0.0002.json | 0.03% | 1 ms | 0/0/8 | 0/8 | 0/8 | 0.802 | 9.9 | 5.16 | 0.93 | 36.2% (36.6%) | 62.6 | 0.04 | -0.75 .. -0.57 |
| A4L_inplace_1ms | docs/investigations/swimmer_hold_2026_12/controllers/s_A4L_inplace_d0.0002.json | 0.02% | 1 ms | 0/0/8 | 0/8 | 0/8 | 0.696 | 9.7 | 2.96 | 0.93 | 36.2% (36.4%) | 76.7 | 0.04 | -0.65 .. -0.44 |
| A4L_inplace_1ms | docs/investigations/swimmer_hold_2026_12/controllers/s_A4L_inplace_d0.0005.json | 0.05% | 1 ms | 0/0/7 | 0/8 | 0/8 | 1.061 | 9.7 | 9.47 | 0.91 | 35.6% (37.0%) | 52.6 | 0.02 | -1.00 .. -0.46 |
| A4_inplace | docs/investigations/swimmer_hold_2026_12/controllers/s_A4_inplace_d0.0005.json | 0.05% | 4 ms | 7/7/8 | 6/8 | 7/8 | 0.546 | 10.1 | 2.76 | 0.79 | 95.1% (98.6%) | 77.6 | 1.08 | -0.46 .. -0.02 |
| A4_inplace | docs/investigations/swimmer_hold_2026_12/controllers/s_A4_inplace_d0.001.json | 0.10% | 4 ms | 5/5/5 | 3/8 | 5/8 | 1.178 | 31.3 | 3.13 | 0.82 | 96.8% (98.0%) | 29.2 | 0.96 | -1.18 .. +0.07 |
| A4_inplace | docs/investigations/swimmer_hold_2026_12/controllers/s_A4_inplace_d0.002.json | 0.20% | 4 ms | 0/2/2 | 2/8 | 2/8 | 1.717 | 49.8 | 3.49 | 0.92 | 92.0% (98.5%) | 41.8 | 0.81 | -1.67 .. -0.24 |
| A4_inplace_r | docs/investigations/swimmer_hold_2026_12/controllers/s_A4_inplace_r_d0.0002.json | 0.02% | 4 ms | 8/8/8 | 5/8 | 8/8 | 0.205 | 11.0 | 2.81 | 0.88 | 99.1% (99.3%) | 120.0 | 1.39 | -0.06 .. +0.06 |
| A4_inplace_r | docs/investigations/swimmer_hold_2026_12/controllers/s_A4_inplace_r_d0.0005.json | 0.05% | 4 ms | 7/7/8 | 7/8 | 7/8 | 0.702 | 11.9 | 5.11 | 0.79 | 94.0% (97.2%) | 77.7 | 1.02 | -0.70 .. +0.03 |
| A4_inplace_r | docs/investigations/swimmer_hold_2026_12/controllers/s_A4_inplace_r_d0.001.json | 0.10% | 4 ms | 8/8/8 | 8/8 | 8/8 | 0.103 | 13.4 | 1.60 | 0.88 | 97.9% (98.3%) | 120.0 | 1.03 | +0.00 .. +0.05 |
| A4_inplace_r@0.03 | docs/investigations/swimmer_hold_2026_12/controllers/s_A4_inplace_r_d0.0002.json | 0.03% | 4 ms | 7/8/8 | 7/8 | 8/8 | 0.281 | 11.6 | 2.03 | 0.88 | 99.1% (99.4%) | 120.0 | 1.37 | -0.16 .. -0.00 |
| A4_inplace_r@0.03_1ms | docs/investigations/swimmer_hold_2026_12/controllers/s_A4_inplace_r_d0.0002.json | 0.03% | 1 ms | 7/8/8 | 7/8 | 8/8 | 0.272 | 13.8 | 2.44 | 0.88 | 99.0% (99.4%) | 120.0 | 1.37 | -0.14 .. +0.03 |
| A4_inplace_r@low | docs/investigations/swimmer_hold_2026_12/controllers/s_A4_inplace_r_d0.001.json | 0.02% | 4 ms | 0/0/0 | 0/8 | 0/8 | 2.925 | 27.3 | 15.48 | 0.92 | 94.3% (95.2%) | 62.0 | 0.72 | +0.57 .. +2.92 |
| A4_inplace_r@low | docs/investigations/swimmer_hold_2026_12/controllers/s_A4_inplace_r_d0.001.json | 0.03% | 4 ms | 0/0/1 | 0/8 | 0/8 | 2.615 | 24.5 | 14.00 | 0.92 | 95.1% (95.7%) | 60.9 | 0.72 | +0.50 .. +2.62 |
| A4_inplace_r@low | docs/investigations/swimmer_hold_2026_12/controllers/s_A4_inplace_r_d0.001.json | 0.05% | 4 ms | 4/8/8 | 1/8 | 6/8 | 0.431 | 12.7 | 5.44 | 0.88 | 96.2% (97.3%) | 120.0 | 0.89 | -0.04 .. +0.43 |
| A4_inplace_r_1ms | docs/investigations/swimmer_hold_2026_12/controllers/s_A4_inplace_r_d0.0002.json | 0.02% | 1 ms | 6/7/7 | 5/8 | 7/8 | 0.262 | 15.5 | 3.04 | 0.88 | 99.0% (99.3%) | 61.6 | 1.38 | -0.17 .. +0.00 |
| A4_inplace_r_1ms | docs/investigations/swimmer_hold_2026_12/controllers/s_A4_inplace_r_d0.001.json | 0.10% | 1 ms | 8/8/8 | 7/8 | 8/8 | 0.112 | 12.0 | 2.85 | 0.88 | 97.9% (98.4%) | 120.0 | 1.03 | -0.04 .. +0.04 |
| A4_loiter | docs/investigations/swimmer_hold_2026_12/controllers/s_A4_loiter_d0.001.json | 0.10% | 4 ms | 5/5/5 | 3/8 | 5/8 | 1.178 | 31.3 | 3.13 | 0.82 | 96.8% (98.0%) | 29.2 | 0.96 | -1.18 .. +0.07 |
| A4_loiter | docs/investigations/swimmer_hold_2026_12/controllers/s_A4_loiter_d0.002.json | 0.20% | 4 ms | 5/5/5 | 4/8 | 5/8 | 2.260 | 20.8 | 6.41 | 0.90 | 93.2% (99.0%) | 45.2 | 0.85 | -2.26 .. +0.03 |
| A4_loiter_1ms | docs/investigations/swimmer_hold_2026_12/controllers/s_A4_loiter_d0.002.json | 0.20% | 1 ms | 1/1/2 | 1/8 | 1/8 | 3.440 | 24.0 | 7.41 | 0.90 | 89.0% (99.0%) | 34.9 | 0.77 | -3.44 .. -0.08 |
| A4_loiter_r | docs/investigations/swimmer_hold_2026_12/controllers/s_A4_loiter_r_d0.0005.json | 0.05% | 4 ms | 7/7/8 | 7/8 | 7/8 | 0.702 | 11.9 | 5.11 | 0.79 | 94.0% (97.2%) | 77.7 | 1.02 | -0.70 .. +0.03 |

### Per (design, definition, deficit)

Each entry gives the best controller searched for that definition, with in-place controllers counted for loiter too.
Counts are out of 8; the counts in brackets are at 1 ms.

| Design | Definition | Deficit | Controller (how searched) | 4 ms: held .25/.5/1.0 · in place · loiter | 1 ms: same | 120 s verdict |
|---|---|---|---|---|---|---|
| A4 | in place | 0.02% | `s_A4_inplace_r_d0.0002` (in place, 60 s × 3 starts, 6 gen) | 8/8/8 · 5/8 · 8/8 | 6/7/7 · 5/8 · 7/8 | fail (drift) |
| A4 | in place | 0.03% | none; the 0.02% controller | 7/8/8 · 7/8 · 8/8 | 7/8/8 · 7/8 · 8/8 | fail (drift, one start) |
| A4 | in place | 0.05% | `s_A4_inplace_r_d0.0005` (60 s × 3, 6 gen); earlier `s_A4_inplace_d0.0005` (40 s × 2, 12 gen) | 7/7/8 · 7/8 · 7/8; earlier 7/7/8 · 6/8 · 7/8 | not run | fail |
| A4 | in place | 0.1% | `s_A4_inplace_r_d0.001` (60 s × 3, 6 gen) | 8/8/8 · **8/8** · 8/8 | 8/8/8 · **7/8** · 8/8 | holds at 4 ms only |
| A4 | in place | 0.2% | `s_A4_inplace_d0.002` (40 s × 2, 12 gen); the 0.2% loiter controller does better in place | 0/2/2 · 2/8 · 2/8; loiter controller 5/5/5 · 4/8 · 5/8 | loiter controller 1/1/2 · 1/8 · 1/8 | fail |
| A4 | loiter | 0.02% | the in-place 0.02% controller | 8/8/8 · 5/8 · **8/8** | 6/7/7 · 5/8 · **7/8** | holds at 4 ms only |
| A4 | loiter | 0.03% | none; the 0.02% controller | **8/8** | **8/8** | **holds** (controller from 0.02%) |
| A4 | loiter | 0.05% | `s_A4_loiter_r_d0.0005` (loiter, 60 s × 3, 5 gen) = the robust in-place 0.05% controller | 7/7/8 · 7/8 · 7/8 | not run | fail |
| A4 | loiter | 0.1% | the robust in-place 0.1% controller | 8/8/8 · 8/8 · **8/8** | 8/8/8 · 7/8 · **8/8** | **holds** |
| A4 | loiter | 0.2% | `s_A4_loiter_d0.002` (loiter, 40 s × 2, 10 gen) | 5/5/5 · 4/8 · 5/8 | 1/1/2 · 1/8 · 1/8 | fail |
| A4-latched | in place | 0.02% | `s_A4L_inplace_d0.0002` (latched in place, 60 s × 2, 6 gen) | 6/8/8 · **8/8** · 8/8 | 0/0/8 · **0/8** · 0/8 | holds at 4 ms only |
| A4-latched | in place | 0.03% | none; the 0.02% controller | 0/8/8 · **8/8** · 8/8 | 0/0/8 · **0/8** · 0/8 | holds at 4 ms only |
| A4-latched | in place | 0.05% | `s_A4L_inplace_d0.0005` (60 s × 2, 8 gen) | 0/4/8 · 3/8 · 4/8 | 0/0/7 · 0/8 · 0/8 | fail |
| A4-latched | in place | 0.1% | `s_A4L_inplace_d0.001` (40 s × 2, 10 gen) | 0/0/0 · 0/8 · 0/8 | not run | fail |
| A4-latched | loiter | 0.02–0.1% | no loiter search; the in-place controllers above | loiter 8/8 (0.02%, 0.03%), 4/8 (0.05%), 0/8 (0.1%) | 0/8 at 0.02%, 0.03%, 0.05% | holds at 4 ms only (0.02–0.03%) |

Worst |dz|, worst tilt, drift max, mean |a|, force-limit share and chatter for each of these runs are in the table
above, matched by controller, deficit and timestep.

### What changed from the interrupted run (checked, not trusted)

- Statue: confirmed as stated (0.05%: sinks 4.9–5.2 m, leaves the band at 20.4 s).
- **A4 in place 0.1%: 3/8 before, now 8/8 at 4 ms.** The 3/8 controller came from a 40 s, 2-start search. A 60 s,
  3-start re-search (`docs/investigations/swimmer_hold_2026_12/controllers/s_A4_inplace_r_d0.001.json`, started before the restart and confirmed just before it) holds
  8/8 in place at 4 ms. At 1 ms it holds 7/8 (above).
- A4 in place 0.05%: 6/8 before; 7/8 after the robust re-search. Not a pass.
- A4 in place 0.2%: 2/8 with its own controller (4/8 with the 0.2% loiter controller), unchanged; it was not re-searched (section 5).
- **A4 loiter 0.1%: 5/8 before, now 8/8 at both timesteps**, with the robust 0.1% controller.
- A4 loiter 0.2%: 5/8, unchanged.
- A4-latched in place 0.1%: 0/8, unchanged.
- "About 98% of physics steps at the force limit": confirmed for the free A4 controllers (92–99%). The latched ones
  are at 36–37%.

## 4. How the controllers hold

Sources: `docs/investigations/swimmer_hold_2026_12/results/m1_wave.json`/`docs/investigations/swimmer_hold_2026_12/results/m1_wave.out` (one 120 s episode, start 7001, 4 ms; phase-binned mean and spread of the commanded
servo angles over t = 20–120 s) and the per-episode statistics in `docs/investigations/swimmer_hold_2026_12/results/m1_cells2.json`.

- **The free A4 controllers do not keep the stroke at all. They chatter at full force.**
  - The amplitude changes sign in 49–59% of decisions.
  - Chatter (mean |Δa|) is 1.0–1.4 per decision for the controllers at 0.02–0.1%, out of a possible 2.
  - A fin actuator is at 1800 N·m in 92–99% of physics steps.
  - The phase-binned mean flap command is near zero in every bin (−0.45 to +0.28 rad), against 0.76 sin φ published.
    Its spread is close to the full ±0.95 rad: from one 0.1 s decision to the next, the flap target jumps between
    nearly +full and −full. The target switches sign about 5 times a second, a 2–3 Hz bang-bang flapping, instead
    of the 0.5 Hz stroke.
  - Feather commands are reversed near the stroke ends: +0.5 to +0.8 rad in phase bins 0–1 and 18–19, against −0.64 to
    −0.67 rad published.
  - Of the command variance, the published waveform shape explains 0–2% (flap) and 5–23% (feather), for the
    controllers at 0.02–0.1%.
  - They do not swim in circles. The net heading change over 120 s is −62 to +65° (0.02%) and −37 to +13° (0.1%)
    at 4 ms. The mean path is 3.7–4.4 m in 120 s, and drift stays within 0.6–3 m: a slow random wander around the
    spawn point. Mean pitch is −0.4 to +1.2°.
  - At 0.02%, 0.03% and 0.1% (1 ms), the in-place failures are drift alone: one to three starts wander past 2 m while
    depth stays within 0.27 m. At 0.05%, one start wanders 5 m and then sinks 0.7 m.
- **The controllers are tuned to one deficit.**
  - The 0.1% controller run at 0.05% rises by up to +0.43 m and drifts up to 5.4 m. Run at 0.02–0.03%, it rises 0.5–2.9 m
    and swims away (paths of 13–14 m, drift of 14–15 m).
  - At those deficits its feather command returns to the published shape (r² 0.85).
  - This matches docs/investigations/swimmer_hold_2026_12/PRIOR_STUDY.md §5's "narrow deficit tolerance" for controllers without an integral term.
- **The latched controllers keep the stroke shape by construction and use the feather amplitude as the control.**
  - Both fins flap at amplitude ≈ 1.0 every stroke: 0.95 rad peak, 1.25× the published 0.76 rad, with zero spread
    across strokes.
  - The feather amplitude switches sign from stroke to stroke. Its phase-binned spread is ±0.75 rad around a mean
    near 0.
  - The animal shuttles back and forth: the path is about 11 m in 120 s, while drift stays within 0.9–1.5 m (0.02%).
    The net heading change is −34 to +38°. Mean pitch is 1.6–6.9° nose-up (8.5–14° at 120 s, close to the 15° tilt
    limit).
  - The force limit is reached in 36–37% of steps.
  - At 4 ms this gives just enough lift at 0.02–0.03%: the controller sinks 0.14–0.26 m (0.02%) and 0.26–0.35 m
    (0.03%) in 120 s and is still sinking slowly. At 1 ms it does not (0.44–0.65 m at 0.02%).

## 5. Dropped, not measured, caveats

Dropped for time, in the order they were dropped:
1. The tight-drift re-search of A4 in place at 0.1% (drift penalty from 1.0 m) was stopped at generation 4. It had not
   improved on its warm start, whose search-start drift was already below 1.0 m, so the penalty could not act.
   Logs: `aborted/s_A4_inplace_t_d0.001.log`.
2. A robust (60 s, 3-start) re-search of A4 at 0.2%, for in place and for loiter, was queued and then replaced by the
   resume priorities (a)–(c).
   - The 0.2% cells come only from the first run's 40 s searches: in place 2/8, loiter 5/8.
   - The two-failure stop rule has not been met above 0.1%. 0.3% was never searched.
   - So the A4 loiter limit could be higher than 0.1% with more search. The welded probe's best pattern gave
     +40.5 N (0.15%), which suggests the margin above 0.1% is small. That is an inference, not a measurement.
3. A4 at 0.03%: not searched. The 0.1% controller was run there (0/8) and so was the 0.02% controller: in place 7/8
   at 4 ms and at 1 ms, loiter 8/8 at both.
4. A4-latched at 0.03%: not searched. Only the 0.02% controller was run there: in place 8/8 at 4 ms, 0/8 at 1 ms.
   No loiter-objective latched search was run; the latched loiter counts come from the in-place controllers.
   A4 loiter at 0.05% was searched (60 s, 3 starts, 5 generations), but the search kept its warm start, the robust
   in-place 0.05% controller (identical parameters), so it is the same 7/8.
5. The proxy comparison (resume item d, original item 5) was not run. The proxy results stay as in docs/investigations/swimmer_hold_2026_12/PRIOR_STUDY.md Table 2e:
   nothing held for 120 s at 0.3–1%.
6. 1 ms rechecks ran only for the controllers that pass at 4 ms, and for the best failing one per design:
   - A4: the 0.1% controller (in place 7/8 and loiter 8/8 at 1 ms), the 0.02% controller at 0.02% and 0.03%, and the
     0.2% loiter controller (1/8 at 1 ms);
   - A4-latched: the 0.05% controller and the 0.02% controller at 0.02% and 0.03% (all 0/8 at 1 ms).
   Not rechecked at 1 ms: the failing 0.05% A4 controllers (7/8 and 6/8 at 4 ms), the 0.2% in-place controller (2/8)
   and the latched 0.1% controller (0/8).
   No search was run at 1 ms. Because the 4 ms and 1 ms results differ, a search at 1 ms (about 4× the cost) is the
   way to settle the A4 in-place and latched limits.

Caveats:
- The added-mass coefficients are Lamb's upper-end values for independent ellipsoids (reconcile caveat). How the
  limits move with them was not measured.
- **The controllers read the full simulator state**, including the forward position from spawn. No PPO policy was
  trained.
- The free A4 holds use the actuators at their force limit almost all the time, with 2–3 Hz bang-bang commands. That is
  the regime in which the complete model is least converged at 4 ms (reconcile problem 1).
- Search budgets are small and the confirmation uses 8 starts, so every limit is a lower bound. A single-start failure
  (7/8) is common, so the in-place cells are marginal, not clear failures.
- Not tested: currents, pushes, episodes longer than 120 s, the shipped fins, shipped gains, and A8 or other designs.
- All of this is MuJoCo's ellipsoid fluid model plus the added-mass correction. None of it describes the extinct
  animal.

## 6. Files

- Harness and scripts:
  - `docs/investigations/swimmer_hold_2026_12/search/mh.py` (plant, starts, controllers, episode, metrics);
  - `docs/investigations/swimmer_hold_2026_12/search/searchf.py` (CMA-ES search; `--drift-free` added after the restart);
  - `docs/investigations/swimmer_hold_2026_12/search/chain.py` (search → 120 s confirmation → optional 1 ms recheck);
  - `run.py` (runs cell files);
  - `table2.py`, `mdtable.py`, `statue_table.py` (tables);
  - `docs/investigations/swimmer_hold_2026_12/search/wave.py` (waveforms);
  - `run_slot*.sh` (exactly what ran, with comments; R1–R14 are the resumed run);
  - `orig/` (untouched copies of the prior study's jh.py, docs/investigations/swimmer_hold_2026_12/hold_core.py, search.py, docs/investigations/swimmer_hold_2026_12/cma_es.py, cruise.py and evaluate.py).
- Controllers: `docs/investigations/swimmer_hold_2026_12/controllers/s_<tag>_d<δ>.json`, with search logs `.log` and `.partial.json`.
  - Main ones: `docs/investigations/swimmer_hold_2026_12/controllers/s_A4_inplace_r_d0.001.json` (0.1%), `docs/investigations/swimmer_hold_2026_12/controllers/s_A4_inplace_r_d0.0005.json`, `docs/investigations/swimmer_hold_2026_12/controllers/s_A4_inplace_r_d0.0002.json`,
    `docs/investigations/swimmer_hold_2026_12/controllers/s_A4L_inplace_d0.0002.json`, `docs/investigations/swimmer_hold_2026_12/controllers/s_A4L_inplace_d0.0005.json`.
- Raw episode lines (one JSON per episode): `docs/investigations/swimmer_hold_2026_12/results/m1_confirm_*.jsonl`, `docs/investigations/swimmer_hold_2026_12/results/m1_statue.jsonl`.
- Summaries:
  - `docs/investigations/swimmer_hold_2026_12/results/m1_cells2.json` (every confirmation run);
  - `docs/investigations/swimmer_hold_2026_12/results/m1_statue_summary2.json`;
  - `docs/investigations/swimmer_hold_2026_12/results/m1_chain_*_record.json` and `docs/investigations/swimmer_hold_2026_12/results/m1_chain_*.json` (per-chain summaries; each chain run overwrote its own `chain_<tag>.json`,
    so the earlier ones were copied to `*_record.json` first);
  - `chain_*.out` and `docs/investigations/swimmer_hold_2026_12/results/m1_check_*.out` (console lines).
