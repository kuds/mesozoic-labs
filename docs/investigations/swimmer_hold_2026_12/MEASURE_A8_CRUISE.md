_Written in a session scratch directory on 2026-12-07/08 and moved here on 2026-12-08. File paths that point to files kept in this folder were rewritten to their repository paths (see README.md, "Where the files came from"). Paths that were not rewritten point into that scratch directory: the files or folders they name were not kept, or were split up (README.md lists what was left out)._

# Hold and cruise under the complete added-mass model (m2)

2026-12-07. Repository `/home/user/mesozoic-labs` at `c358118`, read only (nothing edited, committed or pushed).
All files are in `/tmp/claude-0/s/614504503704/scratchpad/marine_nb/hold_full/m2/`.

This run was interrupted at about 21:44 by a container restart and resumed at 21:45. These results come from the
first run: the hold grid and its 120 s confirmations (section 2), the 1 ms re-check of the A8 0.05 % controller
(section 3) and the open-loop top speeds (section 5a). I re-read every one of those numbers from the raw JSON lines,
not from that run's logs. Everything else was run after the restart: sensitivity (section 4), cruise controllers
and their 1 ms re-checks (section 5b) and waveforms (section 6).

## Summary

**Hold at rest (120 s, 8 fresh starts 7001-7008, S7 fins, scaled gains, complete added mass, controllers that read
the full simulator state):**
- **A8 holds in place at 0.05 % and fails at 0.1 %.** At 0.05 %: 8/8 in place, worst |dz| 0.257 m, worst tilt 12.6 deg,
  drift at most 0.89 m. It also holds at 1 ms (8/8), on the 6 hard starts (6/6) and at 0.03 % (8/8). At 0.07 % it
  is 7/8 and at 0.1 % 0/8. With the shipped servo gains it is 4/8.
- **A8 loiter: 0.05 %.** A loiter search at 0.1 % gave 7/8. 0.2 % was not measured.
- **A8L (amplitudes latched at stroke boundaries):** in place fails at both 0.05 % (6/8) and 0.1 % (5/8), on drift
  alone (all 8/8 stay in the 0.5 m band). It **loiters at 0.1 %** (8/8). 0.2 % was not measured.
- In today's model A8 held in place up to 1.0 % (prior study). The complete model cuts that 20-fold. The
  literature's central 0.5 % is 10 times the in-place limit measured here. Only the bottom of its 0-1 % range is
  held.
- **The controllers are bang-bang.**
  - An actuator is at the 1800 N m limit in 62-97 % of physics steps.
  - A8 does not stroke at all in the published sense. Its flaps sit 0.4 rad up, it chatters (the flap target moves
    0.65 rad per 0.1 s decision), and it keeps a reduced feather -cos.
  - A8L flaps a full-amplitude sinusoid every stroke and reverses the feather from stroke to stroke.
  - Neither swims in circles.

**Cruise (straight, 40 s, the same 8 starts, 0.5 m band, 15 deg tilt):**
- The top straight speed of the stroke at amplitude 1 is **0.289 m/s**. The published stroke (a = 0.8) gives
  0.233 m/s.
- At **V = 0.27 m/s** a cruise controller **tracks at 0.1 % and 0.5 %**, at both 4 ms and 1 ms:
  - 0.1 %: speed ratio 0.962-1.032, worst |dz| 0.32 m, tilt 12.9 deg at 1 ms;
  - 0.5 %: speed ratio 0.958-1.027, 0.27 m, 13.9 deg at 1 ms;
  - share of steps at the force limit 0.90-0.95.
- At 0 %, 0.05 % and 0.3 % the best controller from one search misses on one start each:
  - 0 % and 0.05 %: tilt 16.9 deg, or a speed ratio of 0.92-0.93 or 1.06;
  - 0.3 %: one start tilts to 21 deg.
  - A lower speed (0.25 m/s at 0.3 %) did worse (4/8).
- **So a swimmer up to 0.5 % heavier than water can still do its locomote stage at 0.27 m/s under the complete
  model.** Holding still is the binding stage, not cruising.

## 1. Set-up

- **Plant.** `full_am.make(delta, fins="S7", gains="scaled", added_mass=True)` (implementation B, frozen) and
  `full_am.step` for every physics step in place of `mujoco.mj_step`. S7 fins, servo gains scaled by the
  hinge-inertia ratio (flap kp 26800, kv 1133; pitch kp 5560, kv 262), every gravity-compensated body at
  `gravcomp = 1 - delta`. The 1 ms runs use the same frozen implementation with only `opt.timestep` changed.
- **Decisions.** Every 0.1 s, the control target written once and held for 25 physics steps of 4 ms (100 steps of
  1 ms in the 1 ms re-checks), as `jh.py` and study B's `hold_core.episode`.
- **Controllers read the full simulator state.** They are study B's phase-scheduled linear state feedback
  (`hold_core.Policy`, copied unchanged into `prior/`): CoM depth error and vertical velocity, pitch, pitch rate,
  roll, roll rate, forward position and velocity (cruise: relative to a reference moving at V along the spawn
  heading, plus yaw error and yaw rate), each multiplied by 1, sin or cos of the stroke phase.
- **Designs.** A8 = A4 amplitudes (1.25 a times each actuator's term of the published stroke) plus a flap bias and
  a feather bias per fin (0.3 b), all eight free every 0.1 s. A8L ("latched") = A8 with the four amplitudes
  frozen at each stroke boundary (t = 0, 2, 4 ... s, phase 0) for the whole 2 s stroke; the four biases still
  change every 0.1 s.
- **Starts and metrics.** `jh.py`'s `fresh_start` (seeds 7001-7008) and hard starts (8001-8006), copied verbatim
  into `docs/investigations/swimmer_hold_2026_12/search/mcore.py`; metrics sampled at each decision boundary after `mj_forward`: worst |dz| of the mantle subtree
  CoM, worst tilt, horizontal drift (max), mean |action|, share of physics steps with any actuator at its
  1800 N m limit, first exit from the 0.5 m band.
- **Definitions.** Held at b: |dz| <= b and tilt <= 15 deg for the whole episode. In place: held at 0.5 m and drift
  never above 2 m. Loiter: held at 0.5 m and drift never above 5 m. Every hold limit below is a 120 s run on all
  8 fresh starts.
- **Search.** Study B's CMA-ES (`docs/investigations/swimmer_hold_2026_12/cma_es.py`, copied unchanged), study B's score. Hold cells: population 8,
  8 generations, sigma 0.3, 120 s episodes on search starts 7101 and 7102 (not the test starts), episodes cut at
  |dz| > 1 m or tilt > 30 deg; warm starts from the next-lower deficit's controller, study B's S7 controller of the
  same base design at that deficit where one exists, an earlier 30 s-episode search, and zero.
  Cruise cells: section 5b.

## 2. Hold: every (design, definition, deficit) cell, 120 s, 8 fresh starts (4 ms, S7, scaled gains)

Source: `docs/investigations/swimmer_hold_2026_12/results/m2_cells.jsonl` (aggregates) and `docs/investigations/swimmer_hold_2026_12/results/m2_confirm.jsonl` (one line per start); controllers in `ctl/`; search
logs in `docs/investigations/swimmer_hold_2026_12/results/m2_runlogs/A8_in.log`, `docs/investigations/swimmer_hold_2026_12/results/m2_runlogs/A8L_in.log`, `docs/investigations/swimmer_hold_2026_12/results/m2_runlogs/A8_lo.log`, `docs/investigations/swimmer_hold_2026_12/results/m2_runlogs/A8L_lo.log`. "At force limit" is the share of
physics steps with any of the four fin actuators at its 1800 N m limit (mean over the 8 starts / worst start).

| cell (controller) | design | searched for | delta % | held .25/.5/1.0 of 8 | in place | loiter | worst abs dz m | worst tilt deg | drift max m | mean abs a | at force limit (mean / max) | 120 s result |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A8_in_d0.001 | A8 | in place | 0.1 | 0/1/2 | 0 | 1 | 3.082 | 22.5 | 3.63 | 0.82 | 0.91 / 0.93 | in place fail, loiter fail |
| A8_in_d0.0005 | A8 | in place | 0.05 | 7/8/8 | **8** | 8 | 0.257 | 12.6 | 0.89 | 0.87 | 0.96 / 0.96 | **in place HELD** (so loiter held) |
| A8_lo_d0.001 | A8 | loiter | 0.1 | 2/7/7 | 0 | 7 | 0.369 | 15.1 | 3.62 | 0.89 | 0.96 / 0.97 | loiter fail (start 7001 tilts 15.1 deg at 81.9 s; its depth stays within 0.23 m) |
| A8L_in_d0.001 | A8L | in place | 0.1 | 6/8/8 | 5 | **8** | 0.268 | 13.9 | 2.24 | 0.89 | 0.62 / 0.64 | in place fail (drift 2.05-2.24 m on 3 starts); **loiter HELD** |
| A8L_in_d0.0005 | A8L | in place | 0.05 | 8/8/8 | 6 | 8 | 0.236 | 11.9 | 2.25 | 0.90 | 0.90 / 0.92 | in place fail (drift 2.11 and 2.25 m); loiter held |
| A8_in_d0.001_T30 | A8 | in place, 30 s search episodes | 0.1 | 0/0/0 | 0 | 0 | 7.216 | 32.6 | 31.24 | 0.93 | 0.41 / 0.56 | fail (an earlier, shorter search; kept as a warm start only) |
| A8L_in_d0.001_T30 | A8L | in place, 30 s search episodes | 0.1 | 0/0/0 | 0 | 0 | 1.576 | 53.3 | 6.15 | 0.86 | 0.85 / 0.94 | fail (same) |

Grid coverage (the rule: start at 0.1 %, go down to 0.05 % if 0.1 % fails, stop going up after two consecutive
failures):
- A8 in place: 0.1 % failed, so 0.05 % was run and held. Nothing above 0.1 % was run (0.1 % failed and 0.05 % is
  below it, so going up would start from a failure).
- A8L in place: 0.1 % failed (5/8) and 0.05 % failed (6/8): two consecutive failures. Below 0.05 % was not run.
- A8 loiter: 0.05 % held (the in-place controller); 0.1 % failed 7/8 with a dedicated loiter search. 0.2 % was being
  searched when the container restarted (killed at its initial evaluation); **not measured**.
- A8L loiter: 0.1 % held (the in-place controller already loiters). 0.2 % was being searched when the container
  restarted (killed at generation 3 of 8); **not measured**, and not resumed (it was not in the resumed priorities).

### Largest deficit held for 120 s on all 8 fresh starts

| design | in place | loiter |
|---|---|---|
| A8 (amplitudes and biases every 0.1 s) | **0.05 %** (0.1 % fails: 0/8) | **0.05 %** (0.1 % fails: 7/8; 0.2 % not measured) |
| A8L (amplitudes latched per stroke, biases every 0.1 s) | **none at or above 0.05 %** (0.05 %: 6/8; 0.1 %: 5/8; below 0.05 % not measured) | **at least 0.1 %** (0.2 % not measured) |

These are lower bounds on what the controller class can do: each is one CMA-ES search of population 8 for 8
generations on two search starts. They are not physical limits. The A8 loiter cell at 0.1 % (7/8) and the A8L
in-place cells (5/8, 6/8 on drift alone, all 8/8 in the 0.5 m band) are near misses.

Compared with today's model (prior study, `docs/investigations/swimmer_hold_2026_12/PRIOR_STUDY.md` section 1): A8 held in place up to 1.0 % there and holds
only 0.05 % here, a 20-fold drop, as the welded-lift probe in `reconcile/` predicted (best lift 40.5 N, about
0.15 %).

## 3. Numerical check at 1 ms (A8 0.05 % in place)

Source: `docs/investigations/swimmer_hold_2026_12/results/m2_checks.jsonl` (label `dt1ms:docs/investigations/swimmer_hold_2026_12/controllers/A8_in_d0.0005.json`), per start `docs/investigations/swimmer_hold_2026_12/results/m2_dt.jsonl`. Same 8 fresh starts,
120 s, 100 physics steps of 1 ms per decision.

| dt | held .25/.5/1.0 | in place | worst abs dz m | worst tilt deg | drift max m | mean abs a | at force limit (mean / max) |
|---|---|---|---|---|---|---|---|
| 4 ms | 7/8/8 | 8 | 0.257 | 12.6 | 0.89 | 0.87 | 0.96 / 0.96 |
| 1 ms | 6/8/8 | 8 | 0.321 | 12.2 | 1.00 | 0.87 | 0.95 / 0.96 |

The in-place result survives the smaller step, although this controller sits at the force limit in 95-96 % of
physics steps (the regime in which `reconcile/` found the 4 ms complete model unconverged).

## 4. Sensitivity of the A8 0.05 % in-place controller

Source: `docs/investigations/swimmer_hold_2026_12/results/m2_checks.jsonl` (labels `sens:*`), per start `docs/investigations/swimmer_hold_2026_12/results/m2_sens.jsonl`; script `docs/investigations/swimmer_hold_2026_12/search/mcr2.py sens2`. Same controller
(`docs/investigations/swimmer_hold_2026_12/controllers/A8_in_d0.0005.json`), 120 s, 4 ms, S7 fins.

| variant | starts | held .25/.5/1.0 | in place | worst abs dz m | worst tilt deg | drift max m | at force limit (mean / max) |
|---|---|---|---|---|---|---|---|
| as searched (delta 0.05 %) | 7001-7008 | 7/8/8 | 8/8 | 0.257 | 12.6 | 0.89 | 0.96 / 0.96 |
| delta 0.03 % | 7001-7008 | 7/8/8 | **8/8** | 0.256 | 12.6 | 1.04 | 0.96 / 0.97 |
| delta 0.07 % | 7001-7008 | 1/7/7 | **7/8** | 0.478 | 17.5 | 1.55 | 0.96 / 0.96 |
| hard starts | 8001-8006 | 2/6/6 | **6/6** | 0.313 | 12.3 | 0.95 | 0.96 / 0.97 |
| shipped servo gains | 7001-7008 | 0/4/4 | **4/8** | 4.136 | 27.8 | 5.28 | 0.50 / 0.58 |
| 1 ms step (section 3) | 7001-7008 | 6/8/8 | 8/8 | 0.321 | 12.2 | 1.00 | 0.95 / 0.96 |

- At 0.07 % the one failure is start 7002, which tilts to 17.5 deg at 119.4 s (its depth stays within 0.48 m). At
  0.07 % every start ends lower than it started (-0.12 to -0.35 m at 120 s), against -0.01 to -0.14 m at 0.03 %,
  which is consistent with the controller being close to the most lift it can make.
- With the shipped gains, four starts sink steadily (leaving the 0.5 m band at 16.5-22.9 s, 1.9-4.1 m down at 120 s,
  tilt 22-28 deg) and the four that hold end 0.30-0.33 m down. With shipped gains the actuators are at the force
  limit less often (40-58 % of steps against 95-97 %). I did not diagnose the mechanism further.
- Shipped fins (instead of S7) were not run in the resumed priorities; **not measured**.

## 5. Cruise under the complete model (S7 fins, scaled gains)

### 5a. Top straight speed of the stroke, open loop

Source: `docs/investigations/swimmer_hold_2026_12/results/m2_cruise_top.jsonl` (`docs/investigations/swimmer_hold_2026_12/search/mcruise.py top`, first run). A8 with all four amplitudes fixed and biases 0, no
feedback, delta 0, 40 s; speed = CoM displacement along the spawn heading from 10 s to 40 s, divided by 30 s.

| amplitude a | start | speed 10-40 s m/s | speed 30-40 s m/s | worst abs dz m (40 s) | worst tilt deg | at force limit |
|---|---|---|---|---|---|---|
| 1.0 (1.25 x published) | spawn pose | 0.2889 | 0.2889 | 0.382 | 4.1 | 0.33 |
| 1.0 | 7001 / 7002 / 7003 | 0.2890 / 0.2890 / 0.2885 | 0.2891 / 0.2890 / 0.2885 | 0.046 / 0.189 / 0.708 | 3.1 / 3.1 / 5.8 | 0.33 |
| 0.8 (the published stroke) | spawn pose | 0.2328 | 0.2328 | 0.241 | 3.4 | 0.22 |
| 0.8 | 7001 / 7002 / 7003 | 0.2328 / 0.2328 / 0.2325 | 0.2329 / 0.2329 / 0.2325 | 0.080 / 0.089 / 0.494 | 3.2 / 2.4 / 5.0 | 0.22 |

- **Top straight speed at amplitude 1: 0.289 m/s.** The published stroke (a = 0.8) swims at 0.233 m/s. Study B's
  `cruise.py` records 0.268 m/s for the published stroke in today's model (its figure, not re-run here), so the
  complete model is about 13 % slower at the published stroke.
- 0.27 m/s is 93 % of the top speed, so it is commandable and was used as the target everywhere (V = 0.27). A
  hand-set feed-forward of 0.93 with speed feedback (so an effective amplitude a little under 0.93) already swims at
  0.286 m/s (ratio 1.059 on the search starts, `docs/investigations/swimmer_hold_2026_12/results/m2_runlogs/q1c.out`). Most of the speed gain from a = 0.8 to 1 is already
  there below a = 0.93.
- Open loop, the depth wanders up to 0.71 m in 40 s even at delta 0, so depth feedback is needed even when neutral.

### 5b. Cruise controllers at V = 0.27 m/s

Procedure: study B's `cruise.py` (cruise layout of the phase-scheduled linear policy, `cruise_score`, CMA-ES) run
through `mcruise.search` with every physics step `full_am.step`; population 8, 8 generations, sigma 0.15, 40 s
episodes on search starts 7101, 7102, 7103 (not the test starts), episodes cut at |dz| > 1.5 m or tilt > 45 deg.
Warm starts (all evaluated, the best seeds the search): the judge's A8 cruise controller (`docs/investigations/swimmer_hold_2026_12/controllers/cruise_A8_d0.01.json`,
which sinks under the complete model, score -82 to -110), the hold controller plus a 0.8 feed-forward (study B's
`hold_to_cruise`), the bare 0.8 feed-forward, a hand-set 0.93 feed-forward with speed feedback (`docs/investigations/swimmer_hold_2026_12/controllers/init_ff093.json`),
the next-lower deficit's cruise controller (0 -> 0.05 % -> 0.1 %), and, for 0.3 % and 0.5 %, which ran in parallel,
the first-run delta-0 controller (`crB`) and then the 0.3 % controller. Test: 40 s on the 8 fresh starts 7001-7008.

**Tracking criterion (mine):** all 8 starts held at 0.5 m with tilt <= 15 deg for the whole 40 s, and every start's
speed ratio (mean speed along the spawn heading from 10 to 40 s, divided by 0.27) within 0.95-1.05. The prior
study reported ratios without a pass band; 0.95-1.05 is my choice and the ratios are given so another band can be
applied.

Sources: `docs/investigations/swimmer_hold_2026_12/results/m2_cruise_cells.jsonl` (aggregates), `docs/investigations/swimmer_hold_2026_12/results/m2_cruise_eval.jsonl` (per start), controllers `docs/investigations/swimmer_hold_2026_12/controllers/crC_*.json`,
logs `docs/investigations/swimmer_hold_2026_12/results/m2_runlogs/q1c.out`, `docs/investigations/swimmer_hold_2026_12/results/m2_runlogs/q2c.out`, `docs/investigations/swimmer_hold_2026_12/results/m2_runlogs/q4b.out`, `docs/investigations/swimmer_hold_2026_12/results/m2_runlogs/q5.out`. "At force limit" = share of physics steps with any
fin actuator at 1800 N m (mean over starts / worst start).

| delta % | tracks 0.27 m/s for 40 s on 8/8 (4 ms) | at 1 ms | how it misses |
|---|---|---|---|
| 0 | no (7/8 held; ratios 0.941-1.004) | no (8/8 held; ratios 0.922-1.005) | one start out of the tilt bound (4 ms) or the speed band (1 ms) |
| 0.05 | no (8/8 held; ratios 0.932-1.018) | no (8/8 held; ratios 0.955-1.062) | one start out of the speed band |
| 0.1 | **yes** (ratios 0.965-1.019, 0.256 m, 11.2 deg) | **yes** (0.962-1.032, 0.323 m, 12.9 deg) | - |
| 0.3 | no (7/8 held; ratios 0.871-1.034); V 0.25: no (4/8) | not run | one start tilts to 21 deg |
| 0.5 | **yes** (ratios 0.952-1.041, 0.295 m, 14.8 deg) | **yes** (0.958-1.027, 0.274 m, 13.9 deg) | - |

All cruise rows:

| controller (label) | delta % | V m/s | dt ms | held at 0.5 m, tilt <= 15 deg (of 8) | speed ratio 10-40 s, min-max | worst abs dz m | worst tilt deg | worst heading error deg | mean abs a | at force limit (mean / max) | tracks |
|---|---|---|---|---|---|---|---|---|---|---|---|
| crC_V0.27_d0 | 0 | 0.27 | 4 | 7 | 0.941-1.004 | 0.244 | 16.9 | 9.7 | 0.74 | 0.95 / 0.97 | no |
| dt1ms:crC_V0.27_d0 | 0 | 0.27 | 1 | 8 | 0.922-1.005 | 0.239 | 13.1 | 6.9 | 0.73 | 0.95 / 0.97 | no |
| crC_V0.27_d0.0005 (same controller as 0 %) | 0.05 | 0.27 | 4 | 8 | 0.932-1.018 | 0.208 | 13.4 | 9.3 | 0.74 | 0.95 / 0.96 | no |
| dt1ms:crC_V0.27_d0.0005 (same controller as 0 %) | 0.05 | 0.27 | 1 | 8 | 0.955-1.062 | 0.224 | 14.0 | 9.1 | 0.74 | 0.94 / 0.97 | no |
| crC_V0.27_d0.001 | 0.1 | 0.27 | 4 | 8 | 0.965-1.019 | 0.256 | 11.2 | 8.8 | 0.80 | 0.94 / 0.95 | **yes** |
| dt1ms:crC_V0.27_d0.001 | 0.1 | 0.27 | 1 | 8 | 0.962-1.032 | 0.323 | 12.9 | 9.6 | 0.80 | 0.94 / 0.95 | **yes** |
| crC_V0.27_d0.003 | 0.3 | 0.27 | 4 | 7 | 0.871-1.034 | 0.338 | 21.1 | 14.1 | 0.74 | 0.96 / 0.97 | no |
| crC_V0.27_d0.005 | 0.5 | 0.27 | 4 | 8 | 0.952-1.041 | 0.295 | 14.8 | 5.5 | 0.80 | 0.91 / 0.93 | **yes** |
| dt1ms:crC_V0.27_d0.005 | 0.5 | 0.27 | 1 | 8 | 0.958-1.027 | 0.274 | 13.9 | 4.3 | 0.80 | 0.90 / 0.91 | **yes** |
| crB_V0.27_d0 (first run, 2 search starts) | 0 | 0.27 | 4 | 6 | 0.795-1.044 | 0.247 | 41.8 | 19.9 | 0.66 | 0.95 / 0.97 | no |
| crD_V0.27_d0 (4-start re-search; found nothing better than crC d0 (same controller)) | 0 | 0.27 | 4 | 7 | 0.941-1.004 | 0.244 | 16.9 | 9.7 | 0.74 | 0.95 / 0.97 | no |
| crC_V0.25_d0.003 (fallback speed) | 0.3 | 0.25 | 4 | 4 | 0.726-1.127 | 1.048 | 20.4 | 11.0 | 0.87 | 0.89 / 0.92 | no |
| xdelta:crC_V0.27_d0.005@0.003 (0.5 % controller at 0.3 %) | 0.3 | 0.27 | 4 | 8 | 0.894-1.011 | 0.315 | 14.6 | 8.0 | 0.80 | 0.91 / 0.93 | no |
| xdelta:crC_V0.27_d0.005@0.001 (0.5 % controller at 0.1 %) | 0.1 | 0.27 | 4 | 4 | 0.169-0.804 | 0.314 | 44.0 | 23.2 | 0.81 | 0.92 / 0.94 | no |
| xdelta:crC_V0.27_d0.005@0.0005 (0.5 % controller at 0.05 %) | 0.05 | 0.27 | 4 | 4 | -0.106-0.832 | 0.445 | 46.0 | 19.8 | 0.82 | 0.93 / 0.94 | no |
| xdelta:crC_V0.27_d0.005@0 (0.5 % controller at 0 %) | 0 | 0.27 | 4 | 4 | -0.150-0.760 | 0.379 | 38.3 | 31.0 | 0.81 | 0.94 / 0.96 | no |

Per-start notes (`docs/investigations/swimmer_hold_2026_12/results/m2_cruise_eval.jsonl`):
- 0 %, 4 ms: start 7007 tilts to 16.9 deg (leaves at 30.7 s; depth within 0.24 m); the others hold, ratios 0.941-1.004.
  At 1 ms all 8 hold (tilt <= 13.1 deg) but start 7001's ratio is 0.922.
- 0.05 % (the same controller as 0 %: the 0.05 % search never beat its warm start): all 8 hold at 4 ms and 1 ms;
  one ratio is outside the band each time (0.932 at 4 ms on 7001; 1.062 at 1 ms on 7006).
- 0.1 %: tracks at 4 ms (ratios 0.965-1.019, worst |dz| 0.256 m, tilt 11.2 deg) and at 1 ms (0.962-1.032, 0.323 m,
  12.9 deg).
- 0.3 %: start 7002 tilts to 21.1 deg (leaves at 31.6 s) with ratio 0.871; the other 7 hold with ratios 0.983-1.034.
  The 0.5 % controller run at 0.3 % holds all 8 but one ratio is 0.894.
- 0.5 %: tracks at 4 ms (0.952-1.041, 0.295 m, 14.8 deg) and at 1 ms (0.958-1.027, 0.274 m, 13.9 deg).
- The controllers are deficit-specific: the 0.5 % controller at 0 %, 0.05 % and 0.1 % holds only 4/8 (tilt to
  38-46 deg; some starts end up swimming backwards, ratio down to -0.15).
- **Fallback to a lower speed did not help.** At 0.3 % I searched V = 0.25 m/s (warm-started from the 0.27
  controllers): 4/8 held, ratios 0.726-1.127, worst |dz| 1.05 m (`crC_V0.25_d0.003`). Its 1 ms re-check was not run
  (it does not track). So 0.3 % has no tracking controller from this search budget at either speed.

- **Delta 0 re-search.** Because the neutral animal failed, I ran one more delta-0 search at V = 0.27 with four
  search starts (7101-7104) and sigma 0.12 (`crD`, `docs/investigations/swimmer_hold_2026_12/results/m2_runlogs/q5.out`). In 7 generations (stopped by my deadline) it found
  nothing better than its warm start, the `crC` delta-0 controller, so its test row is that controller again.

### 5c. What the cruise result says

- Swimming makes the deficit easy to carry, where hovering does not. At 0.5 % the cruise controller holds depth
  within 0.30 m at 0.27 m/s on all 8 starts, at both time steps. At rest, no controller holds 0.1 % in place
  (A8L only loiters there).
  - A plausible reading, which I did not measure, is that forward speed gives the body and fins steady lift that a
    hovering animal must make from added-mass and drag forces alone.
- The misses do not rise with the deficit: 0.1 % and 0.5 % track, while 0 %, 0.05 % and 0.3 % miss on a single start.
  So they look like the limits of one small search, not of the physics. A 4-start re-search at 0 % did not find a
  better controller in 7 generations, so I cannot show a tracking controller at 0 % from this budget.
- The cruise controllers are specific to their deficit. The 0.5 % controller loses half the starts at 0-0.1 %
  (tilt up to 46 deg). A deployed cruise policy would need the deficit as an input or would need training across
  deficits.
- Commanded speed: **0.27 m/s throughout** (reachable: 93 % of the 0.289 m/s top speed). A lower speed was tried
  only at 0.3 % (0.25 m/s) and was worse.

## 6. How the controllers hold and cruise (waveforms)

Source: `docs/investigations/swimmer_hold_2026_12/results/m2_waves.jsonl` and `docs/investigations/swimmer_hold_2026_12/results/m2_runlogs/waves.out` (`docs/investigations/swimmer_hold_2026_12/search/mcheck.py wave`, `docs/investigations/swimmer_hold_2026_12/search/mcr2.py cwave`): one recorded episode each, start
7001, the fin position targets binned by stroke phase (20 bins of 0.1 s), a first-harmonic fit per channel, the
mean change of target between consecutive decisions, and action statistics. Published stroke for reference: flap
0.76 sin, feather -0.67 cos; it changes the flap target by 0.152 rad and the feather target by 0.134 rad per 0.1 s
decision on average.

| controller (start 7001) | flap target: mean / first harmonic (sin, cos) / residual rms, rad | feather target: mean / first harmonic / residual | mean change of flap target per decision, rad | amplitude actions at +-1 / sign flips per decision | drift, yaw turned |
|---|---|---|---|---|---|
| A8 in place 0.05 % (120 s) | +0.39 / (+0.14, -0.09) / 0.52 | +0.07 / (+0.02, -0.47) / 0.51 | 0.64-0.66 (published 0.15) | 68-82 % / 32-47 % | max 0.57 m; -10 deg |
| A8L in place 0.05 % (120 s; 6/8 in place) | -0.05 / (+0.75 to +0.77, -0.07) / 0.22-0.25 | +0.07 to +0.09 / (-0.16, -0.07 to -0.09) / 0.60 | 0.36-0.37 | flap 92 %, feather 97 % / 0-5 % (latched) | max 0.95 m; +23 deg |
| A8L 0.1 % (120 s; loiter) | +0.11 / (+0.74, 0.00 to +0.01) / 0.13 | +0.07 to +0.08 / (-0.17, -0.03 to -0.07) / 0.64-0.66 | 0.18 | flap 98-100 %, feather 87-88 % / 0-5 % | max 1.74 m; -16 deg |
| cruise 0 % (40 s) | -0.03 to -0.10 / (+0.34 to +0.44, +0.15 to +0.28) / 0.43-0.48 | 0.00 to -0.26 / (-0.09, -0.57 to -0.67) / 0.25-0.31 | 0.54-0.57 | 55-70 % / 17-49 % | 9.9 m straight; -6 deg |
| cruise 0.5 % (40 s) | +0.05 to +0.10 / (+0.48 to +0.51, +0.29 to +0.32) / 0.50-0.51 | -0.01 to -0.04 / (~0, -0.78 to -0.80) / 0.30-0.35 | 0.54 | 50-91 % / 8-23 % | 10.4 m straight; -1 deg |

- **A8 in place reshapes the stroke completely and chatters.** It does not flap in the published sense: both flap
  targets sit 0.39-0.41 rad above zero for most of the cycle, their first harmonic is only 0.14 rad (published
  0.76), and what remains is chatter: the flap target moves 0.64-0.66 rad between consecutive 0.1 s decisions
  (four times the published stroke), the amplitude actions are at +-1 in 68-82 % of decisions and flip sign in
  32-47 % of them, and an actuator is at the force limit in 95-96 % of physics steps. The feather keeps a -cos shape
  at 0.43-0.47 rad (64-70 % of published). It hovers on the spot: drift at most 0.57 m on this start (0.89 m
  worst over the 8), heading wandering -22 to +15 deg over 120 s across the 8 starts. It does not swim in circles.
- **A8L keeps the flap stroke but not the feather stroke.** With the amplitudes latched per stroke, the flap
  amplitude is pinned at +1 (1.25 x published) on both fins, and the flap target is a clean sinusoid (first harmonic
  0.74-0.77 rad, residual 0.13-0.25 rad). The flap biases, which still change every 0.1 s, oscillate within each
  stroke (their inputs, such as vertical velocity and pitch rate, oscillate at the stroke frequency), so they reshape
  the flap: the 0.95 rad sinusoid set by the latched amplitude becomes a 0.74-0.77 rad first harmonic. The feather amplitude is at +-1 in 87-97 % of strokes
  but its sign alternates from stroke to stroke (its first harmonic averages to -0.16, residual 0.60-0.66 rad).
  So the latched controller swims a full-amplitude flap with a feather that is reversed every stroke or two. It
  loiters: drift up to 2.24 m over 120 s with heading changes of -30 to +41 deg, which is a slow wander, not a circle.
- **Cruise controllers keep the feather stroke and chatter on the flap.** The feather target is close to the
  published -cos (0.57-0.67 rad at 0 %, 0.78-0.80 rad at 0.5 %); the flap has a phase-shifted first harmonic of
  0.4-0.6 rad with 0.43-0.51 rad of residual, mostly in the mid-downstroke and mid-upstroke bins, and moves 0.54-0.57
  rad per decision. They swim straight (heading change -1 to -6 deg on this start; worst heading error over the
  8 starts 4.3-9.7 deg).
- Every controller I report, hold or cruise, spends 62-97 % of physics steps with an actuator at the 1800 N m
  limit (mean over starts; tables above). Only the shipped-gain variant is lower (40-58 %). These are bang-bang controllers; the 1 ms re-checks (sections 3 and 5b) are what make
  their results credible under the complete model, which `reconcile/` found unconverged at 4 ms under violent
  chatter.

## 7. Not measured, dropped, and caveats

- Dropped by the container restart (first run): the A8 loiter search at 0.2 % (killed at its initial evaluation)
  and the A8L loiter search at 0.2 % (killed at generation 3 of 8); not resumed. So the loiter limits are A8 0.05 %
  (0.1 % fails 7/8) and A8L at least 0.1 % with no upper bound measured.
- Not run in the resumed priorities: shipped fins instead of S7 for the sensitivity of the in-place controller;
  A8L in place below 0.05 %; the original sensitivity item "delta +-0.1 %" (replaced by +-0.02 %, as asked).
- The cruise searches in the first run (2 search starts, `crB`) were replaced at 21:56 by 3-start searches (`crC`)
  after the delta-0 `crB` controller failed 2 of 8 test starts on tilt (41.8 deg); the `crB` d0 cell is kept in
  `docs/investigations/swimmer_hold_2026_12/results/m2_cruise_cells.jsonl` as a first attempt. Two `crB` searches (0.05 %, 0.3 %) were killed at their initial
  evaluation (`docs/investigations/swimmer_hold_2026_12/results/m2_runlogs/dropped.txt`).
- The 1 ms re-checks of the non-tracking 0.3 % controller and of the V = 0.25 controller were not run.
- Every limit here comes from one small search per cell (hold: population 8 x 8 generations on two starts; cruise:
  8 x 8 on three starts). Near misses (A8 loiter 0.1 % 7/8; A8L in place 5/8 and 6/8 on drift only; cruise 0 %,
  0.05 %, 0.3 %) may become passes with more search; nothing here bounds what a better controller could do.
- 4 ms vs 1 ms changes individual starts of chattering controllers (cruise 0 %: a tilt failure at 4 ms, a speed
  failure at 1 ms; cruise 0.05 %: a different start misses the speed band). The pass/fail of the A8 0.05 % in-place
  cell and of the 0.1 % and 0.5 % cruise cells is the same at both steps.
- Lamb's coefficients are upper-end values for independent ellipsoids (`reconcile/`), so the complete model may
  overstate the inertia the fins must accelerate; I did not vary them.
- All controllers read the full simulator state (section 1).

## 8. Files

All under `/tmp/claude-0/s/614504503704/scratchpad/marine_nb/hold_full/m2/`.
- Scripts: `docs/investigations/swimmer_hold_2026_12/search/mcore.py` (episode loop on `full_am.step`, starts and metrics copied from `jh.py`), `docs/investigations/swimmer_hold_2026_12/search/msearch.py` (hold
  chains and 120 s confirmations), `docs/investigations/swimmer_hold_2026_12/search/mcheck.py` (waveforms, 1 ms, first-run sensitivity code), `docs/investigations/swimmer_hold_2026_12/search/mcruise.py` (open-loop
  top speed, cruise search), `docs/investigations/swimmer_hold_2026_12/search/mcr2.py` (resumed run: cruise cells, 1 ms cruise re-checks, cross-deficit checks,
  sensitivity +-0.02 %, cruise waveforms), `mtable2.py` (tables from the raw files); `prior/` holds unchanged copies
  of study B's `docs/investigations/swimmer_hold_2026_12/hold_core.py`, `docs/investigations/swimmer_hold_2026_12/cma_es.py`, `cruise.py`, `search.py` and the judge's `jh.py`. Run scripts
  `run_p*.sh` (first run), `run_q*.sh` (resumed run).
- Raw JSON lines: `docs/investigations/swimmer_hold_2026_12/results/m2_cells.jsonl`, `docs/investigations/swimmer_hold_2026_12/results/m2_confirm.jsonl` (hold, 120 s), `docs/investigations/swimmer_hold_2026_12/results/m2_checks.jsonl`, `docs/investigations/swimmer_hold_2026_12/results/m2_dt.jsonl`,
  `docs/investigations/swimmer_hold_2026_12/results/m2_sens.jsonl` (1 ms and sensitivity), `docs/investigations/swimmer_hold_2026_12/results/m2_cruise_top.jsonl`, `docs/investigations/swimmer_hold_2026_12/results/m2_cruise_cells.jsonl`, `docs/investigations/swimmer_hold_2026_12/results/m2_cruise_eval.jsonl`
  (cruise), `docs/investigations/swimmer_hold_2026_12/results/m2_waves.jsonl` (waveforms).
- Controllers: `docs/investigations/swimmer_hold_2026_12/controllers/A8_in_d0.0005.json` (A8 in place 0.05 %), `docs/investigations/swimmer_hold_2026_12/controllers/A8L_in_d0.001.json` (A8L loiter 0.1 %),
  `docs/investigations/swimmer_hold_2026_12/controllers/A8L_in_d0.0005.json`, `docs/investigations/swimmer_hold_2026_12/controllers/A8_in_d0.001.json`, `docs/investigations/swimmer_hold_2026_12/controllers/A8_lo_d0.001.json`, `docs/investigations/swimmer_hold_2026_12/controllers/crC_V0.27_d*.json` (cruise),
  `docs/investigations/swimmer_hold_2026_12/controllers/crC_V0.25_d0.003.json`, `docs/investigations/swimmer_hold_2026_12/controllers/crB_V0.27_d0.json`, `docs/investigations/swimmer_hold_2026_12/controllers/init_ff093.json`, `docs/investigations/swimmer_hold_2026_12/controllers/crD_V0.27_d0.json` (identical to `docs/investigations/swimmer_hold_2026_12/controllers/crC_V0.27_d0.json`).
- Logs: `docs/investigations/swimmer_hold_2026_12/results/m2_runlogs/` (search logs per chain, `docs/investigations/swimmer_hold_2026_12/results/m2_runlogs/q*.out` for the resumed run, `docs/investigations/swimmer_hold_2026_12/results/m2_runlogs/dropped.txt`).
