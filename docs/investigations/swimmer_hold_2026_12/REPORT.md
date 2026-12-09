_Written in a session scratch directory on 2026-12-07/08 and moved here on 2026-12-08. File paths that point to files kept in this folder were rewritten to their repository paths (see README.md, "Where the files came from"). Paths that were not rewritten point into that scratch directory: the files or folders they name were not kept, or were split up (README.md lists what was left out). Remarks in square brackets that begin "Move note" were added at the move._

# Can the *Nanaimoteuthis* swimmer hold while heavier than water once added mass is complete? Judgement of the two measurement runs

2026-12-07. Repository `/home/user/mesozoic-labs` at `c358118`, read only: I edited, committed and pushed nothing there. My scripts and raw results are in `/tmp/claude-0/s/614504503704/scratchpad/marine_nb/hold_full/judge/`. Unless a row says otherwise, every number below is from my own runs. Numbers from the measurement agents (m1, m2) or the earlier studies are labelled with their source file.

## Terms

- **δ (deficit):** the animal's weight in water divided by its weight in air. In the model, every gravity-compensated body gets `gravcomp = 1 − δ`. For this 2842 kg animal, δ = 0.1% is a net weight of 27.9 N.
- **Added mass:** the water that a moving body must also accelerate. MuJoCo 3.10's ellipsoid fluid model applies only the part of this force that depends on velocity. It leaves out the part proportional to acceleration (review S1).
- **Complete model:** MuJoCo's own forces plus the missing acceleration term. There are two independent implementations of it:
  - **Implementation B** (`docs/investigations/swimmer_hold_2026_12/full_am.py`, a frozen copy of `implB/amB.py`; the two files have the same sha256, which I checked [Move note: `implB/amB.py` is a scratch name. As REVIEW.md item 15 says, the file with its sha256 was the frozen copy `hold_full/_amB_frozen.py`, not the wrapper `full_am.py`. Both scratch files are kept once, as `docs/investigations/swimmer_hold_2026_12/added_mass_exact.py`, whose sha256 differs from theirs by the move's MODEL_PATH edit and ruff formatting (README.md)]). It solves (M + A)·qacc = f − c_A exactly, with no state carried between steps. m1, m2 and my main runs all use it.
  - **Implementation A** (`docs/investigations/swimmer_hold_2026_12/added_mass_lagged.py`). It adds real water mass plus a correction lagged by one step. This is the "other" implementation for the cross-check.
- **Today's model:** MuJoCo as it is shipped, with velocity-only added mass. The prior study (`docs/investigations/swimmer_hold_2026_12/PRIOR_STUDY.md`) used it.
- **Proxy:** today's model with the fins' added-mass coefficients (`geom_fluid[6:12]`) set to zero. The prior study used it as a stand-in for the complete model.
- **S7 fins:** both fin blades get the fluid coefficients [0.5, 0.25, 0.5, 1.0, 0.0] (review item S7). Every run here uses them.
- **Scaled gains:** fin servo gains scaled by the hinge-inertia ratio (flap kp 26800, kv 1133; feather kp 5560, kv 262), as review S4 prescribes for the complete model. Every run uses them unless marked "shipped gains".
- **Decision:** every 0.1 s the controller picks an action. The fin targets are computed once and held for 25 physics steps of 4 ms (or 100 steps of 1 ms in the "1 ms" re-checks).
- **Action designs:**
  - **A4:** four values, one signed amplitude per fin actuator. Each scales that actuator's term of the published 2 s stroke (flap 0.76 sin, feather −0.67 cos) by 1.25·a. It is decision 8's design, free to change every 0.1 s.
  - **A4-latched (A4L):** the amplitudes may change only at stroke boundaries (every 2 s, at phase 0). This enforces a fixed stroke shape.
  - **A8:** A4 plus a flap bias and a feather bias per fin (0.3·b), all free every 0.1 s.
  - **A8-latched (A8L):** A8 with the four amplitudes latched per stroke; the biases still change every 0.1 s.
- **Controllers:** all are study B's phase-scheduled linear state feedback, found by CMA-ES search (m1: A4 and A4L; m2: A8, A8L and cruise). They read the full simulator state: the depth and vertical velocity of the centre of mass (CoM), pitch, roll and their rates, and the forward position and velocity from the spawn point. Each feature is multiplied by 1, sin or cos of the stroke phase. Each controller is tuned to one δ.
- **Held at b:** for the whole 120 s episode, the mantle subtree CoM stays within b metres of its spawn depth and the tilt (the mantle's up axis from vertical) never exceeds 15°.
- **In place:** held at 0.5 m, and the CoM never drifts more than 2 m horizontally from spawn.
- **Loiter:** held at 0.5 m, with drift never more than 5 m. These are the definitions m1 and m2 used.
- **Statue:** zero action; the fins are held at their zero targets.
- **Starts:**
  - **New fresh starts:** seeds 9001–9008, built exactly as `hold/judge/jh.py`'s `fresh_start`: roll and pitch U(±3°), yaw U(±180°), every hinge U(±0.04 rad), root linear velocity U(±0.005 m/s) and angular velocity U(±0.005 rad/s) per axis.
  - **Hard starts:** seeds 8001–8006, built as `jh.py`'s hard starts: roll and pitch U(±6°), hinges U(±0.06 rad), linear velocity U(±0.02 m/s), angular velocity U(±0.01 rad/s).
  - m1 and m2 used seeds 7001–7008 (and m2 also 8001–8006 for one check).
- **At the force limit:** the share of physics steps in which any fin actuator is at its ±1800 N·m limit.
- **Tracks (cruise):** for 40 s, held at 0.5 m, and the speed ratio is between 0.95 and 1.05. The speed ratio is the CoM speed along the spawn heading from 10 s to the end, divided by the commanded 0.27 m/s. The 0.95–1.05 band is m2's choice; I kept it.

## 1. Verdict

**Only barely. Once added mass is complete, the swimmer can hold while heavier than water up to about δ = 0.1% (28 N), with the free four-value action A4, loitering. The literature's central 0.5% cannot be held: that is five times the limit.**

- **A4 at 0.1%, loiter:** m1's controller held on all 8 new fresh starts and all 6 hard starts, at 4 ms and at 1 ms. On implementation A it held 13 of 14 (one fresh start tilted 15.6° at 39 s).
- **A4 at 0.1%, in place:**
  - 4 ms: held on 8/8 fresh starts. On the hard starts it was 5/6, because one start drifted 3.07 m.
  - 1 ms: 7/8 fresh and 6/6 hard.
  - Implementation A: 7/8 fresh, and only 2/6 hard, because four hard starts drifted 2.3–2.7 m.
  - So "in place" at 0.1% is marginal; "loiter" is not.
- **A4 at 0.15%:** the same controller held 8/8 fresh starts at 4 ms. But it failed one start at 1 ms (26.7°) and one on implementation A (82°, at 15 s). So 0.15% is not robust.
- **Nothing held 0.2%:** the best result was 3 of 8 fresh starts (4 of 6 hard).

**How these controllers hold.** They do not stroke.
- They flip the sign of an amplitude on 50–54% of decisions.
- A fin actuator is at its 1800 N·m limit in 98% of physics steps.
- This is a bang-bang reshaping of the stroke, made possible by the 0.1 s decisions and the stroke phase in view.

**With the stroke shape fixed (latched amplitudes), nothing holds robustly.**
- A4-latched held 0.02% and 0.03% on 8/8 fresh starts at 4 ms. But:
  - it held only 3/6 hard starts;
  - it held 0/8 at 1 ms (every start sank out of the band at 72–111 s);
  - it held 6/8 on implementation A.
- A8-latched loitered at 0.05% on all 14 starts at 4 ms. At 0.1% it fell to 4/8 fresh starts at 1 ms.
- Both latched designs therefore depend on the 4 ms timestep and cannot be trusted.

**Doing nothing fails at any positive deficit.** The statue leaves the 0.5 m band in 32–38 s at 0.02% and in 5 s at 1%. At δ = 0 it is not a perfect hold either: over 120 s it tilts past 15° on 2 of 8 fresh starts, and 3 of 6 hard starts drift out of the band or tilt, because nothing rights it or restores its depth. So with any δ > 0, hold is a real task.

**Cruising survives a deficit, but less firmly than reported.**
- At 0.27 m/s for 40 s, m2's controllers track on all 8 fresh starts at 0.1%, 0.3% and 0.5%.
- On the hard starts, 3–6 of 6 track.
- On implementation A, the 0.5% controller tracks only 3/8 fresh starts.
- Over 120 s, the 0.1% cruise controller leaves the band on all 8 starts, while the 0.5% one holds 7/8.

**Per design** (largest δ held for 120 s, S7 fins, scaled gains):

| Design | In place | Loiter | Robust to 1 ms and implementation A? |
|---|---|---|---|
| A4 (free every 0.1 s) | 0.1%: 8/8 fresh, 5/6 hard | 0.1%: 8/8 fresh, 6/6 hard | Loiter yes (14/14 at 1 ms; 13/14 on A). In place: 13/14 at 1 ms, 9/14 on A |
| A4-latched | 0.03%: 8/8 fresh, 3/6 hard | the same | **No:** 0/8 at 1 ms |
| A8 | at least A4's 0.1%, because A8 contains A4. m2's own A8 controller holds 0.05%: 7/8 fresh, 6/6 hard | 0.1% with m2's loiter controller: 8/8 fresh, 4/6 hard | m2's 0.05% controller, yes: 14/14 at 1 ms; 12/14 on A |
| A8-latched | none: 0.05% is 6/8 | 0.05%: 8/8 fresh, 6/6 hard. 0.1%: 7/8, 4/6 | **No:** 0.1% is 4/8 fresh at 1 ms |

## 2. Confirmed tables

### How I re-ran it

- **Harness:** `docs/investigations/swimmer_hold_2026_12/harness.py`, my own episode loop and metrics. It reuses only the controller definition from study B (`docs/investigations/swimmer_hold_2026_12/hold_core.py`: `Policy`, `features`, `actions_to_ctrl`).
- **Plant step:** every physics step calls the complete model's step: `full_am.step` for implementation B, `amA.step` for implementation A. I checked this in the code. Timestep overrides go through each implementation's own `make(timestep=…)`.
- **Measurement on a separate copy.** At each decision, the plant's qpos, qvel and time are copied into a separate MjData of a dry measurement model (`full_am.make(δ, added_mass=False)`, which has the same kinematic tree and the dry masses). `mj_forward` runs there.
  - So my loop never calls `mj_forward` on the plant. m1 and m2 do.
  - It also gives implementation A's controllers the dry CoM. Implementation A moves body CoMs by adding water mass.
- **Latching:** I implemented it myself. The first four action components are taken at decisions 0, 20, 40, … and held; biases keep updating.
- **Metrics** are sampled at every decision boundary: worst |dz|, worst tilt, maximum drift, share of steps at the force limit, first exit from the 0.5 m band, and the sign-flip share of the amplitudes.
- **Starts:** 8 new fresh and 6 hard starts per cell, 120 s (cruise 40 s), S7 fins, scaled gains. 758 episodes in total.
- **Workers and run times:** three worker processes. One 120 s episode takes about 10 s of wall time at 4 ms and about 40 s at 1 ms.
- **Reproduction check on m1's own starts.** I ran m1's 0.1% A4 controller on seeds 7001 and 7005 (`docs/investigations/swimmer_hold_2026_12/results/repro_m1_7001_7005.json`).
  - Seed 7005 matches m1's worst |dz| and tilt exactly (0.1027 m, 13.42°).
  - Drift (1.20 m against m1's 1.60 m) and seed 7001 (0.0755 m / 10.7° against 0.0746 m / 9.5°) differ slightly. These chattering controllers amplify tiny differences: m1 takes the stroke phase from the accumulated `d.time` and calls `mj_forward` on the plant; I take it from the decision index and do not.
  - Individual starts are therefore not reproducible bit for bit across harnesses. Counts over 14 starts are what to compare.
- **Cross-check of the A8 claim.** m1's A4 controller, embedded into A8 with zero bias weights (`docs/investigations/swimmer_hold_2026_12/controllers/A4asA8_d0.001.json`), reproduced the A4 episodes on seeds 9001 and 9002 bit for bit (label `E_A4asA8_0.1`).

Every count below is from `docs/investigations/swimmer_hold_2026_12/results/r*.jsonl` (one JSON line per episode), aggregated by `docs/investigations/swimmer_hold_2026_12/analyze.py` into `docs/investigations/swimmer_hold_2026_12/results/summary.json` and `docs/investigations/swimmer_hold_2026_12/results/summary.txt`. The label in brackets names the cell there.

### Table 2a: the statue (zero action, 120 s, implementation B, 4 ms)

| δ | Held at 0.5 m, 8 fresh | Left the band at (s) | Depth at 120 s (m) | Sink rate over the last 20 s (cm/s) | Worst tilt | m1's claim (`docs/investigations/swimmer_hold_2026_12/results/m1_statue_summary2.json`) |
|---|---|---|---|---|---|---|
| 0 | **6/8** (hard: 3/6) | 74.6 and 97.0 (tilt 16.6° and 19.2°); hard: 18.1, 64.4, 67.0 | −0.33 to +0.14 (hard: to −0.83) | 0 | 19.2° (hard 23.1°) | 8/8, within 0.37 m, tilt 10.1° |
| 0.02% | 0/8 | 31.6–37.9 | −2.70 to −3.16 | 2.7–3.1 | 26.5° | leaves at 31–41 s |
| 0.03% | 0/8 | 26.2–30.4 | −3.46 to −3.86 | 3.2–4.1 | 30.0° | — |
| 0.05% | 0/8 | 20.6–23.2 | −4.64 to −5.09 | 4.2–4.5 | 35.5° | — |
| 0.1% | 0/8 | 14.9–16.1 | −6.85 to −7.32 | 6.2–6.3 | 44.5° | — |
| 0.2% | 0/8 | 10.7–11.3 | −10.1 to −10.6 | 9.2–9.3 | 54.5° | — |
| 0.3% | 0/8 | 8.8–9.2 | −12.7 to −13.1 | 11.7 | 60.3° | — |
| 0.5% | 0/8 | 6.8–7.1 | −16.9 to −17.3 | 15.6–15.7 | 67.1° | — |
| 0.75% | 0/8 | 5.6–5.8 | −21.3 to −21.6 | 19.6 | 71.8° | — |
| 1% | 0/8 | 4.9–5.0 | −25.0 to −25.3 | 23.0 | 74.7° | leaves after 5 s, still sinking 23 cm/s |

Every positive deficit sinks nose down, still sinking at 120 s. The statue is the same in every check:

| Check | Result | Cell |
|---|---|---|
| Implementation A at δ = 0, 0.02%, 0.1%, 1% | Identical to B to about 0.1 mm in depth (seed 9002 at 1%: −25.05438 against −25.05450 m) | `XS_*` |
| Implementation B at 1 ms, δ = 0 | Identical | `S_0_1ms` |
| **Today's model** at δ = 0 | 8/8 fresh (worst tilt 14.5°) and 5/6 hard. The extra inertia of the complete model makes the slow tilt drift a little worse | `S_0_today` |

### Table 2b: hold limits (implementation B, 4 ms, 120 s; counts are of 8 new fresh / 6 hard starts)

Abbreviations:
- "Held .5" = held at 0.5 m, of 8 fresh / of 6 hard.
- "Worst" = worst |dz|, worst tilt and drift range over the 8 fresh starts.
- "Limit share" = range of the share of steps at the force limit.

| Design | δ | Controller (agent, file) | Held .5 | In place | Loiter | Worst (fresh) | Limit share | Agent's claim (7001–7008) | Cell |
|---|---|---|---|---|---|---|---|---|---|
| A4 | 0.02% | m1 `s_A4_inplace_r_d0.0002` | 8 / 4 | 4 / 2 | 8 / 4 | 0.29 m, 10.2°, 1.1–4.4 m | 0.97–0.99 | in place 5/8, loiter 8/8 | `H_A4_0.02` |
| A4 | 0.03% | same, off-design | 8 / 5 | 5 / 4 | 8 / 5 | 0.23 m, 12.0°, 1.0–2.2 m | 0.99 | 7/8, 8/8 | `H_A4_0.03` |
| A4 | 0.05% | m1 `s_A4_loiter_r_d0.0005` | 8 / 6 | 4 / 4 | 7 / 6 | 0.14 m, 11.7°, 0.9–8.0 m | 0.96–0.98 | 7/8, 7/8 | `H_A4_0.05` |
| A4 | 0.05% | m1's 0.1% controller, off-design | 8 / — | 2 / — | 6 / — | 0.49 m, 14.4°, 1.6–7.9 m | 0.95–0.97 | not run | `M_A4_0.05_ctl0.1` |
| **A4** | **0.1%** | m1 `s_A4_inplace_r_d0.001` | **8 / 6** | **8 / 5** | **8 / 6** | 0.12 m, 12.4°, 0.8–1.5 m (hard to 3.07 m) | 0.98–0.99 | 8/8, 8/8 | `H_A4_0.1` |
| A4 | 0.15% | same, off-design | 8 / 5 | 8 / 5 | 8 / 5 | 0.25 m, 10.8°, 0.5–1.5 m | 0.92–0.99 | not run | `M_A4_0.15` |
| A4 | 0.2% | m1 `s_A4_loiter_d0.002` | 3 / 4 | 2 / 4 | 3 / 4 | 3.0 m, 21.7°, to 13 m | 0.80–0.99 | in place 4/8, loiter 5/8 | `H_A4lo_0.2` |
| A4 | 0.2% | m1 `s_A4_inplace_d0.002` | 2 / 1 | 2 / 1 | 2 / 1 | 1.7 m, 44.4° | 0.80–0.98 | 2/8, 2/8 (`docs/investigations/swimmer_hold_2026_12/results/m1_cells2.json`) | `H_A4in_0.2` |
| A4 | 0.2% | m1's 0.1% controller, off-design | 2 / — | 2 / — | 2 / — | 3.3 m, 74.1° | 0.94–0.99 | not run | `M_A4_0.2_ctl0.1` |
| A4L | 0.02% | m1 `s_A4L_inplace_d0.0002` | 8 / 3 | 8 / 3 | 8 / 3 | 0.33 m, 14.1°, 0.9–2.0 m | 0.36–0.37 | 8/8, 8/8 | `H_A4L_0.02` |
| **A4L** | **0.03%** | same | **8 / 3** | **8 / 3** | **8 / 3** | 0.39 m, 14.3°, 0.9–1.8 m (hard: tilt 15.9–18.8°) | 0.36–0.37 | 8/8, 8/8 | `H_A4L_0.03` |
| A4L | 0.05% | m1 `s_A4L_inplace_d0.0005` | 1 / 0 | 0 / 0 | 1 / 0 | 0.58 m (sinks out at 94.7–116.6 s) | 0.35–0.37 | 3/8, 4/8 | `H_A4L_0.05` |
| **A8** | **0.05%** | m2 `A8_in_d0.0005` | **7 / 6** | 7 / 6 | 7 / 6 | 0.30 m, 15.3° (seed 9002 at 97.6 s), 0.4–1.0 m | 0.95–0.97 | 8/8, 8/8 | `H_A8_in_0.05` |
| A8 | 0.1% | m2 `A8_in_d0.001` | 0 / 0 | 0 / 0 | 0 / 0 | 3.1 m, 28° (exits 16–41 s) | 0.88–0.93 | 0/8, loiter 1/8 | `H_A8in_0.1` |
| A8 | 0.1% | m2 `A8_lo_d0.001` | 8 / 4 | 0 / 0 | **8 / 4** | 0.40 m, 12.9°, 2.7–4.4 m | 0.73–0.97 | loiter 7/8 | `H_A8lo_0.1` |
| A8 | 0.1% | m1's A4 0.1% controller as an A8 (zero biases) | 2 of 2 run | 2 of 2 | 2 of 2 | identical to A4, bit for bit | 0.98 | — | `E_A4asA8_0.1` |
| A8L | 0.05% | m2 `A8L_in_d0.0005` | 8 / 6 | 6 / 4 | **8 / 6** | 0.20 m, 11.7°, 0.6–2.9 m | 0.51–0.91 | in place 6/8, loiter 8/8 | `H_A8L_0.05` |
| A8L | 0.1% | m2 `A8L_in_d0.001` | 7 / 4 | 6 / 2 | 7 / 4 | 0.29 m, 15.4° (seed 9001 at 99.6 s); hard 8006 sinks 1.34 m | 0.53–0.66 | in place 5/8, **loiter 8/8** | `H_A8L_0.1` |
| A8L | 0.15% | same, off-design | 0 / 0 | 0 / 0 | 0 / 0 | sinks out at 25–59 s | 0.52–0.56 | not run | `M_A8L_0.15` |
| A8L | 0.2% | same, off-design | 0 / 0 | 0 / 0 | 0 / 0 | sinks out at 15–27 s | 0.53–0.59 | not run (m2: killed) | `M_A8L_0.2` |

Most failures above are a tilt of 15.3–19° late in the episode (after 90 s), or drift a little over 2 m. The deficits above 0.1% fail by sinking.

### Table 2c: the key controllers at 1 ms and on implementation A (120 s)

Counts are held at 0.5 m / in place / loiter, of 8 fresh and of 6 hard starts.

| Controller, δ | B at 4 ms (Table 2b) | B at 1 ms | Implementation A at 4 ms | Agents' 1 ms claim |
|---|---|---|---|---|
| A4 0.1% (m1) | 8/8/8; 6/5/6 | **8/7/8; 6/6/6** (one drift 2.33 m) (`D_A4_0.1`) | **7/7/7; 6/2/6** (fresh 9002 tilts 15.6° at 39 s; four hard starts drift 2.3–2.7 m) (`X_A4_0.1`) | m1: in place 7/8, loiter 8/8 |
| A4 0.15% (m1's 0.1% controller) | 8/8/8; 5/5/5 | 7/6/7 fresh (one 26.7° at 93 s) (`M_A4_0.15_1ms`) | 7/7/7; 6/6/6 (one fresh start 82° at 15 s) (`XM_A4_0.15`) | — |
| A4L 0.03% (m1) | 8/8/8; 3/3/3 | **0/0/0** fresh: all sink out at 72–111 s (`D_A4L_0.03`) | 6/6/6; 3/3/3 (`X_A4L_0.03`) | m1: 0/8 |
| A8 0.05% (m2) | 7/7/7; 6/6/6 | **8/8/8; 6/6/6** (`D_A8_in_0.05`) | 7/7/7; 5/5/5 (`X_A8_in_0.05`) | m2: 8/8 |
| A8L 0.1% (m2) | 7/6/7; 4/2/4 | **4/3/4; 2/2/2** (sinks to 0.87–1.2 m) (`D_A8L_0.1`) | 6/6/6; 4/4/4 (`X_A8L_0.1`) | not run |

So:
- A4 (free) and A8 (free) keep their results at 1 ms and on the other implementation, to within a start or two.
- Both latched designs lose most of their holds at 1 ms.

### Table 2d: does the hold need the horizontal position? (`N_*`, 8 fresh starts, 4 ms, 120 s)

Here every controller weight on the forward position from spawn is set to zero. This is the one feature the planned swimmer observation (`finned-swimmer-heading-free/v1`) lacks. Counts are held .5 / in place / loiter.

| Controller, δ | Full state | Without the forward position |
|---|---|---|
| A4 0.1% | 8/8/8, drift 0.8–1.5 m | **8/0/0**: depth and attitude still held (0.13 m, 13.4°), but it drifts 6.5–7.6 m |
| A8 0.05% | 7/7/7 | 8/6/8, drift 1.0–2.2 m |
| A8L 0.1% | 7/6/7 | 8/3/8, drift 0.6–4.3 m |
| Cruise 0.5% (40 s, tracks) | 8 tracking | 4 tracking (ratios 0.885–1.089) |

### Table 2e: cruise at 0.27 m/s (m2's controllers, implementation B, 4 ms, 40 s)

"Tracks" counts are of 8 fresh / 6 hard starts.

| Controller (m2 file), δ | Held .5 | Tracks | Speed ratio, fresh (hard) | Worst \|dz\| / tilt, fresh | m2's claim (`docs/investigations/swimmer_hold_2026_12/results/m2_cruise_cells.jsonl`) | Cell |
|---|---|---|---|---|---|---|
| `crC_V0.27_d0`, 0% | 8 / 6 | 6 / 4 | 0.918–1.002 (0.923–1.034) | 0.21 m / 13.4° | 7/8 held, 0.941–1.004: misses | `C_crC_V0.27_d0` |
| `crC_V0.27_d0.0005`, 0.05% | 8 / 6 | 7 / 3 | 0.921–1.016 (0.932–1.074) | 0.25 m / 15.0° | 8/8, one ratio 0.932: misses | `C_crC_V0.27_d0.0005` |
| `crC_V0.27_d0.001`, 0.1% | 8 / 5 | **8** / 4 | 0.964–1.001 (0.945–1.045) | 0.21 m / 13.8° | tracks, 0.965–1.019 | `C_crC_V0.27_d0.001` |
| `crC_V0.27_d0.003`, 0.3% | 8 / 6 | **8 / 6** | 0.992–1.035 (0.975–1.037) | 0.28 m / 10.0° | 7/8, tilt 21.1°: misses | `C_crC_V0.27_d0.003` |
| `crC_V0.27_d0.005`, 0.5% | 8 / 4 | **8** / 3 | 0.955–1.025 (0.943–1.220) | 0.30 m / 13.5° | tracks, 0.952–1.041 | `C_crC_V0.27_d0.005` |
| `crC_V0.25_d0.003`, 0.3%, 0.25 m/s | 0 / 3 | 0 / 1 | 0.403–1.108 | 1.47 m / 38.7° | 4/8 | `C_crC_V0.25_d0.003` |

| Check | Result |
|---|---|
| 1 ms, 0.1% (`DC_crC_V0.27_d0.001`) | 8/8 fresh track (0.959–1.024); hard 3/6 |
| 1 ms, 0.5% (`DC_crC_V0.27_d0.005`) | 6/8 fresh track (one start leaves the band at 14.4 s, another is outside the speed band); hard 3/6. m2 reported 8/8 at 1 ms on 7001–7008 |
| Implementation A, 0.1% (`XC_crC_V0.27_d0.001`) | 8/8 fresh, 6/6 hard track |
| Implementation A, 0.5% (`XC_crC_V0.27_d0.005`) | **3/8 fresh, 2/6 hard** track (ratios up to 1.23; two fresh starts leave the band at 12.6 and 17.9 s) |
| 120 s instead of 40 s (`C120_*`, 8 fresh) | The 0.1% controller holds the band **0/8** (exits 45–104 s, up to 4.3 m and 74°). The 0.5% controller holds **7/8** (one 16.5° tilt at 114.6 s), ratio 0.977–1.020 |
| Open-loop top speed at δ = 0 (`C_open_*`, 4 fresh starts) | Amplitude 1: **0.288–0.289 m/s**. Published stroke (0.8): **0.232–0.233 m/s**. Both confirm m2 (`docs/investigations/swimmer_hold_2026_12/results/m2_cruise_top.jsonl`: 0.289 and 0.233). Open loop, with no depth feedback, the stroke leaves the 0.5 m band at 24–38 s on 3 of 4 starts even at δ = 0 |
| Controllers at the force limit | 73–97% of steps across the cruise cells |

So cruising at 0.27 m/s, 93% of the top speed, is feasible at δ = 0.1–0.5%, but every searched controller is fragile somewhere: on hard starts, on implementation A, or over 120 s.

### Table 2f: lift with the mantle welded to the world (`docs/investigations/swimmer_hold_2026_12/probe.py`, `docs/investigations/swimmer_hold_2026_12/results/probe.out`)

Setup: S7 fins, scaled gains, δ = 0, 4 ms. Lift is the weld's vertical push on the body with its sign flipped, averaged over 4–10 s. 0.1% of the weight is 27.9 N.

| Pattern (A8-style: amplitude a, bias b) | Complete, B | Complete, A | B at 1 ms | Today's model | Proxy | RECONCILE probe, B / today / proxy (`docs/investigations/swimmer_hold_2026_12/validation/reconcile/out/r5_probe.out`, scaled gains) |
|---|---|---|---|---|---|---|
| Published stroke a = 0.8 (thrust) | 0 N (thrust 451 N) | 0 N (450 N) | — | 0 N (456 N) | 0 N (462 N) | +3.8 / +1.4 / +1.3 N (thrust 449 / 456 / 462 N) |
| Flap amplitude a = +sin φ | +2.4 N | +2.3 N | — | +687 N | +1.4 N | +5.5 / +685 / −0.1 N |
| Flap 0.8 + flap bias +1 | +4.0 N | +3.9 N | +4.4 N | +270 N | +0.4 N | +7.3 / +271 / +1.7 N |
| **Flap 1 + flap bias +1** | **+38.6 N (0.138%)** | **+38.2 N** | **+38.9 N** | +277 N | +3.3 N | **+40.5** / +278 / +4.9 N |
| Flap 1 + flap bias +1 + feather bias −1 | +33.2 N | +33.0 N | — | +257 N | +3.3 N | +35.3 / +258 / +4.9 N |
| Flap bias +1 alone, no stroke | 0 N | 0 N | — | 0 N | 0 N | — |

- **The probe numbers are reproduced** to within 3.8 N, and the two implementations agree to 0.4 N.
- The best simple pattern lifts 38.6 N, 0.14% of the weight. That matches the 0.1–0.15% hold limit.
- The remaining lift needs the full-amplitude stroke clipped at the +1 rad flap target, which makes the up- and downstrokes unequal (amplitude 0.8 with the same bias gives only 4.0 N). It still comes mostly from the added-mass terms: with them removed (the proxy) the same pattern lifts 3.3 N. My reading is that the clipped, unequal stroke keeps the complete added-mass force from averaging to zero; I did not split the force further.
- The latched designs' 1 ms failures are not explained by this lift: it is the same at 1 ms (38.9 N).
- **Gap:** `hold_full/reconcile/RECONCILE.md` does not exist. The probe numbers exist only as `docs/investigations/swimmer_hold_2026_12/validation/reconcile/out/r5_probe.out` and `docs/investigations/swimmer_hold_2026_12/validation/reconcile/out/r5_probe_all.json`, and the review targets the reconcile reproduced (S4: straight 2.21 m, turns ±13.4°) only as `docs/investigations/swimmer_hold_2026_12/validation/reconcile/out/r2_s4.out`. I did not re-run the S4 trials.

### Disagreements, settled by measurement

1. **A8's in-place limit: m2 says 0.05%, m1's A4 holds 0.1%.**
   - A8 contains A4. m1's A4 controller, run as an A8 with zero bias weights, gives bit-identical episodes (`E_A4asA8_0.1`).
   - So A8 holds at least 0.1% in place. m2's 0.1% A8 searches (0/8) fell short because of the search, not the design.
   - No A8 controller found so far does better than A4.
2. **The statue at δ = 0.**
   - m1: 8/8 within 0.37 m. On the new starts: 6/8 fresh and 3/6 hard, failing on tilt (16.6–23.1°) or depth (0.62–0.83 m on hard starts).
   - Neither is wrong. The model has no righting moment and no restoring force at δ = 0, so the start's small angular and vertical velocities decide the outcome.
3. **Latched designs at 1 ms.**
   - The reconcile's latched test was open loop: random amplitudes latched per stroke, 40 s, δ = 0.5%. It agreed to 3–4 cm between 4 ms and 1 ms (`docs/investigations/swimmer_hold_2026_12/validation/reconcile/out/r8_latched_dt_B.out`). m1 found its closed-loop latched controllers fail at 1 ms.
   - Measured: m1 is right. A4L at 0.03% holds 0/8 at 1 ms, and A8L at 0.1% holds 4/8 fresh and 2/6 hard.
   - A latched controller corrects depth only once per 2 s stroke, and it works with almost no spare lift. A small difference in the stroke's average force then accumulates into a sink over 120 s. That is my explanation; I did not measure the per-stroke force difference.
4. **A8-latched loiter at 0.1%.** m2 reported "at least 0.1%, 8/8". Not confirmed: 7/8 fresh, 4/6 hard, and 4/8 at 1 ms. A8L loiters at 0.05% (14/14 at 4 ms; 1 ms not run).
5. **Cruise at 0.3% and 0.5%.**
   - m2 reported that 0.3% misses and 0.5% tracks. On the new starts it is nearly the reverse: the 0.3% controller tracks 14/14, while the 0.5% controller tracks 8/8 fresh, 3/6 hard and 3/8 on implementation A.
   - Each cell's verdict turns on one or two starts.
6. **A4 at 0.15%.** m1 stopped at 0.1% and called 0.2% failed. The 0.1% controller holds 0.15% on 8/8 fresh starts at 4 ms, but not on every hard start, at 1 ms or on implementation A. So 0.1% is the robust limit.

## 3. What changed from today's model

| | Today's model (prior study, `docs/investigations/swimmer_hold_2026_12/PRIOR_STUDY.md`) | Complete model (this judgement) |
|---|---|---|
| Welded lift, flap 1 + bias +1 | 277 N (my probe, scaled gains; the reconcile's probe gives 248 N with shipped gains) | 38.6 N (B), 38.2 N (A) |
| Welded lift, flap a = +sin φ | 687 N | 2.4 N |
| Largest δ held for 120 s | A4 0.75%, A8 1.0% (in place, 8/8) | A4 0.1% (loiter 14/14; in place 13/14); 0.15% not robust |
| Prior controllers on the new starts | A4 0.5%: 8/8 in place, 0.24 m, 6.1°. A8 1%: 8/8, 0.14 m, 7.9° (`P_*_today`, today's model, shipped gains) | Both leave the band within 5.6–8.4 s: worst depth change 8.1 m (A4) and 3.6 m (A8, tilting to 65°) (`P_*_full`) |
| Proxy (prior study) | Nothing held 120 s; 0.3% held for 40 s | The complete model holds 0.1% for 120 s. It keeps more lift at rest than the proxy (38.6 against 3.3 N), because the velocity terms are not deleted, only completed |
| Statue at δ = 0 over 120 s | 8/8 fresh, tilt ≤ 14.5° (`S_0_today`) | 6/8 fresh (tilt to 19.2°) |
| Published stroke speed | 0.268 m/s (study B's figure, quoted by m2; not re-run) | 0.233 m/s; top speed 0.289 m/s at amplitude 1 |
| Cruise at 0.27 m/s | A4 and A8 at 1.0% (`docs/investigations/swimmer_hold_2026_12/PRIOR_STUDY.md` Table 2d) | m2's controllers at 0.1–0.5%, fragile (Table 2e) |
| How controllers hold | Reshape the stroke; at the force limit in 35–45% of steps (`P_*_today`) | Bang-bang reshaping; at the force limit in 95–99% of steps (A4 0.1%, A8 0.05%) |

In short, completing added mass removes about 86% of the best at-rest lift and all of the phase-locked flapping lift. The hold limit falls about seven-fold, from 0.75% to 0.1%. The prior recommendation (δ = 0.5%, and "if the complete model behaves like the proxy, lower δ to 0.3%") no longer works: neither deficit can be held, and the statue leaves the band in 7–9 s at those deficits.

## 4. Recommendation

**Deficit: δ = 0.05%** (`gravcomp = 0.9995`, net weight 13.9 N), if the maintainer wants a hold stage.
- It is half of the robust A4 limit (0.1%).
- m2's A8 controller holds it in place on 13/14 starts at 4 ms, 14/14 at 1 ms and 12/14 on implementation A. A8-latched loiters at it on 14/14 starts at 4 ms.
- The statue leaves the band in 21–23 s, so holding is a real task.
- Record it in KNOWN_ISSUES as a model-limited choice: the largest deficit the model's fins can hold with a margin of two. It is not a density estimate. It sits at the bottom of the literature's 0–1% range, a tenth of its central 0.5%.
- **Why not 0.1%:** that is the measured limit, reached only by a full-state bang-bang controller that sees its horizontal position. A PPO policy will see less and is noisier.
- **Why not 0.5%:** under the complete model it cannot be held. Every controller found leaves the band, and the statue leaves it in 7 s.

**Hold stage: yes.** Add `hold` (legacy number 1) before `locomote` (legacy 2), with `locomote` warm-started from it as on land. Gate it `none/v1` (screens only) until the added-mass PR lands, because the limits above exist only with the complete model and the scaled servo gains.
- With today's model the same δ is trivially easy: the prior study held 0.75%.
- With the shipped gains, m2 measured 4/8 at 0.05% (`docs/investigations/swimmer_hold_2026_12/results/m2_sens.jsonl`).

**What hold means:**

| Parameter | Recommended | Why (measured) |
|---|---|---|
| Command | zero | — |
| Episode | 120 s | Latched controllers and the 0.1% cruise controller fail at 45–117 s; 40 s would pass them |
| Depth band | ±0.5 m about the spawn depth (subtree CoM) | Holding controllers reach 0.1–0.4 m; the statue at 0.05% reaches 5 m |
| Tilt | ≤ 15° | It is the binding bound for most failures: holders peak at 10–15°, failures at 15.3–19°. If PPO misses by small margins, 20° is the first value to try; that is an option, not a measured need |
| Drift | **loiter, ≤ 5 m**, *if* the observation gains a horizontal offset from spawn; otherwise no drift bound | With the forward position, A4 at 0.1% drifts at most 1.5 m on fresh starts but up to 3.1 m on hard ones. Without it, it drifts 6.5–7.6 m (Table 2d). In place (≤ 2 m) fails on 1–4 hard starts even with the full state |
| Verdict | lower confidence bound on the share of episodes held, as the land gates | — |

**Gate kind:** a new `hold_trim/v1` (depth band, tilt, drift), for which the statue is the floor, not the ceiling. As the prior study found, `zero_action_baseline` requires the statue to pass a stance gate, and at any δ > 0 the statue fails within 5–38 s.

**Action design: keep A4, free every 0.1 s, and drop decision 8's premise that "the stroke shape is fixed".**
- The premise is false in practice. A4 with the stroke phase in the observation reshapes the stroke freely: the holding controllers flip amplitude signs on half of all decisions.
- Under the complete model the reshaping is also not an artifact: it is the only thing that holds. Enforcing the fixed shape (latched amplitudes) holds 0.02–0.03% at 4 ms on fresh starts only, and nothing at 1 ms.
- A8 brings no measured gain over A4: its best controller is A4's. A8-latched is better than A4-latched but not timestep-robust.
- **For locomote:**
  - The cruise controllers also reshape and sit at the force limit in 73–97% of steps.
  - The published stroke gives only 0.233 m/s. A 0.27 m/s command needs about 93% of the amplitude, which leaves little authority for keeping depth: hard-start tracking falls to 3–6 of 6.
  - Re-measure the swim speed range and its bars with the complete model before certifying; decision D-D81 (4) already requires this.

**Observation:**
- The planned `finned-swimmer-heading-free/v1` has what the hold needs for depth and attitude: depth offset, heading-frame velocity, angular velocity, projected gravity, and the stroke phase as sin and cos.
- It lacks the horizontal position. Without it, A4 at 0.1% still holds depth and tilt on 8/8 starts but wanders 6.5–7.6 m.
- So add a horizontal offset from spawn (two values, heading frame) to the swimmer schema in PR 3, which is not built yet and touches no land model. Otherwise drop the drift bound.

**Decision 38's neutral-stability test:**
- With δ > 0, each body's net weight δ·m·g acts at its own CoM. The sum acts at the animal's CoM, which is 0.264 m behind the root and 0.005 m above it at the spawn pose.
- Pitch torque about the root at any attitude: 3.68 N·m at 0.05% (7.35 N·m at 0.1%).
- Roll torque about the root at a held 10° roll: 0.013 N·m at 0.05%. That fails the "at most 1e-9 N·m about the root" test.
- About the CoM, both stay zero. Restate the test about the CoM.

## 5. Caveats

- **Every limit is a lower bound on what the controller class can do,** not a physical limit. The searches were small (5–12 CMA-ES generations, 2–3 search starts), and results are not monotone in δ. For example, m1's 0.05% A4 controllers hold in place on fewer starts than its 0.1% controller does at 0.1%.
- **The controllers read the full simulator state.** No PPO policy was trained. A policy without the forward position loses the drift bound (Table 2d).
- **The holds are bang-bang, at the actuator limit in 95–99% of steps.** That is the model's authority being used to the full, not a stroke. If actuator effort is penalised, or the 1800 N·m limit is lowered, the limit will fall.
- **Individual starts are chaotic.** Counts move by one or two between start sets, harnesses, timesteps and implementations. Treat a single 7/8 or 8/8 as a sample, not a property.
- **The tilt bound decides most failures.** Many failing episodes tilt to 15.3–19° after 90 s while depth is still held.
- **The two implementations agree** (statue to 0.1 mm, welded lift to 0.4 N, counts within one or two starts). But both use the same Lamb coefficients and MuJoCo's quasi-steady ellipsoid forces.
  - The review calls those coefficients upper-end values. How the limits move with them was not measured.
  - Hovering-lift mechanisms that MuJoCo does not model (unsteady vortex lift) could make the real animal far more capable. None of this describes the extinct animal.
- **Not run:**
  - shipped fins;
  - A8-latched at 1 ms at 0.05%;
  - 1 ms and implementation A checks of the failing cells;
  - currents, pushes and longer episodes;
  - a loiter by slow circling (study A's "swim to hold depth" approach was not searched under the complete model);
  - the S4 trials (taken from the reconcile's `docs/investigations/swimmer_hold_2026_12/validation/reconcile/out/r2_s4.out`).
- **`RECONCILE.md` is missing.** The reconcile agent's validation is only in its `out/` files.
- **The literature:** no cirrate density has been measured (`docs/investigations/swimmer_hold_2026_12/LITERATURE.md`).

## 6. Decisions for the maintainer

1. **Deficit.**
   - (a) **0.05%, provisional, recorded as model-limited. Recommended.**
   - (b) 0.1%: the measured limit, with no margin.
   - (c) 0.02–0.03%: more margin, and the statue still leaves the band at 26–38 s. The searched controllers there were weaker, so the margin is unproven.
   - (d) 0: exactly neutral, with no hold stage (D-D81 (3) as written). At δ = 0 the statue still fails 120 s on tilt on 2/8 fresh starts.
   - (e) Keep the prior study's 0.5%. It cannot be held under the complete model.
2. **When.**
   - (a) **Set δ in the swimmer-physics PR together with the added-mass helper and the scaled gains, screens only until then. Recommended.** δ = 0.05% means nothing without the complete model.
   - (b) Set δ now on today's model. That makes hold trivially easy and the training meaningless.
3. **Hold stage.**
   - (a) **Add `hold` (legacy 1) before `locomote` (legacy 2). Recommended** if (1a), (1b) or (1c).
   - (b) No hold stage; grade hold only through `locomote`'s zero-command episodes.
4. **Hold definition and gate.**
   - Band: 0.25 m, **0.5 m (recommended)** or 1.0 m.
   - Tilt: **15° (recommended)** or 20°.
   - Drift: in place 2 m, **loiter 5 m (recommended, with decision 7a)**, or none (with 7b).
   - Episode: 40 s, 60 s, or **120 s (recommended)**.
5. **Gate kind.**
   - (a) **A new `hold_trim/v1` with the statue as the floor. Recommended.**
   - (b) An existing stance kind plus a statue exception in `zero_action_baseline`.
6. **Action design.**
   - (a) **A4, free every 0.1 s, as planned. Recommended.** Record that the stroke shape is not fixed and that, under the complete model, reshaping is what holds.
   - (b) A4 with amplitudes latched per stroke. It enforces decision 8's premise, but holds only 0.03% and fails at 1 ms.
   - (c) A8 (a new action version). No measured gain.
   - (d) A8-latched. Loiters at 0.05% at 4 ms, fails at 1 ms at 0.1%.
7. **Observation.**
   - (a) **Add a horizontal offset from spawn (heading frame) to `finned-swimmer-heading-free/v1` in PR 3. Recommended.**
   - (b) Leave it out and gate depth and tilt only.
8. **Decision 38's test.**
   - (a) **Restate it about the CoM. Recommended.**
   - (b) Keep it about the root, on a δ = 0 copy of the model.
9. **Locomote under a deficit.**
   - (a) **Keep 0.27 m/s as a provisional upper speed and re-baseline the swim bars after the added-mass PR. Recommended.** Cruise works at 0.1–0.5% for 40 s on fresh starts, but the top speed is only 0.289 m/s.
   - (b) Lower the top command to about 0.25 m/s now. The one 0.25 m/s controller searched did worse (0/8 fresh), so this is not shown to help.
10. **Re-measurement.**
    - (a) **After the added-mass PR, re-run these limits with `docs/investigations/swimmer_hold_2026_12/harness.py` on the repository's helper, including 1 ms and hard starts, before certifying either stage. Recommended.**
    - (b) Rely on PPO screens only.

## Files and reproduction

Everything is in `/tmp/claude-0/s/614504503704/scratchpad/marine_nb/hold_full/judge/`:
- `docs/investigations/swimmer_hold_2026_12/harness.py`: the harness (plants B, A, today's model with scaled or shipped gains; dry-model measurement; latching; `#noxf` option). `python3 docs/investigations/swimmer_hold_2026_12/harness.py <tasks.jsonl> <out.jsonl>`.
- `docs/investigations/swimmer_hold_2026_12/tasks.py`: wrote the main task queues `docs/investigations/swimmer_hold_2026_12/results/q0.jsonl`–`q2.jsonl`.
- `docs/investigations/swimmer_hold_2026_12/results/q3*.jsonl` and `docs/investigations/swimmer_hold_2026_12/results/q4*.jsonl`: the follow-up queues: no-position runs, statue checks, 0.15% and 0.2% margins, A4-as-A8.
- `docs/investigations/swimmer_hold_2026_12/probe.py`: the welded-lift probe; output in `docs/investigations/swimmer_hold_2026_12/results/probe.out` and `docs/investigations/swimmer_hold_2026_12/results/probe.json`.
- `docs/investigations/swimmer_hold_2026_12/analyze.py`: aggregates `docs/investigations/swimmer_hold_2026_12/results/r*.jsonl` (758 episodes) into `docs/investigations/swimmer_hold_2026_12/results/summary.json` and `docs/investigations/swimmer_hold_2026_12/results/summary.txt`.
- `docs/investigations/swimmer_hold_2026_12/controllers/A4asA8_d0.001.json`: m1's 0.1% A4 controller embedded in A8.
- `docs/investigations/swimmer_hold_2026_12/results/repro_m1_7001_7005.json`: the reproduction check on m1's starts.

Run from `/home/user/mesozoic-labs` with `PYTHONPATH=/home/user/mesozoic-labs OMP_NUM_THREADS=1`. At most three worker processes were used. All have finished.
