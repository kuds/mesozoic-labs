_Written in a session scratch directory on 2026-12-07/08 and moved here on 2026-12-08. File paths that point to files kept in this folder were rewritten to their repository paths (see README.md, "Where the files came from"). Paths that were not rewritten point into that scratch directory: the files or folders they name were not kept, or were split up (README.md lists what was left out)._

# A heavier-than-water "hold" for the *Nanaimoteuthis* swimmer: judgement of the two controller studies and the literature report

2026-12-07. Repository `/home/user/mesozoic-labs` at `c358118`. The task named `331b68f`, but the swimmer files are the same at both commits (`git diff 331b68f HEAD -- examples/nanaimoteuthis_haggarti` is empty). I edited, committed and pushed nothing there, and `git status` is clean. My scripts and outputs are in `/tmp/claude-0/s/614504503704/scratchpad/marine_nb/hold/judge/`.

Terms:
- **δ (deficit):** every gravity-compensated body gets `gravcomp = 1 − δ`. δ is the animal's weight in water divided by its weight in air.
- **Held at b:** for the whole episode, the worst |depth change| of the mantle subtree's centre of mass (CoM) is at most b, and the worst tilt (angle of the mantle's up axis from vertical) is at most 15°.
- **In place:** held at 0.5 m, and the CoM never drifts more than 2 m horizontally from where it started.
- **S7 fins:** the fin fluid coefficients from review item S7. They are the primary model throughout.
- **Study A:** the cascade-controller study. **Study B:** the CMA-ES search study.

## 1. Verdict

**Yes: in today's model the swimmer can hold while slightly heavier than water, with the four-value action, at the deficit the literature supports.** But this rests on the missing added-mass term more than anything else in the marine plan.

With the S7 fins and controllers that read the full simulator state, the swimmer at δ = 0.5% stays within 0.25 m of its start depth, within 6° of level, and within 0.72 m of its spot. It does so on all 8 fresh starts for 120 s using A4, the four-value action of decision 8. The same controller also holds on the shipped fin coefficients.

How far each design goes:

| Design | Held in place, steady for 120 s | Held for 40 s only |
|---|---|---|
| A4 | up to 0.75% | up to 1.0% |
| A8 | up to 1.0% | — |
| A6p, A6f, A8 | — | 0.5 m band (not always in place) at 1.25%; all three leave the band before 120 s |

Nothing holds 1.5% or 2%.

**Cruising still works** at the largest held deficits:
- A4 and A8 at 1.0%: speed ratio 0.97–1.02 after 10 s, worst depth change at most 0.21 m, tilt at most 11.4°.
- A6p at 1.25%: speed ratio 0.97–1.02 after 10 s, worst depth change at most 0.21 m, tilt at most 9.4°.

**Two measured facts weaken this.**

1. **A4 does not keep the stroke shape fixed.** With a decision every 0.1 s and the stroke phase in view, A4 holds by reshaping the stroke: the controllers chatter between decisions during the downstroke and, at 0.5–1%, keep a fin actuator at its 1800 N·m limit in 33–40% of physics steps. Keeping the stroke shape fixed was the point of choosing amplitudes in decision 8.
2. **Most of the lift at rest comes from the fins' velocity-only added-mass forces.** I zeroed those forces, the same proxy that fixed the stroke shape in decision 8. Then:
   - with the body welded in place, the lift of every fin pattern falls from 250–675 N to under 4 N;
   - every controller from both studies sinks;
   - controllers searched again under the proxy hold in place only for 40 s, up to 0.3–0.5%, and nothing held for 120 s;
   - cruising at 0.5% still works under the proxy.

**So hold is a real task and worth planning.** Its deficit limit, and whether trim biases are needed, can only be settled once added mass (review S1) is implemented.

## 2. Confirmed table

### How I re-ran it

**Harness.** One independent harness (`judge/jh.py`) drives both studies' controllers unchanged, through adapters.
- **Plant:** `examples/nanaimoteuthis_haggarti/model.xml` with `gravcomp = 1 − δ` on every gravity-compensated body and the S7 fin coefficients `[0.5, 0.25, 0.5, 1.0, 0.0]` on both blades.
- **Stroke and control target:** a decision every 0.1 s, held for 25 physics steps of 4 ms, as `BaseDinoEnv._step_body` does. The control target is computed once per decision.
- **Metrics:** sampled at every decision boundary, after `mj_forward`. They are:
  - worst |dz| of the mantle subtree CoM;
  - worst tilt;
  - horizontal CoM drift at the end and its maximum;
  - mean |action| over the design's own components;
  - the share of physics steps with any actuator at its ±1800 force limit;
  - the first time the 0.5 m band is left.

**Harness validation, on the studies' own start conditions:**
- Study B's A4 1% cell reproduces exactly: 6/6/6, 0.230 m, 12.9°, 1.66 m.
- Study A's A8 hover 0.5% cell reproduces to within the effect of reading the state after `mj_forward`: 6/6/6, 0.198 m, 12.9° against 12.6°, 0.51 m against 0.50 m.

**Start conditions.** Neither study used any of these.

| Set | Seeds | Roll and pitch | Yaw | Every hinge | Root linear velocity, per axis | Root angular velocity, per axis |
|---|---|---|---|---|---|---|
| Fresh | 7001–7008 | U(±3°) | U(±180°) | U(±0.04 rad) | U(±0.005 m/s) | U(±0.005 rad/s) |
| Hard | 8001–8006 | U(±6°) | as fresh | U(±0.06 rad) | U(±0.02 m/s) | U(±0.01 rad/s) |

- 40 s cells use all 8 fresh starts.
- 120 s cells use 7001–7004; the three 120 s cells marked "8/8" also used 7005–7008.

**Every number in Tables 2a–2e is my own re-run.** The only exception is the last column of 2a and 2b, which quotes what each study claimed.

### Table 2a: holding in place (zero command, 40 s, S7 fins, 8 fresh starts)

For δ ≤ 0.75%, study B's searches for A6p, A6f and A8 all returned A4's controller with zero bias gains. Their numbers are therefore A4's; only mean |a| is lower, because the zero biases count in the average.

Abbreviations: "act. at limit" is the share of physics steps with any actuator at its force limit; "B (120 s search)" is study B's controller searched on 120 s episodes.

| δ % | Design | Controller (study) | Held .25 / .5 / 1.0 m (of 8) | In place | Worst \|dz\| m | Worst tilt ° | Drift at 40 s / max, m | Mean \|a\| | Act. at limit | 120 s, 0.5 m band held | Study's claim |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | any | zero action | 8/8/8 | 8/8 | 0.15 | 4.0 | 0.23 / 0.23 | 0 | 0 | — | B: 6/6/6 |
| 0 | A8 | A: hover | 8/8/8 | 8/8 | 0.19 | 6.9 | 0.52 / 0.52 | 0.48 | 0.01 | — | A: 6/6/6 |
| 0.1 | A4 (= every B design) | B | 8/8/8 | 8/8 | 0.15 | 7.9 | 1.24 / 1.46 | 0.59 | 0.12 | — | B: 6/6/6 |
| 0.1 | A8 | A: hover | 8/8/8 | 8/8 | 0.20 | 6.9 | 0.37 / 0.50 | 0.49 | 0.00 | — | A: 6/6/6 |
| 0.2 | A4 (= every B design) | B | 6/8/8 | 8/8 | 0.27 | 9.5 | 1.11 / 1.11 | 0.68 | 0.34 | — | B: 6/6/6 |
| 0.2 | A8 | A: hover | 8/8/8 | 8/8 | 0.21 | 6.9 | 0.39 / 0.65 | 0.52 | 0.00 | — | A: 6/6/6 |
| 0.3 | A4 (= every B design) | B | 8/8/8 | 8/8 | 0.12 | 6.1 | 1.35 / 1.53 | 0.68 | 0.17 | — | B: 6/6/6 |
| 0.3 | A8 | A: hover | 8/8/8 | 8/8 | 0.21 | 7.0 | 0.42 / 0.57 | 0.57 | 0.00 | 4/4 | A: 6/6/6 |
| 0.4 | A8 | A: hover | 8/8/8 | 8/8 | 0.17 | 7.0 | 0.34 / 0.60 | 0.64 | 0.00 | 4/4 | A: 6/6/6 |
| 0.5 | A4 (= every B design) | B (40 s search) | 8/8/8 | 8/8 | 0.17 | 12.2 | 1.69 / 1.69 | 0.79 | 0.33 | **0/4, leaves at 63 s** | B: 6/6/6; at 120 s leaves at 89–105 s |
| 0.5 | A4 | B (120 s search) | 8/8/8 | 8/8 | 0.21 | 5.9 | 0.67 / 0.68 | 0.81 | 0.37 | **8/8** (worst 0.21 m, 5.9°, 0.72 m) | B: holds 120 s on 4 starts |
| 0.5 | A8 | A: hover | 8/8/8 | 8/8 | 0.19 | 13.1 | 0.51 / 0.62 | 0.69 | 0.00 | **0/4, leaves at 60 s (tilt 21°)** | A: 6/6/6, tilt 12.6°, "pitch still creeping" |
| 0.55 | A8 | A: hover | 0/0/0 | 0/8 | 0.21 | 19.5 | 0.65 / 0.65 | 0.71 | 0.00 | — | A: 0/0/0 |
| 0.75 | A4 (= every B design) | B | 8/8/8 | 8/8 | 0.21 | 9.0 | 0.93 / 0.93 | 0.85 | 0.38 | **8/8** (worst 0.22 m, 10.8°) | B: not tested at 120 s |
| 1.0 | A4 (= A6f) | B | 7/8/8 | 8/8 | 0.26 | 13.4 | 1.64 / 1.64 | 0.91 | 0.40 | 0/4, leaves at 58 s | B: 6/6/6; leaves at 54–68 s |
| 1.0 | A6p | B | 8/8/8 | 6/8 | 0.15 | 8.1 | 2.04 / 2.08 | 0.77 | 0.45 | **3/4: one start diverged at 47 s (6.6 m, 94°)** | B: 6/6/6; holds 120 s on 2 starts |
| 1.0 | A8 | B | 8/8/8 | 8/8 | 0.13 | 6.6 | 1.20 / 1.21 | 0.70 | 0.47 | **8/8** (worst 0.17 m, 10.4°) | B: 6/6/6; holds 120 s |
| 1.25 | A4 | B | 1/6/6 | 0/8 | 0.43 | 19.1 | 3.82 / 3.82 | 0.93 | 0.50 | — | B: 1/6/6, i.e. 6/6 at 0.5 m |
| 1.25 | A6p | B | 8/8/8 | 7/8 | 0.21 | 11.1 | 1.92 / 2.13 | 0.89 | 0.48 | 0/4, leaves at 85 s | B: 6/6/6; leaves at 90–113 s |
| 1.25 | A6f | B | 7/8/8 | 8/8 | 0.27 | 14.7 | 1.89 / 1.93 | 0.80 | 0.52 | **0/4, leaves at 46 s (39°)** | B: 5/6/6; not tested at 120 s |
| 1.25 | A8 | B | 2/8/8 | 2/8 | 0.45 | 9.9 | 2.63 / 2.66 | 0.80 | 0.46 | 2/4 | B: 0/6/6; leaves at 77 s |
| 1.5 | A4 (= A6f) | B | 7/7/7 | 0/8 | 0.22 | 15.1 | 5.68 / 5.68 | 0.93 | 0.46 | — | B: 5/5/5 |
| 1.5 | A6p | B | 0/4/5 | 0/8 | 0.74 | 16.5 | 2.81 / 2.82 | 0.88 | 0.50 | — | B: 1/2/3 |
| 1.5 | A8 | B | 0/0/3 | 0/8 | 3.08 | 17.0 | 3.65 / 3.69 | 0.79 | 0.51 | — | B: 1/2/3 |
| 2.0 | every design | B | 0/0/0, tilt 18–54° | 0/8 | 0.18–1.81 | 18.0–53.5 | 2.3–6.7 | 0.78–0.93 | 0.33–0.59 | — | B: 0/0/0 |

**Largest δ held in place on all 8 starts, S7 fins:**

| Design | 40 s | Steady for 120 s |
|---|---|---|
| A4 | 1.0% | 0.75% |
| A6p | 1.25% at 0.5 m (7/8 in place); in place on all 8 only to 0.75%, which is A4's controller | below 1.0%; 0.75% only through A4's controller |
| A6f | 1.25% | 0.75%, only through A4's controller (its own 1.25% controller fails at 46 s) |
| A8 | 1.0% at every band; at 0.5 m up to 1.25% | 1.0% |

Study A's slow, smooth A8 hover is the gentlest controller: actuators at the force limit in at most 1% of steps, against 12–52% for study B's controllers. It reaches 0.5% at 40 s and 0.4% steady.

### Table 2b: study A's swimming controllers (they hold depth only by moving 4–12 m)

| Design and controller | Largest δ with the 0.5 m band on all 8 starts | Next step up | Travel at that δ | Study's claim |
|---|---|---|---|---|
| A4 vectoring | **0.25%**: 4/8/8, 0.41 m, 7.5° | 0.3%: 1/7/8 | 11.6 m | A: 0.2%, and 5/6 at 0.25% |
| A6p vectoring | 0.3%: 8/8/8, 0.19 m, 9.1° | 0.4%: 6/7/8 | 12.3 m | A: 0.3% |
| A6f cruise-hold | **0.6%**: 7/8/8, 0.26 m, 8.6° | 0.7%: 6/6/8 | 11.1 m | A: 0.5%, and 5/6 at 0.6% |
| A8 give-and-take | 0.6%: 5/8/8, 0.28 m, 7.3° | 0.7%: 0/6/8 | 9.0 m (32 m after 120 s) | A: 0.6% |

At δ = 0, A6p vectoring fails (2/2/8 of 8) because it swims with nothing to hold. Study A reported this, and it is confirmed.

### Table 2c: robustness

Values are the number of starts that held the 0.5 m band.

| Controller | δ | 40 s, fresh | 120 s | Hard starts (of 6) | Stroke recomputed every 4 ms | Shipped fins | Fins' velocity-only added mass zeroed |
|---|---|---|---|---|---|---|---|
| B A4, 120 s search | 0.5% | 8/8 | 8/8 | 5/6 | 7/8 | 8/8; 4/4 at 120 s | 0/8 |
| B A4 | 0.75% | 8/8 | 8/8 | 6/6 | 5/8 | 7/8 | — |
| B A4 | 1.0% | 8/8 | 0/4 | 6/6 | 8/8 | 4/8 | 0/8 |
| B A8 | 1.0% | 8/8 | 8/8 | 6/6 | 8/8 | 0/8 | 0/8 |
| B A6p | 1.0% | 8/8 | 3/4 | 5/6 (one diverged: 3.5 m, 64°) | 8/8 (in place 0/8) | 0/8 | 0/8 |
| B A6p | 1.25% | 8/8 | 0/4 | 6/6 | 6/8 | 0/8 | 0/8 |
| A A8 hover | 0.5% | 8/8 | 0/4 | 6/6 | 8/8 | 0/8 (0.4%: 8/8; 0.2%: 8/8/8) | 0/8 (also 0/8 at 0.3%) |
| A A8 give-and-take | 0.6% | 8/8 | 4/4, but drifts 32 m | 4/6 | 8/8 | 0/8 | 0/8 |
| B A6p, re-searched on shipped fins | 0.5% / 1.0% | — | — | — | — | 8/8 / 0/8 | — |

**Off-design deficit.** Study B's controllers have no integral term, so each one is tuned to its own δ.

| Controller | Holds the 0.5 m band at | Fails at |
|---|---|---|
| A4 0.5%, 120 s search | 0.25% (8/8) | 0 (it rises 0.78 m), 0.75% (2/8), 1% |
| A8 1% | 0.75% and 1.1% (8/8) | 0, 0.5% (6/8), 1.25% (0/8) |
| A4 1% | 0.75% (8/8) | 0.5% (5/8), 1.1% (5/8) |

Study A's cascade learns the deficit through its integral term, so one gain set covers 0–0.5%. A ±10% mass randomisation changes the effective deficit by ±10% (0.45–0.55% at δ = 0.5%), which is inside this tolerance.

### Table 2d: cruise check (0.27 m/s straight for 40 s, 8 fresh starts)

The speed ratio is the mean CoM speed along the spawn heading from 10 s to 40 s, divided by 0.27 m/s.

| Controller | δ | Fins | 0.5 m band held | Speed ratio, 10–40 s | Worst \|dz\| m | Worst tilt ° | Worst heading error ° | Study's claim |
|---|---|---|---|---|---|---|---|---|
| B A6p cruise | 1.25% | S7 | 8/8 | 0.967–1.018 | 0.21 | 9.4 | 6.1 | B: 0.991–1.017, ≤ 0.20 m, ≤ 11.7°, ≤ 7.2° |
| Judge's A4 cruise | 1.0% | S7 | 8/8 | 0.967–0.996 | 0.17 | 6.5 | 10.1 | — |
| Judge's A8 cruise | 1.0% | S7 | 8/8 | 0.978–1.017 | 0.21 | 11.4 | 11.1 | — |
| Judge's A4 cruise | 0.5% | S7 | 7/8 | 0.771–1.008 | 0.63 | 14.4 | 30.3 | — |
| A A8 `CruiseTrack` | 0.6% | S7 | 8/8 (5/8 at 0.25 m) | 1.056–1.067 | 0.48 | 6.6 | 0.4 | A: 1.056–1.069, 0.764 m on one start |
| B A6p cruise | 1.25% | shipped | 5/8 | 0.881–0.988 | 0.64 | 12.1 | 10.9 | — |
| Judge's A4 cruise, searched under the proxy | 0.5% | added mass zeroed | 8/8 | 0.937–1.015 | 0.12 | 8.5 | 9.4 | — |
| Every S7-tuned cruise controller | 0.5–1.25% | added mass zeroed | 0/8 | −0.42–0.69 | 3.6–6.7 | 38–47 | — | — |

Notes on Table 2d:
- I searched the "judge's" cruise controllers with study B's `cruise.py`: 25 generations, population 12, search starts 101 and 102, warm-started from the hold controller.
- The 0.5% A4 cruise lost heading on one start (30°). It comes from a single 25-generation search, so this is not a limit; the 1% A4 cruise controller holds on all 8 starts.
- Study A's speed ratio above 1 is its speed loop overshooting. Over the last 10 s the ratio is 1.003–1.041.

### Table 2e: the fins' velocity-only added-mass forces (`am_probe.out`, `am0*.log`, `am0*.out`)

MuJoCo leaves out the acceleration term of added mass and keeps only the velocity-only terms (review S1/S3). Decision 8 used zeroing the fins' `geom_fluid[6:12]` as the test for artifacts (`physics/sw_am.py`); I applied the same proxy here.

**Lift and pitch moment with the mantle welded, averaged over 4–10 s.** The free-body column is the CoM rise in 10 s at δ = 0.

| Pattern | S7: lift N / pitch moment N·m (+ = nose down) / free-body rise m | Added mass zeroed: lift N / pitch moment N·m / free-body rise m |
|---|---|---|
| Published stroke a = 0.8 (thrust 409 → 439 N) | 0 / +4 / +0.07 | 0 / +4 / −0.01 |
| A4 flap amplitude a = +sin φ (phase-locked) | **+675** / −711 / +2.33 | **−4** / +4 / −0.23 |
| Flap 0.8 + flap bias +1 (A6f/A8 lift) | **+251** / −265 / +1.19 | **0** / 0 / −0.19 |
| Flap 0.8 + feather bias −1 (A6p couple) | 0 / **+128** / +0.12 | 0 / **+2** / +0.01 |
| Flap 0.8 + double-frequency feather a = sin φ (A4 couple) | 0 / +139 / +0.07 | 0 / +136 / −0.06 |

The 1% deficit is 279 N.

**Controllers searched under the proxy.** These used study B's search, 20 generations each.

| Controller | 40 s, 8 fresh starts | 120 s |
|---|---|---|
| A4 at 0.3% | 8/8/8, in place 8/8, 0.18 m, 10.7° | 2/4 (leaves at 63 s) |
| A4 at 0.5% | 0/8/8, in place 6/8 | 0/4 (leaves at 62 s) |
| A4 at 1.0% | 0/0/0 | — |
| A8 at 0.3% | 5/8 at 0.5 m | — |

**Controllers do not transfer between the two physics.** The proxy-searched A4 at 0.3% fails with the S7 terms (0/0/0, up to 3.4 m, 55°), and every S7-tuned controller sinks under the proxy.

### Disagreements, settled by measurement

1. **Can A4 hold in place?**
   - **Study A says no**, at any deficit, because A4 "makes no measurable vertical force or pitch moment" at rest. **Study B says yes**, to 1.25%.
   - **Measured: yes**, to 1.0% for 40 s (8/8) and 0.75% for 120 s (8/8). Study A measured only amplitudes held constant through a stroke: its controllers average the state over one 20-decision stroke, and its probes apply constant a. At constant amplitude, A4 indeed gives at most 2 N of lift.
   - A controller that changes a within the stroke makes up to 675 N with the body welded. On the free body at δ 1%, a = +sin φ raises the animal 0.97 m in 10 s (`a4_free_probe.out`).
   - Study B's 1% controller follows the published upstroke and then switches the flap target between about ±0.4 and ±0.6 every 0.1 s through the downstroke. The mean flap target is +0.23 (`waveforms.out`). In effect it adds a flap offset that A4 nominally lacks.
2. **Limits.** Study A found 0.5–0.6%; study B found 1.0–1.25%. Study B's controllers are better, so study A's limits are limits of its controllers, not of the designs: its A8 hover fails at 0.55% on tilt (19.5°) while depth is still within 0.21 m. But 40 s overstates how long anything holds:
   - every 1.25% controller leaves the band before 120 s;
   - so do study B's 40 s-searched A4 controllers at 0.5% and 1%, and study A's A8 hover at 0.5%.
   Steady limits: A4 0.75%, A8 1.0%, A6p below 1.0%.
3. **Which design is best.**
   - **Study A said only A8 hovers. That is wrong:** all four designs hold in place at 1.0% for 40 s.
   - **Study B called A6p best.** It holds the band at 1.25%, but not for 120 s, and at 1% one start diverged at 120 s and one hard start diverged at 40 s.
   - **Measured best:** A8, which holds 1.0% steadily, at every band, with tilt at most 6.6°.
   - **Below 0.75%** the bias designs add nothing: every search returned A4's controller.
4. **Shipped fins.** Both studies' findings hold up, and limits fall to about 0.5%. In addition, study B's 120 s A4 controller holds 0.5% on the shipped fins for 120 s.
5. **Corrections, study A:**
   - Its swimming limits are a step higher on fresh starts: A4 vectoring 0.25% (it reported 0.2%), and A6f 0.6% (it reported 0.5%).
   - Its A8 0.5% hover is not steady over 120 s.
   - Its code bug (`CruiseHold`'s A4 pitch-sign guard) did not affect any reported row.
6. **Corrections, study B:**
   - A4 at 1.25% fails on 2 of 8 fresh starts (tilt 19.1°), so A4's 40 s limit is 1.0%.
   - A6p at 1% is not steady.
   - A6f's own 1.25% controller leaves the band at 46 s.
   - A4 holds 0.75% for 120 s, which study B did not test.
   - Study B did not report that its controllers keep an actuator at its force limit in 12–52% of physics steps.

## 3. What the literature supports for the deficit

These entries come from `docs/investigations/swimmer_hold_2026_12/LITERATURE.md`. **No source was read in full.** The status shown is the literature agent's, and I did not re-fetch the sources.

**No density, weight in water or sinking rate has been measured for any cirrate** (*Opisthoteuthis*, *Grimpoteuthis*, *Cirroteuthis*, *Stauroteuthis*, *Cirrothauma*) or for *Vampyroteuthis*.

**Near neutral (the stronger case for a cirrate-like body):**

| Source | What it says | Status |
|---|---|---|
| Villanueva, Segonzac & Guerra 1997, *Mar. Biol.* 129:113–122, doi:10.1007/s002270050152 | "Neutral buoyancy was confirmed in one individual" (verbatim), *Cirroteuthis* or *Grimpoteuthis*, and passive "umbrella-style drifting" | ABSTRACT ONLY |
| Jacoby et al. 2009, *Aquat. Biol.* 5:13–22, doi:10.3354/ab00117 | *Stauroteuthis* bodies "comprised 92 to 95% water" (verbatim); "most floated passively" | ABSTRACT ONLY; the second quote is a paraphrase |
| Golikov et al. 2023, *Proc. R. Soc. B* 290:20230640, doi:10.1098/rspb.2023.0640 | *Cirroteuthis muelleri* "motionless and drifting" 500–2600 m above the seafloor (verbatim) | ABSTRACT ONLY |
| Hoving & Robison 2012, *Proc. R. Soc. B* 279:4559–4567, doi:10.1098/rspb.2012.1357 | *Vampyroteuthis* has "neutral buoyancy" | ABSTRACT ONLY; paraphrase |

**Slightly heavy:** MBARI's page says *Opisthoteuthis californiana* "parachutes back to the seafloor". This is a popular source, SEARCH SNIPPET ONLY.

**2–4% heavier (muscular squids that swim to stay up, not cirrates):**

| Source | What it says | Status |
|---|---|---|
| Bartol, Mann & Patterson 2001, *J. Exp. Biol.* 204:3639, doi:10.1242/jeb.204.21.3639 | brief squid about 3.4–4.0% | SEARCH SNIPPET ONLY; found by 2 of 3 searches |
| Clarke, Denton & Gilpin-Brown 1979, *J. Mar. Biol. Ass. UK* 59:259–276, doi:10.1017/S0025315400042570 | a squid heavier than 2% "must swim" | SEARCH SNIPPET ONLY |
| Denton & Gilpin-Brown 1961, *J. Mar. Biol. Ass. UK* 41:319–342, doi:10.1017/S0025315400023948 | cuttlefish tissue without the bone is about 4% denser than seawater | ABSTRACT ONLY |
| Kang et al. 2006, doi:10.1111/j.1444-2906.2006.01211.x | *Todarodes* g = 1.029 | UNCONFIRMED |
| Webber & O'Dor (NAFO) | *Illex* 3–4% | UNCONFIRMED |
| arXiv:1702.00814 | "octopus 4% denser" | a modelling assumption, not data |

**The literature agent's own estimate (not published):** with 92–95% water and body fluid like seawater, a cirrate-like body is 0.4–1.1% heavier. That gives a defensible range of **δ = 0 to about 1%, with 0.5% as the central value.** Any sulphate or ammonium substitution would lower it.

The model agrees with this independently: nothing holds 1.5% or 2%, which is the squid range.

Caveat: *Nanaimoteuthis* is known from jaws only, so borrowing cirrate buoyancy is an inference.

The report also corrects `righting/RIGHTING.md` row 10: the "neutral buoyancy" sentence is from Villanueva et al. 1997, not the 2000 *O. grimaldii* paper.

## 4. Recommendation

### Adopt negative buoyancy, provisionally

Adopt **δ = 0.5%**, that is `gravcomp = 0.995` on every gravity-compensated body, in the swimmer-physics PR (PR 2). Record it in KNOWN_ISSUES as an assumption derived from cirrate body composition, since no cirrate density has been measured, with the source statuses above. Re-measure it in the added-mass PR (PR 6).

Why 0.5%:
- It is the literature's central value for a cirrate-like animal.
- It is the largest round deficit that the plan's own action (A4) holds for 120 s with margin. A4 holds 0.75% steadily and 1% for 40 s.
- It holds on the shipped fins as well.
- Cruising holds depth there in both fluid models: S7, and the added-mass proxy.

Why not 1%: it is the literature's ceiling and the model's limit (only A8 is steady). It leaves no margin for added mass (the proxy's limit is 0.3–0.5% at 40 s), for mass randomisation or for a PPO policy that sees less than these controllers do.

If the complete added-mass model behaves like the proxy, **lower δ to 0.3%.**

### Hold gate

| Parameter | Recommended value | Why |
|---|---|---|
| Command | zero | — |
| Episode length | **120 s** | 40 s passes controllers that fail at 46–97 s (study B's 0.5%, 1% and 1.25% controllers; study A's 0.5% hover). At the measured 163 decisions per second, 1200 decisions take about 7 s each |
| Depth band | subtree CoM within **±0.5 m** of spawn | 0.25 m is reachable (A4 at 0.3–0.75%: 8/8) but leaves little give and take for an untuned policy. 1.0 m passes study A's swimmers at 0.5% that fail 0.5 m |
| Tilt bound | **≤ 15°** | holding controllers sit at 6–13°; failing ones run to 19–94° |
| Horizontal drift bound | **≤ 2 m** | without it, swimming 9–12 m away passes |
| Verdict | a lower confidence bound on the share of episodes held, like the land gates | — |

### Action design: keep A4 (decision 8)

- A4 holds the recommended deficit steadily.
- A8 adds margin only near 1%: it holds 1% steadily, with tilt 6.6° against 13.4°.
- A8's cost is a new action version (`fin-stroke-generator/v2`) and breaking the one-value-per-actuator assumptions of decision 8: the mirror symmetry (`environments/shared/symmetry.py:1125`), the episode trace (`reporting/episode_trace.py:272`) and the action labels (`reporting/training_history.py:1628`).
- **Record what A4 really is.** At 0.1 s decisions with the stroke phase in the observation, A4 lets a policy reshape the stroke freely, and the hold controllers do exactly that. Decision 8 rests on "the stroke shape is fixed", which is therefore not enforced.
- If the shape must really be fixed (amplitude held for a whole stroke, or rate-limited), A4 can no longer hold in place. Study A's measurement shows it then only holds by swimming away, up to 0.25–0.3%. A8 with slow biases holds 0.4% steadily (study A's cascade), so the hold would then need A8.

### What changes in D-D81 (`docs/BEHAVIOR_RECIPES_PLAN.md:1580`)

**Clause (3)**
- The swimmer gets two stages: `hold` (legacy number 1, new) and `locomote` (legacy number 2), with `locomote` warm-started from `hold` as on land.
- The reason "nothing makes holding hard … a hold policy would learn to output zero" is replaced by the deficit. Doing nothing now sinks 5.3 m in 40 s at 0.5%, nose down by 35° (`hold_sink/sink.out`).
- Decision 22's fallback (id `swim` for a lone stage 2) is no longer needed, because the swimmer now has the land chain, 1 then 2. PR 4's curriculum check still applies.
- `locomote`'s zero-command episodes ("hover") become a real check, because the statue sinks. The swim profile's provisional bars, "calibrated on the statue (which passes hover and fails cruise)", must be recalibrated: the statue now fails both.
- The hold gate needs a new kind, for example `hold_trim/v1` (depth band, tilt, drift). It must not be one of the stance kinds, because `zero_action_baseline` requires the statue to pass a stance gate (`environments/shared/scripts/zero_action_baseline.py:300-301`: "the statue must PASS: it is the quality ceiling"). For this gate the statue is the floor.
- Notebook cell 13's `BASELINE_STAGE = CHAIN[0].reference` then names the swimmer's hold stage, as on land.

**Clause (4)**
- PR 2 adds `gravcomp = 1 − δ` to every gravity-compensated body. With the same δ on every body, the centre of buoyancy stays at the CoM, so decision 19's neutral stability is kept.
- **Decision 38's test must be restated about the CoM.** At δ = 0.5%, the 139 N net weight acts 0.264 m behind the root. That gives 36.8 N·m of pitch torque about the root at any attitude, and 0.13 N·m of roll at a held 10° roll. About the CoM the torque stays zero.
- "Mass randomisation is cancelled body by body" no longer holds, because each body's net weight is δ·m·g. At ±10% mass the effective deficit stays inside the measured ±0.25% tolerance.
- The `hold` stage is gated `none/v1` (screens only) until PR 6, as `locomote` is. PR 6's re-baseline list gains the hold gate and the deficit limit.

**Clause (5)**
- The swimmer's deliverables become one `hold` and one `locomote`.
- "Every legged model has a hold root" could become "every model".
- The 11-recipe rule stays scoped to legged models.

**Not affected:** D-D82, and the command (depth stays uncommanded; the planned observation already carries the depth offset).

## 5. Caveats

- **Added mass (S1) is the main uncertainty, now measured, not just assumed.**
  - All lift at rest from flap biases and phase-locked flapping comes from the fins' velocity-only added-mass terms.
  - Under the zeroing proxy, re-searched A4 holds only for 40 s up to 0.3–0.5%, and nothing was found that holds for 120 s.
  - Neither variant is the complete model. The limits in §2 are this model's, and PR 6 must re-measure them.
  - Thrust and cruising (depth held by moving) survive the proxy.
- **The controllers read the full simulator state, and no PPO policy was trained.**
  - Study B's controllers use the forward position from spawn, and both studies use the CoM vertical velocity. The planned swimmer observation (`finned-swimmer-heading-free/v1`) has the depth offset and heading-frame velocity but no horizontal position. Without memory, a policy cannot see its drift, so the 2 m drift bound may be hard for PPO unless the observation gains a horizontal offset from spawn (PR 3 is not built yet, so this would not touch land models).
  - Study B's controllers also lean on the 0.1 s decision rate and the phase inputs.
- **Actuator load.** Study B's controllers keep a fin actuator at 1800 N·m in 12–52% of physics steps and chatter between decisions. Review S4 already puts amplitude 1 at 77–86% of the limit.
- **Search budgets are small** (5–35 generations), so every limit is a lower bound. The 120 s checks use 4–8 starts.
- **Narrow deficit tolerance.** Controllers without an integral term are tuned to one δ (about ±0.25%).
- **Shipped fins** lower the limits to about 0.5%.
- **Not tested:** currents, pushes, sideways disturbances (there is no sideways actuator), and episodes longer than 120 s.
- **Literature.** Nothing was read in full. The 1% ceiling and the 0.5% centre are the literature agent's own derivation, and *Nanaimoteuthis* is known only from jaws.
- **None of this describes the extinct animal.** It is all MuJoCo's ellipsoid fluid model.

## 6. Decisions for the maintainer

1. **Negative buoyancy.**
   - (a) Adopt now in PR 2, provisionally, with screens only until PR 6. **Recommended.**
   - (b) Decide after PR 6, keeping D-D81 (3) as written until then.
   - (c) Stay exactly neutral, with no hold stage.
2. **Deficit.**
   - (a) 0.5%. **Recommended.**
   - (b) 0.3%: more margin, and the limit under the added-mass proxy.
   - (c) 1.0%: the literature ceiling; only A8 holds it steadily.
   - (d) Randomise δ over a range. Fixed controllers tolerate about ±0.25%, so a wider range would need δ in the observation or a policy with memory.
3. **Hold stage.**
   - (a) Add `hold` (legacy 1) before `locomote` (legacy 2). **Recommended.**
   - (b) No stage: grade hold only through `locomote`'s hover share, which is now a real check.
4. **Gate thresholds.**
   - Band: 0.25, **0.5 (recommended)** or 1.0 m.
   - Tilt: **15° (recommended)** or 10°.
   - Drift bound: **2 m (recommended)**, 3 m, or none.
   - Episode: 40 s, 60 s, or **120 s (recommended)**.
5. **Gate kind.**
   - (a) A new `hold_trim/v1`, for which the statue is a floor. **Recommended.**
   - (b) A swimmer profile of an existing hold kind, plus a statue exception in `zero_action_baseline`.
6. **Action design.**
   - (a) Keep A4. **Recommended.**
   - (b) A8 as a new action version now, giving margin at 1% at the cost of the per-actuator assumptions.
   - (c) A6p.
   - (d) Enforce a fixed stroke shape on A4 (amplitude held per stroke, or rate-limited). A4 then cannot hold in place, so hold needs (b).
7. **Observation.**
   - (a) Add a horizontal offset from spawn beside the depth offset in the swimmer schema (PR 3).
   - (b) Leave it out, and drop or loosen the drift bound.
8. **Decision 38's test.**
   - (a) Restate it about the CoM. **Recommended.**
   - (b) Keep it at the root, on a δ = 0 copy of the model.
9. **Re-measurement after PR 6.** Re-run the hold and cruise limits with this harness (`judge/`) before certifying either stage: (a) yes, **recommended**; or (b) re-run only the PPO screens.

## Files and reproduction

Everything is under `/tmp/claude-0/s/614504503704/scratchpad/marine_nb/hold/judge/`. Run from the repo root with:

```
cd /home/user/mesozoic-labs && OMP_NUM_THREADS=1 PYTHONPATH=/home/user/mesozoic-labs:/tmp/claude-0/s/614504503704/scratchpad/marine_nb/physics python /tmp/claude-0/s/614504503704/scratchpad/marine_nb/hold/judge/run.py <cells.py> <out.jsonl>
```

- **Harness:** `jh.py` (the model, including the `"S7am0"` proxy, the fresh and hard starts, the adapters for both studies, and the metrics) and `run.py`.
- **Cells:** `cells_repro.py`, `cells_full.py`, `cells_long.py`, `cells_robust.py`, `cells_extra.py`, `cells_l40.py`, `cells_cruise.py`, `cells_am0.py`, `cells_am0b.py`.
- **Outputs:** `repro.*`, `full.*`, `long.*`, `robust.*`, `extra.*`, `l40.*`, `cruise.*`, `am0.*`, `am0b.*`; the tables `table_main.md`, `table_full.md`, `table_long.md`, `table_robust.md` (written by `table.py`).
- **Probes:** `a4_free_probe.py` / `.out`, `am_probe.py` / `.out`, `waveforms.out`.
- **Searches I ran:**
  - cruise: `run_cruise_search.sh`, giving `cruise_A4_d0.005.json`, `cruise_A4_d0.01.json` and `docs/investigations/swimmer_hold_2026_12/controllers/cruise_A8_d0.01.json`;
  - under the proxy: `search_am0.py`, `cruise_am0.py`, `run_am0.sh` and `run_am0b.sh`, giving `am0_A4_d0.003.json`, `am0_A4_d0.005.json`, `am0_A4_d0.01.json`, `am0_A8_d0.003.json`, `am0free_A4_d0.003.json` and `am0cruise_A4_d0.005.json`, each with its `.log`.
- **Study controllers used:** study B's `search/results/final/*.json`, `docs/investigations/swimmer_hold_2026_12/controllers/long120_A4_d0.005.json`, `docs/investigations/swimmer_hold_2026_12/controllers/long120_A4_d0.01.json`, `shipped_A6p_d0.005.json`, `shipped_A6p_d0.01.json` and `cruise_A6p_d0.0125.json`; and study A's `cascade/controllers.py`, with the gains from its reproduce section.
