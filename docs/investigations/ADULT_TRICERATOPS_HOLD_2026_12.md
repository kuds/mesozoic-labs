# Adult Triceratops hold at six headings

> **Status note (2026-12-24):** everything below was measured on physics r1. Physics r2 (decision D-D87) rebuilt the
> animal to the evidence-based proportions of an adult. At zero torque the new body passes the same six-heading test on
> all 40 calibration and all 80 independent seeds. Its limit on the settling force is 1.54 body weights, up from 1.4.
> The other limits are unchanged. The regression tests use other constant commands on it. The
> [review of the new body](../reviews/TRICERATOPS_ADULT_PROPORTIONS_2026_12.md#standing-at-zero-torque) has the current
> values.

Adult Triceratops was the last legged model evaluated only at its
training heading. All nine now use `hold_quality_heading/v1` for holds.
The [adult limits](../../configs/triceratops_horridus/anatomical/hold.toml)
remain distinct from the [robot limits](../../configs/triceratops_horridus/robot/hold.toml).
This change extends the [quadruped checks](QUADRUPED_HOLD_2026_12.md)
beyond the four migrations named in D-D74.

Across 1,440 scripted trials, all 720 zero-torque episodes passed.
The other 720 trials tested three constant commands. Each command
failed certification. The wrist command still earned a mean return
of 1499.11, slightly above 1499.09 for zero torque on the same seeds.

## Why rotating the adult matters

The animal and its reference heading rotate together. The adult observes
no world heading. Its [pyramidal friction cone](../../environments/shared/tests/test_friction_cone.py)
still gives contacts a preferred set of directions in the world frame.
Turning by a quarter turn preserves those directions. A diagonal turn
can change drift even when the motor commands are identical.

On reset seed 3044, we repeated the same foreleg commands in two
[measured trials](../../environments/shared/tests/test_quadruped_hold_gates.py).
Both trials lasted ten seconds with all four feet loaded throughout the
scored hold. The only failed criterion was displacement at 45°.

| Heading | Displacement | Lightest leg | Least pad coverage | Result |
| --- | ---: | ---: | ---: | --- |
| 0° | 24.35 mm | 23.61% | 66.67% | Pass |
| 45° | 28.75 mm | 23.56% | 66.67% | Fail |

## What counts as a pass

The selected checkpoint and its frozen normalization file run on the same
40 seeds at −90°, −45°, 0°, 45°, 90° and 180°. At each heading, at least
38 episodes must reach step 1000 and mean return must reach 900. All
[per-heading checks](../../environments/shared/curriculum/stance_gate_v2.py)
must pass. The [six-heading decision](../../environments/shared/curriculum/stance_heading_gate.py)
counts a seed as clean only if all six episodes were clean. At least 37
of 40 seeds must qualify to reach the one-sided 95% lower bound of 0.80.
The notebook’s zero-torque preflight checks the 0° panel only.

We kept the adult's 100 Hz control loop, 75-step settling interval and
925-step scored window. The previous 16% minimum for each leg, 25 mm
horizontal displacement limit and 1.4 body-weight settling peak still
apply. All four quadrupeds now limit contact between legs to 2% of
scored substeps, touch without floor support to 5% of scored steps,
non-leg floor load to 2% and change in yaw to 25°.

Each adult foot has [three ellipsoid pads](../../environments/triceratops_horridus/anatomical/env.py).
For each foot, the recorder counts a pad as loaded on a step when it
carries more than 0.1 N in at least half the substeps. We average across pads
and scored steps, then use the lowest of the four foot averages.
An otherwise stable zero-torque hold can leave a particular pad unloaded
for the whole window. A separate minimum on each pad would reject it.
The provisional 40% coverage minimum requires an average of 1.2 loaded
pads per foot. That rules out balancing on one pad for the entire hold,
with room below the 1.43-pad calibration minimum. It allows brief periods
on one pad. The adult has no box sole for a corner or tilt check.

## Calibration and independent check

We used MuJoCo 3.10.0, adult physics r1, reset noise 0.02 and zero
torque on all 26 motors. The calibration seeds were 3042–3081. The
independent seeds were 3082–3161. The first five rows give the worst
value across the panel and all six headings.

| Measurement | Calibration | Held out | Limit |
| --- | ---: | ---: | ---: |
| Lowest share of leg load | 22.07% | 21.72% | ≥16% |
| Lowest pad coverage per foot | 47.57% | 42.56% | ≥40% |
| Displacement (mm) | 10.38 | 10.34 | ≤25 |
| Settling peak (body weights) | 1.1231 | 1.1526 | ≤1.4 |
| Yaw change (degrees) | 0.949 | 1.480 | ≤25 |
| Clean seeds | 40/40 | 80/80 | |
| 95% lower bound | 0.928 | 0.963 | ≥0.80 |

## Constant commands

We replayed the same measured trials under the old 0° decision and
the new six-heading decision. The controls use normalized commands,
held constant from reset, with all unspecified motors zero.

- **Wrist** applies −0.10 to `right_fore_carpus_torque`.
- **Shoulders** applies +0.90 to shoulder abduction and +0.65 to
  shoulder pitch on both forelegs.
- **Shoulders and wrists** applies +0.90 to abduction, +0.61 to pitch
  and −0.20 to the carpus on both forelegs. This is the command from
  the seed 3044 comparison above.

| Control | Full episodes | Mean return | Old 0° clean episodes | Old limits at all six, clean seeds | New clean seeds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wrist | 240/240 | 1499.11 | 40/40 | 40/40 | 3/40 |
| Shoulders | 240/240 | 1489.11 | 36/40 | 25/40 | 0/40 |
| Shoulders and wrists | 240/240 | 1488.83 | 32/40 | 25/40 | 25/40 |

The middle comparison applies the old limits at all six headings to
separate the effect of rotation from the new per-foot checks. Only
the 0° column describes the previous protocol. Each decision requires
at least 37 clean seeds.

- **Wrist** kept all four feet down throughout every scored window. The
  lightest leg carried at least 21.89% of the total leg load. On seed
  3042 at 0°, only one right front pad carried any load during the
  scored steps. The old limits accepted all 40 seeds even when applied
  at six headings. Coverage alone rejected 222 of 240 episodes, leaving
  three clean seeds.
- **Shoulders** missed the coverage minimum in every trial. Drift
  exceeded 25 mm in four of 40 episodes at 0° and 15 of 40 at each
  diagonal. The old rule already rejected the 0° panel.
- **Shoulders and wrists** cleared the pad criterion in every trial.
  Drift exceeded 25 mm in seven episodes at 0°, 13 at −45° and 12 at
  45°. Fourteen trials exceeded the settling force limit. Some failed
  both checks. The 0° panel already failed, but testing all six headings
  exposed seven more seeds with a failure.

## Training and reproduction

The limits are provisional. These scripted runs establish feasibility
and reproduce failure modes. No learned policy was certified. Rewards,
physics, observation and action interfaces, and the 11M-step budget are
unchanged. Historical one-heading reports retain their original meaning.
For a compatible checkpoint, repeat selection starting at seed 2042
and certification starting at seed 3042. Keep `models/handoff_choice.json`,
the selected checkpoint and normalization file, `stance_heading_report.json`
and `stance_heading_panel_selected.csv` together.

From the repository root, run both zero-action panels and the regression
tests for the wrist and diagonal examples. These diagnostics produce no
checkpoint selection record.

```bash
python -m environments.shared.scripts.stance_gate_report \
  --species triceratops_horridus --embodiment anatomical --zero-action \
  --seed 3042 --episodes 40 --out-dir /tmp/adult-hold
python -m environments.shared.scripts.stance_gate_report \
  --species triceratops_horridus --embodiment anatomical --zero-action \
  --seed 3082 --episodes 80 --out-dir /tmp/adult-held-out
python -m pytest environments/shared/tests/test_quadruped_hold_gates.py \
  environments/shared/tests/test_stance_heading_report.py \
  environments/shared/tests/test_gait_recorder.py
```
