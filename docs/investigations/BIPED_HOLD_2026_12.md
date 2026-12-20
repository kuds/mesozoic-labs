# Six-heading hold checks for Allosaurus and the Compsognathus robot

On 2026-12-12 the last two touch-based hold checks moved to
`hold_quality_heading/v1` under [D-D74](../BEHAVIOR_RECIPES_PLAN.md).
All five biped models now use the same decision with thresholds
adapted to their feet. The [quadruped measurements](QUADRUPED_HOLD_2026_12.md)
cover the other two changes under that decision.

In 2,160 scripted trials, both models passed every balanced hold
(1,440 episodes). Both could also keep their feet down for a full
episode while shifting most of their weight onto one leg. The new
checks rejected all 480 uneven holds. The remaining 240 trials tested
Allosaurus without active balance. It fell every time.

*Update (2026-12-14).* Physics r3 stands the Allosaurus on position
servos. Without active balance it now passes all 240 trials
([servo hold](ALLOSAURUS_HOLD_SERVOS_2026_12.md)).

## Brief load and pressure shifts

On 2026-12-20 we compared scripted controls across all five bipeds.
Two Compsognathus cases show why the [worst second](../TRAINING_ARTIFACT_PRESENTATION.md#hold-over-one-second)
is useful alongside the episode score. Both kept both feet down for
1,000 steps on seeds 23042–23045 at all six headings.

| Control relative to zero action | What the existing checks saw | What the worst second showed |
|---|---|---|
| Robot, left hip roll −0.08 throughout | Both load checks failed despite retaining 99.9% of the return. | The lighter leg carried about 33% of the load. |
| Anatomical, ramp both toe actions from zero to −0.49 over steps 601–700 and hold | The mean pad CoP score was about 0.59, inside the 0.70 limit. | Mean CoP reached the toe edge (+1.00) with the pad loaded throughout. |

The robot's load split is the first candidate for a reward trial. For
anatomical feet, a penalty that ignores unloaded pads can reward lifting
them. Use the existing unloaded score of one in any such trial. Keep these
measurements diagnostic until matched training seeds improve the targeted
behavior across headings and in Locomote. Keep [T. rex Arm M](TREX_HOLD_MST1.md)
separate. Its reward uses the whole foot, including the digits.

## What counts as a pass

The same 40 reset seeds run at −90°, −45°, 0°, 45°, 90° and 180°. The
animal and its heading reference turn together. Each heading must pass
the [floor-contact checks](../../environments/shared/curriculum/stance_gate_v2.py),
including at least 38 complete episodes and the existing mean reward
minimum. A seed counts as clean only if all six episodes are clean.
The [one-sided 95% lower confidence bound](../../environments/shared/curriculum/stance_heading_gate.py)
must reach 0.80, which requires at least 37 of the 40 seeds. Counting
the rotations as independent trials would overstate confidence.

All five bipeds require both feet to bear weight during at least 98% of
the scored steps. The lighter leg must carry at least 40% of the total
leg load across the hold and 35% in each complete one-second block.
The recorder sums the normal forces between each leg and the floor.
Additional checks measure the loaded foot surfaces, contact between feet,
touch with no ground load, flight, landings, displacement, turning and
actuator saturation. For Allosaurus and the robot, even one airborne
substep after the 0.1 s spawn grace disqualifies the episode.

## Calibration and independent checks

We tested Allosaurus with an active balance controller and the robot
with zero action. We ran both in MuJoCo 3.10.0 with the configured
reset noise, using seeds 3042–3081 for calibration and 3082–3161 for
an independent check.
The table shows the worst episode at any heading for each physical
measurement. The last two rows summarize each panel.
The 37/40 requirement applies to the certification panel. The 80-seed
check uses the same 0.80 lower bound on a separate set of seeds.

| Measurement | Allosaurus calibration | Held out | Limit | Robot calibration | Held out | Limit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Both feet loaded | 100% | 100% | ≥98% | 100% | 100% | ≥98% |
| Lighter foot, whole hold | 45.470% | 45.150% | ≥40% | 49.999% | 49.999% | ≥40% |
| Lighter foot, worst second | 45.428% | 45.020% | ≥35% | 49.991% | 49.990% | ≥35% |
| Loaded surface coverage | 100% | 100% | ≥80% | 100% | 100% | ≥98% |
| Displacement (mm) | 0.443 | 0.445 | ≤100 | 0.040 | 0.041 | ≤25 |
| Settling width change (mm) | 3.323 | 3.445 | ≤50 | 3.891 | 3.371 | ≤10 |
| Settling peak (body weights) | 1.0023 | 1.0025 | ≤1.5 | 1.0984 | 1.1613 | ≤1.4 |
| Clean seeds | 40/40 | 80/80 | ≥37/40 | 40/40 | 80/80 | ≥37/40 |
| 95% lower bound | 0.928 | 0.963 | ≥0.80 | 0.928 | 0.963 | ≥0.80 |

[Allosaurus](../../configs/allosaurus_fragilis/anatomical/hold.toml)
uses physics r2, reset noise 0.005 and a 100 Hz control loop. Zero action
ended after 86.3 steps on average. None of 240 trials reached the
200-step settling boundary. Peak floor force after the spawn grace
ranged from 4.10 to 10.03 body weights. We used the scripted
[balance controller](../../environments/allosaurus_fragilis/scripts/reference_walk.py)
with walking disabled to check feasibility. It reads simulator state and
drives the motors. The gate uses absolute limits because the passive
control supplies no full-length reference. The 1.5 body-weight ceiling
on settling follows the T. rex check and separates the two controls.
The 100 mm displacement limit is about a quarter of the foot span from
the rear of the pad to the longest toe. Each foot has an ellipsoid pad
and three digits. Every shape must carry load for at least 50% of the
hold, with average coverage of at least 80% per foot. The 10° excess
tilt limit uses the [stance audit's ellipsoid criterion](STANCE_HACK_AUDIT_2026_10.md#51-the-candidate-blocks).

[Compsognathus robot](../../configs/compsognathus_longipes/robot/hold.toml)
uses physics r2, reset noise 0.01 and a 50 Hz control loop. The first
200 steps last four seconds. Zero action is a stable reference. Each
box sole is 100 mm long, so a quarter length permits 25 mm of drift.
The 10 mm limit on settling width change leaves room above the 3.9 mm
measured maximum. Allowing 25% over the measured 1.0984 body-weight
settling peak and rounding up to a tenth gives 1.4. Each sole must carry
load on at least 98% of steps. The box checks require at least 1.5
loaded contacts on average and limit mean tilt to 2°, corner lift to
3 mm and absolute fore-aft pressure offset to 0.70 sole half-lengths.
Across the calibration episodes, mean tilt was at most 0.014°, lift at
most 0.025 mm and offset at most 0.302. Both soles averaged four contacts.

These are provisional limits. The controls establish that both models
can pass. They do not establish the acceptance rate for learned policies.

## Uneven holds

We compared two deliberately uneven holds under both rules using the
same trajectories. The old rule checked the 0° panel during training
and required three consecutive passes. The table compares individual
panels. The five extra old-rule scores are diagnostic comparisons.

| Controller | Full episodes | Mean return | Largest share on the lighter foot | Old panels passing | New clean seeds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Robot, uneven | 240/240 | 2994.52 | 33.37% | 6/6 | 0/40 |
| Allosaurus, uneven | 240/240 | 1942.88 | 30.67% | 6/6 | 0/40 |

The robot holds a normalized left hip roll command of −0.08 with all
other actions zero. It retained 99.89% of its balanced mean return of
2997.82. Both feet remained loaded throughout all 240 scored windows.
Only the overall and one-second load limits rejected the trials.

**Reward update, 2026-12-20.** The [robot test](../../environments/compsognathus_longipes/tests/test_training_env.py)
also presses the soles together above the floor. Both touch sensors fire.
At the time of this study the survival reward paid in full. The revised
reward requires floor force and pays zero in this case. The independent
recorder and Hold check still flag the contact.

The [Allosaurus uneven controller](../../environments/allosaurus_fragilis/scripts/audit_hold.py)
ramps a 0.475 shift into the reference's planned weight allocation
without moving its planned foot positions. We measured loads directly
from floor contacts. Both feet stayed down in all 240 scored windows.
Every trial missed both load limits and failed the checks for individual
contact shapes and average coverage. All six panels met the old
touch-duty criteria, including the 0° panel used during training.

## Migration and reproduction

The December 12 gate migration preserved training rewards, physics,
policy interfaces and 11M-step budgets. The robot's recovery profiles
reproduced byte for byte at that revision.
A historical pass retains its original meaning. To qualify a compatible
checkpoint under the new check, rerun checkpoint selection and the
post-stage evaluation. Keep `models/handoff_choice.json`, the selected
checkpoint and normalization file, `stance_heading_report.json` and
`stance_heading_panel_selected.csv`. The default selection grid starts
at seed 2042 and the certification grid at 3042. The notebook's zero-action
preflight checks the 0° cell only.

Run the diagnostic controls from the repository root. The audit uses
the same floor recorder and judge as certification. It produces no
checkpoint selection record. The robot regression test below applies
the uneven command at seed 3042. The two robot reports use zero action.

```bash
for control in zero balance uneven; do
  python -m environments.allosaurus_fragilis.scripts.audit_hold \
    --controller "$control" --seed 3042 > "/tmp/allo-$control.json"
done
python -m environments.allosaurus_fragilis.scripts.audit_hold \
  --controller balance --seed 3082 --seeds-per-panel 80 > /tmp/allo-held-out.json
python -m environments.shared.scripts.stance_gate_report \
  --species compsognathus_longipes --embodiment robot --zero-action \
  --seed 3042 --episodes 40 --out-dir /tmp/robot-hold
python -m environments.shared.scripts.stance_gate_report \
  --species compsognathus_longipes --embodiment robot --zero-action \
  --seed 3082 --episodes 80 --out-dir /tmp/robot-held-out
python -m pytest environments/shared/tests/test_biped_hold_gates.py \
  environments/allosaurus_fragilis/tests/test_hold_audit.py \
  environments/compsognathus_longipes/tests/test_training_env.py
```
