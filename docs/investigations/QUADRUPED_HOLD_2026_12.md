# Six-heading hold checks for Brachiosaurus and Dibothrosuchus

> **Status note (2026-12-24):** the adult Triceratops in the table of brief weight shifts is physics r1. Physics r2
> (decision D-D87) rebuilt it to the [evidence-based proportions of an adult](../reviews/TRICERATOPS_ADULT_PROPORTIONS_2026_12.md).
> On the new body the elbow input is 0.35. The other three models are unchanged.

On 2026-12-12 both anatomical models moved from `reward_and_length/v1` to
`hold_quality_heading/v1` under [decision D-D74](../BEHAVIOR_RECIPES_PLAN.md).
The old rule let three successive batches of 40 episodes advance training
when every episode ended at step 950 of 1000. It also let a stationary
controller carry almost no weight on one leg. Both failures are reproduced
in the [regression tests](../../environments/shared/tests/test_quadruped_hold_gates.py).

## What qualifies a hold

The selected checkpoint and its frozen normalization statistics are tested
on the same 40 seeds at −90°, −45°, 0°, 45°, 90° and 180°. Each heading
must pass the existing floor-contact checks, including at least 38 complete
episodes and the species' existing mean reward minimum. A seed counts as
clean only when the hold is clean at **all six headings**. At least 37 of
40 seeds must qualify to meet the one-sided 95% lower bound of 0.80.
The six rotations of one seed count as a single observation for this bound.

Training uses 40 episodes per evaluation with repeatable seeds. Reward and
length alone cannot advance the curriculum. Checkpoint selection runs on
its own grid before certification. A previous reward-based verdict remains
historical. A compatible checkpoint needs a fresh six-heading evaluation
before it can serve as a certified parent. The changed gate and stage
configuration digests leave the task, rewards, physics, policy interface
and 11M-step budget unchanged.

## Calibration

We recorded zero-action holds in MuJoCo 3.10.0 on Brachiosaurus physics r7
and Dibothrosuchus physics r4, with reset noise 0.05. Seeds 3042–3081 supplied
the calibration measurements. Seeds 3082–3161 supplied an independent check.
The table gives the worst value across all seeds and headings in each panel.

| Measurement | Brachiosaurus calibration | Held out | Limit | Dibothrosuchus calibration | Held out | Limit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Lightest leg's share of leg load | 15.49% | 16.02% | ≥12% | 12.42% | 12.01% | ≥9% |
| Net horizontal displacement | 27.67 mm | 19.74 mm | ≤111 mm | 2.50 mm | 3.03 mm | ≤10 mm |
| Peak settling force in body weights | 1.004 | 1.004 | ≤1.16 | 1.121 | 1.144 | ≤1.29 |
| Registered support coverage | 100% | 100% | ≥98% | 30.31% | 29.04% | ≥19.6% |
| Clean seeds across all headings | 40/40 | 80/80 | | 40/40 | 80/80 | |
| Lower confidence bound | 0.928 | 0.963 | ≥0.80 | 0.928 | 0.963 | ≥0.80 |

We used the [Triceratops robot's margins](../../configs/triceratops_horridus/robot/hold.toml)
on each species' own measurements. Multiply the lightest share by 0.8 and
round down to a whole percent. Multiply the largest displacement by four
and round up to a millimetre. Add 15% to the peak force and round up to
0.01 body weights. The first ten steps allow for spawning. Steps 10–99
measure settling and steps 100–999 measure the hold, following the
[stance audit](STANCE_HACK_AUDIT_2026_10.md#51-the-candidate-blocks).

A loaded shin can contribute to leg load. We therefore require each foot
to average at least 0.98 loaded support shapes per step across the hold.
Brachiosaurus has one registered sole per foot. Dibothrosuchus has one
pad and four digits, giving a coverage threshold of 0.98 / 5. This average
allows individual toes to lift. It cannot guarantee contact on every step.

- [Brachiosaurus](../../configs/brachiosaurus_altithorax/anatomical/hold.toml)
  has ellipsoid soles. The audit's 10° excess-tilt limit admits the measured
  worst window means of 3.784° in calibration and 3.783° on held-out seeds.
- [Dibothrosuchus](../../configs/dibothrosuchus_elaphros/anatomical/hold.toml)
  has box pads. Its worst mean corner lift was 0.62 mm in calibration
  and 0.70 mm held out, within the audit's 5 mm limit. The worst mean
  absolute fore-aft centre of pressure was 0.651 pad half-lengths in
  calibration. Adding 15% to the unrounded value and rounding up to 0.01
  gives 0.75. The held-out maximum was 0.662.

## Failure controls

Each controller held the indicated normalized `fr_knee_act` action constant
with all other actions zero, using the calibration seeds and headings.
All 480 episodes reached step 1000. Both controllers retained over 99% of
their respective zero-action return. Replaying the 0° batch three times
through the previous curriculum manager advanced both models.

| Model | Knee action | Mean return | All four legs down throughout the scored window | Highest share on the lightest leg | Clean seeds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Brachiosaurus | −0.20 | 1747.70 | 138/240 | 7.37% | 0/40 |
| Dibothrosuchus | −0.02 | 2495.32 | 240/240 | 6.86% | 0/40 |

The minimum load check rejected every episode. The Dibothrosuchus pressure
check also rejected every episode, even though the animal maintained
four-leg contact. These are scripted controls. The limits remain provisional
until tested on learned policies. No training run was certified here.

## Reproduction

From a checkout with the project dependencies installed, run the zero-action
reports outside a training directory. The held-out report is a diagnostic.

```bash
for species in brachiosaurus_altithorax dibothrosuchus_elaphros; do
  python -m environments.shared.scripts.stance_gate_report --species "$species" \
    --embodiment anatomical --zero-action --seed 3042 --episodes 40 \
    --out-dir "/tmp/hold-calibration/$species"
  python -m environments.shared.scripts.stance_gate_report --species "$species" \
    --embodiment anatomical --zero-action --seed 3082 --episodes 80 \
    --out-dir "/tmp/hold-held-out/$species"
done
python -m pytest environments/shared/tests/test_quadruped_hold_gates.py
```

The test uses seed 3042 at −90° for both real failure controls. It also
checks the 37 versus 38 completion boundary and a grid where every heading
passes on its own but four different seeds fail across the grid.

## Brief weight shifts

A one-second shift can straddle two fixed blocks. The
[sliding diagnostics](../TRAINING_ARTIFACT_PRESENTATION.md#hold-over-one-second)
also check each intervening start. The following controls use the existing
Hold recipes and MuJoCo 3.10.0. All four episodes passed their current checks.

| Model | Reset and heading | Normalized input | Lightest leg in a sliding second | Whole-hold minimum required |
|---|---|---|---:|---:|
| Brachiosaurus | 3042, −90° | Right front knee −0.20 | Left rear 6.07% | 12% |
| Dibothrosuchus | 3042, −90° | Right front knee −0.02 | Right front 5.60% | 9% |
| Adult Triceratops | 3083, +90° | Right front elbow +0.40 | Left rear 12.24% | 16% |
| Triceratops robot | 3069, 0° | Zero input with the standing guide | Left rear 16.08% | 17% |

The knee inputs hold at full amplitude from 2 to 3 seconds after settling.
The elbow input holds from 2.5 to 3.5 seconds. Each has a 0.1-second ramp
on either side. Other controls remain zero. The adult's fixed blocks read
16.29%, missing most of the dip. The robot's dip starts at the first scored
step even with zero input.

On Brachiosaurus the right side carried 50.5% in the weakest second. The
right front and left rear legs together carried only 17.0%. On Dibothrosuchus
the right front pad stayed loaded. Its centre of pressure averaged 0.999 pad
half-lengths from centre in the lightest second. The worst pressure window
began 0.03 seconds later and scored 1.000. The whole-hold reading was 0.610.
These controls demonstrate what the measurements detect. Establish how
often learned policies do this before treating a dip as a failure.

Run the [regressions](../../environments/shared/tests/test_quadruped_hold_gates.py)
with `python -m pytest environments/shared/tests/test_quadruped_hold_gates.py`.
