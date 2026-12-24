# Water inertia, station keeping and cruise with the operating swimmer

12 December 2026 · MuJoCo 3.10.0 · Python 3.12 · NumPy 2.3.5

*Note, 23 December 2026:* every number here belongs to the body of commit `5394b859`. The scripts load the current model, whose [proportions changed](../../reviews/NANAIMOTEUTHIS_PROPORTIONS_2026_12.md) that day, so check out that commit to repeat them. On the new body the cruise controller passes none of its 14 starts, and `sat_share` still counts from the old limit of 1,800 N·m.

The [swimmer](../../../examples/nanaimoteuthis_haggarti/README.md) now solves for the acceleration
of the surrounding water at every step. These runs use the same solver as the steering pilot,
fin coefficients (0.5, 0.25, 0.5, 1, 0), scaled gains, ±1,800 N·m actuator limits and net weight
of 0.05% in still seawater. The 13.9 N load is a modeling choice based on lift capacity.
The tests assess internal physical consistency and timestep sensitivity. Fossil evidence cannot
establish the actual stroke, speed or in-water weight of this animal.

## Force balance and integration

The swimmer has 58 generalized velocities. Each fluid ellipsoid contributes water inertia
through the Jacobian of its local velocity. The solver also projects the acceleration from frame
motion at fixed generalized velocities. This keeps the velocity forces already supplied by MuJoCo.
The native split step uses the updated inertia for acceleration and integration. The implicit
velocity derivative remains MuJoCo's own, so discrete trajectories can still change with timestep.

[Independent tests](../../../environments/shared/tests/test_swimmer_hydrodynamics.py) check a spinning
sphere in ideal flow against the analytic half-displaced-mass result and reconstruct the acceleration
reaction on every swimmer degree of freedom by differencing local velocities. They also check a 10°
roll about the center of mass, dry stepping, the home pose, actuator parameters and the mantle IMU.
To read acceleration at a decision boundary, call `solver.forward(data)`. A native forward pass
alone reconstructs the dry inertia.

In the [six 12 s trials](../../../examples/nanaimoteuthis_haggarti/validation.json), straight
travel measured 2.117 m at 4 ms and 2.115 m at 1 ms. Turns reached ±9.90° and ±9.92° respectively.
The steering pilot therefore uses ±4° starts and goals with a one-second yaw disturbance up to
±200 N·m. The scripted controller passed all 60 signed goal/start/disturbance cases at 4 ms.
The most demanding 8° turn with a late opposing push also passed at 1 ms.

## Speed and turning without feedback

[Stroke measurements](strokes.jsonl) start level at rest. The study's four amplitudes produce
a new set of joint targets every 0.1 s over 40 s. Each row below averages 10–40 s, along the
starting axis for speed and with heading unwrapped for turn rate. These trials use the study's
discrete control timing. The 12 s benchmark instead updates the ramped stroke every physics step.

| Stroke | 4 ms | 1 ms | Depth and tilt over 40 s |
| --- | ---: | ---: | --- |
| Zero | 0.001 m/s | 0.001 m/s | Left the depth band after 22.0 s at both steps |
| Half amplitude | 0.137 m/s | 0.136 m/s | Within limits |
| 80% amplitude | 0.233 m/s | 0.233 m/s | Within limits |
| Full amplitude | 0.289 m/s | 0.289 m/s | Left the depth band after 34.6 and 34.5 s |
| Full reverse | −0.302 m/s | −0.303 m/s | Within limits |
| Opposing strokes | 5.05°/s | 5.06°/s | Within limits, moving backward at about 0.08 m/s |

The provisional 0.27 m/s command consumes about 93% of the observed forward speed at full
amplitude. Full stroke alone loses depth. Opposing strokes retain turning authority but also
translate the animal.

## Feedback across the same 14 starts

[Episode records](panel.jsonl) use the full-state controllers and measurement code from the
[original investigation](../swimmer_hold_2026_12/README.md). The adapter in [recheck.py](recheck.py)
replaces the experimental plant with the operating solver. Each controller runs on eight fresh
starts (9001–9008) and six harder starts (8001–8006) at both timesteps. The 28 sets of metrics at
4 ms exactly reproduce the archived values for `H_A4_0.05` and `C_crC_V0.27_d0.0005`.

Both tasks require depth within ±0.5 m and tilt at most 15° at all 0.1 s samples. Hold also
requires horizontal drift at most 5 m throughout 120 s. Cruise requires a mean speed within
5% of 0.27 m/s over seconds 10–40 along the starting heading. The last column counts starts
meeting the same criteria at both timesteps.

| Task | 4 ms | 1 ms | Both |
| --- | ---: | ---: | ---: |
| Hold | 13/14 | 13/14 | 12/14 |
| Cruise | 10/14 | 12/14 | 10/14 |

None of the 56 runs raised a physics warning. At 4 ms, hold seed 9004 drifted 8.00 m,
compared with 1.54 m at 1 ms. At 1 ms, hold seed 8006 tilted 20.57°. The identical hold
totals mask different failures. At least one actuator reached its torque limit in 95.5–97.7%
of the physics steps in each hold run. Saturation alone does not distinguish success from failure.

All cruise runs met the depth and tilt limits. At 4 ms, seeds 9002, 8002 and 8005 fell below
the speed band, and 8006 exceeded it. At 1 ms, seeds 8005 and 8006 exceeded the band. In
particular, 8005 went from 0.252 to 0.291 m/s with the same controller. Retain the timestep,
seed and signed speed error when investigating the control loop.

These are full-state controller checks. They do not certify a learned policy, the planned
heading and speed panel, or robustness to different weights. Rerun both timesteps when
changing the fluid coefficients, servo gains, force limits or stroke timing.

## Reproduce

From the repository root with the test dependencies installed, use the commands below.
The worker count affects elapsed time only. Compare JSON values with a tolerance across
platforms, especially for long feedback runs.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
D=docs/investigations/swimmer_hydrodynamics_2026_12
python -m examples.nanaimoteuthis_haggarti.validate --output /tmp/swim-4ms.json
python -m examples.nanaimoteuthis_haggarti.validate --timestep-factor 0.25 --output /tmp/swim-1ms.json
python "$D/strokes.py" > /tmp/strokes.jsonl
python "$D/recheck.py" --workers 3 > /tmp/panel.jsonl
python -m pytest -q environments/shared/tests/test_swimmer_hydrodynamics.py \
  environments/shared/tests/test_open_water_reference.py environments/shared/tests/test_marine_training.py \
  environments/shared/tests/test_cephalopod_surfaces.py docs/investigations/swimmer_hold_2026_12/test_added_mass.py
```

### Trace a specific start

The [diagnostics command and trace fields](../../../examples/nanaimoteuthis_haggarti/README.md#diagnose-motion-and-replay-a-failure)
cover both the controller panel and the heading pilot. Repeat `--case` to select starts. Without it
the same 56 cases run in their original order. With `--trace-dir` the output rows also list the first
time each criterion failed. The recorder measures the integrated pose in separate MuJoCo data and
checks its verdict against the frozen judge. The original scores and pass criteria are unchanged.

| Case | 4 ms | 1 ms |
| --- | --- | --- |
| Hold 9001 | Pass | Pass |
| Hold 9004 | Drift first exceeded 5 m at 106.0 s | Pass |
| Hold 8006 | Pass | Tilt first exceeded 15° at 21.7 s |
| Cruise 8005 | 0.252 m/s, below the band | 0.291 m/s, above the band |

Hold 9004 at 4 ms ended 7.33 m forward and 3.19 m left of the start while staying within both
trim limits. In cruise 8005 the speed errors have opposite signs. Inspect the paired traces before
changing the speed target or torque limit. These measurements identify the missed condition and
when it occurred. They do not isolate a cause.

### Separate feedback from the timestep

[Replay the saved targets](replay_targets.py) to see how the solver responds to the same commands.
This restores the original start. Study traces hold each recorded four-angle target for
0.1 s. Hold traces marked `target_timing: stroke_phase` hold the recorded amplitudes
for 0.1 s and regenerate targets on the replay timestep after checking the original angles.
The controller cannot change its response during this replay. An early exit can be replayed
through its last complete interval. At least one interval is required. A partial replay reports
its duration, cannot pass and has no cruise speed verdict. An action interrupted by a physics
fault has no closing sample and is excluded. Use a fresh output directory per sequence.
After running the diagnostics command above, run the following from the repository root
with Matplotlib installed.

```bash
D=docs/investigations/swimmer_hydrodynamics_2026_12
for ms in 4 1; do
    PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python "$D/replay_targets.py" \
        "/tmp/swimmer-panel/cruise-8005-${ms}ms.json" "/tmp/fixed-from-${ms}ms"
done
```

Add `--record-forces` to `recheck.py` with `--trace-dir`, or to `replay_targets.py`
for historical targets. Replaying a trace that already includes water forces records
them automatically. The [swimmer reports guide](../../../examples/nanaimoteuthis_haggarti/README.md#swimmer-reports)
explains the force conventions and how to compare episodes and strokes.

| Cruise 8005 target sequence | 4 ms replay | 1 ms replay |
| --- | --- | --- |
| Recorded at 4 ms | 0.2516 m/s | 0.2529 m/s |
| Recorded at 1 ms | 0.2894 m/s | 0.2914 m/s |

For this start the mean speed changed by at most 0.0021 m/s across a row, compared with
0.0399 m/s when feedback could change the targets. Both replays of the first sequence fell below
the speed band and both replays of the second went above it. This makes the controller's response
to small state differences worth investigating. It does not establish the origin of those differences
or predict what happens at other starts.

## Roundoff and the timestep (2026-12-14)

Appended on 14 December 2026 with MuJoCo 3.10.0, Python 3.13 and NumPy 2.5.3 on an Intel Xeon with
AVX-512, where NumPy's OpenBLAS 0.3.34 selects its SkylakeX kernel. The sections above are unchanged.
[roundoff_ensemble.py](roundoff_ensemble.py) repeats two hold starts with the solver's added inertia
multiplied by 1 + ε and the moving-frame bias unchanged. A relative change of 1e-15 to 1e-14 is a
few units in the last place, about the size of a difference between BLAS kernels or platforms.
ε = 0 is the [panel.jsonl](panel.jsonl) replay, with the same values to the printed precision. That
column is itself one roundoff draw and depends on the kernel: with `OPENBLAS_CORETYPE=Haswell`, 9004
at 4 ms and ε = 0 passes with 1.143 m. Passing cells give the largest horizontal drift. Failing
cells give the limit exceeded. Six of the eight tilt failures also drifted beyond 5 m, and two of
them, 8006 at 1 ms with ε = 1e-15 and 1e-14, also left the ±0.5 m depth band.

| Start | Step | ε = 0 | 1e-15 | −1e-15 | 3e-15 | 1e-14 | −1e-14 | Passed |
| --- | --- | --- | --- | --- | --- | --- | --- | ---: |
| 9004 | 4 ms | Drift 7.997 m | 1.867 m | 1.575 m | 1.121 m | 1.152 m | 1.402 m | 5/6 |
| 9004 | 1 ms | 1.537 m | 1.630 m | 1.473 m | 1.463 m | 1.154 m | 1.025 m | 6/6 |
| 8006 | 4 ms | 2.637 m | 1.980 m | Tilt 28.08° | 2.251 m | 2.929 m | Tilt 21.89° | 4/6 |
| 8006 | 1 ms | Tilt 20.57° | Tilt 20.55° | Tilt 20.58° | Tilt 20.55° | Tilt 20.54° | Tilt 20.54° | 0/6 |

Seed 9004 fails only in the unperturbed 4 ms run. Its 8.00 m drift, set against 1.54 m at 1 ms in
the sections above, is a roundoff outlier, not a timestep effect. Seed 8006 differs consistently
between the steps: every 1 ms run tilts past 15°, while four of six 4 ms runs pass. With
`--open-loop`, the same perturbations change the 12 s open-loop validation metrics above 1e-6 by
at most 9.1e-13 relative. That largest change is 5.6e-17 m in the locked trial's 61 µm second-half
displacement, and every other such metric changes by less than 1e-13 relative. The metrics that
symmetry makes zero, about 1e-16, can change by more than their own size, but every metric changes
by less than 5e-14 absolute. The sensitivity belongs to the closed loop, not to the solver.

The panel's hold totals, 13/14 at each step and 12/14 at both, are therefore single draws. One run
per start and timestep cannot separate a timestep effect from roundoff. Pass fractions over a few
perturbed replicates per start can. A difference that persists across replicates, as for 8006,
still justifies re-running gates at 1 ms. For hold, this follows up the question the cruise 8005
replays left open: the controller's response to small state differences is large enough to
change verdicts. These runs use one archived controller. Learned policies may be more or less
sensitive.

The 24 hold episodes take about 10 CPU minutes, or 4 minutes with four workers. The open-loop
trials take about 5 s per value of ε. Put negative values of ε after `--`.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
D=docs/investigations/swimmer_hydrodynamics_2026_12
python "$D/roundoff_ensemble.py" --workers 4 > /tmp/roundoff.txt
python "$D/roundoff_ensemble.py" --open-loop --workers 4 -- 1e-15 -1e-15 3e-15 1e-14 -1e-14
```
