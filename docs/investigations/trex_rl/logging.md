# T. rex reward accounting and cruise warnings

A training plot could overstate the value of a mixed rollout. The T. rex
only emits lean, stagger and centre-of-pressure terms when their weights
are active. The logger averaged each over those steps alone. It also
omitted the fall charge, which the simulator adds after species reward
assembly. The post-training quality report omitted tracking and counted a
stand-only component only in episodes emitting it.

The rollout and dashboard changes reuse the Velociraptor implementation
at `b8622e20` and the shared accounting in #737. The shared helper
`with_terminal_reward` computes `reward_termination` as raw reward
less every reported component on an unsuccessful termination. A success
or time limit pays no charge. This residual could mask a missing component.
The test therefore checks each simulator step independently using the
configured penalty and checks the logged charge against it. Rollout
means use all steps, evaluation means all episodes. The scalar,
optimizer and archival records are unchanged.

## Measured closure

[Raw component means and episode returns](logging.json) come from MuJoCo
3.10.0 and the SB3 evaluation loop. One seeded reset starts each stage
at 88107, followed by ordinary unseeded resets. Hold scripts zero residuals,
then all +1. Locomote requests 0.635 m/s straight on cruises and retains
the configured stop draw. Its scripts are a zero-action stand, the stock
reference walk and all +1 on another cruise. Both +1 episodes end in
excessive tilt. These are controller checks.

| Stage | Steps | Old sum per step | Fixed sum and scalar per step | Fixed mean per episode |
|---|---:|---:|---:|---:|
| Hold | 1,016 | 4.297812 | 4.199387 | 2,133.288551 |
| Locomote | 2,018 | 4.736345 | 4.561136 | 3,068.124042 |

The old sum reproduces the prior mean over emitted values for each
component. The mixed gap of 0.175209 includes 0.100878 from conditional
averaging and 0.074331 from the −150 charge. Summing per-step components
with the known terminal amount reproduces the scalar to 1.8 × 10⁻¹⁵.
Both TensorBoard and NPZ sums agree within 2 × 10⁻¹¹ per episode.

## Walking can deteriorate while the pooled reward looks healthy

The return-collapse backstop watches pooled return. The shared cruise
alerts also track sustained drops in mean return, full-horizon fraction
and tracking over whole episodes. In the shared regression, 4 stands
at 5,709.2 keep the panel mean above half its peak despite a cruise
return drop from 1,700 to 499.76. Both cruise return and tracking warn
at 4.5M after ten low evaluations. The pooled backstop remains unchanged.

The T. rex review adds a check against the walk gate's absolute survival
and tracking requirements. The extra check catches a policy that never
got going or fell on the last step. Tracking alone gives an optimistic
bound on possible success. The [field definitions](../../TRAINING_ARTIFACT_PRESENTATION.md#evaluation-telemetry-gate_progressnpz)
explain when warnings fire.

In the real script panel, the stand returned 6,898.01 and the two cruises
averaged 1,153.18. They tracked for 99.2% and 37.5% respectively, averaged
over whole episodes. One cruise reached the horizon and tracked for
95.06% of samples after its allowance. The other fell at step 18 and
never reached that window. Both trials enter both lower bounds. Two trials are below
the configured minimum of 20, so no warning fires. In a synthetic
30-episode regression, hold four stand returns at 6,800 and all 26 cruise
returns at 2,200. Dropping tracked cruises from 26 to 10 warns on tracking.
Restoring tracking and dropping survivors from 26 to 20 warns separately
on survival, even with the failures on the very last step. On a resume
from before the cruise measurements, the first window starts at the first
measured evaluation. No alert makes a gate decision.

## Reproduce

Run from the repository root with the constrained train and test extras.

```sh
pytest environments/tyrannosaurus_rex/tests/test_training_diagnostics.py \
  environments/shared/tests/test_eval_diagnostics.py::test_cruise_regression_warns_even_when_standing_keeps_the_pooled_mean_high \
  environments/shared/tests/test_eval_diagnostics.py::test_cruise_startup_warning_counts_only_measured_evaluations_after_a_resume \
  environments/shared/tests/test_eval_diagnostics.py::test_cruise_tracking_and_survival_regressions_warn_independently_of_the_stands \
  environments/shared/tests/test_evaluation.py::test_quality_panel_keeps_tracking_and_conditional_terms_additive
python - <<'PY'
import json, tempfile
from pathlib import Path
from environments.tyrannosaurus_rex.tests.test_training_diagnostics import SEED, measure

data = {"seed": SEED}
for stage in ("hold", "locomote"):
    with tempfile.TemporaryDirectory() as tmp:
        data[stage] = measure(stage, Path(tmp))
print(json.dumps(data, indent=2, allow_nan=False))
PY
```
