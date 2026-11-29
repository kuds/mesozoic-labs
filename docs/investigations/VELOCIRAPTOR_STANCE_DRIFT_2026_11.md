# Velociraptor stance: the forward-lean drift and the leg-term screens

**Date:** 2026-11-29 (the analysis of 2026-11-28 and 2026-11-29)

**Status:** analysis complete; two screen arms (§5) are committed on the branch
`claude/peaceful-mccarthy-6as9qx`. Their runs are **not yet launched**, and no result is recorded. Nothing
here changes `main`. The judge that decides each arm is fixed before launch:
[velociraptor_stance_2026_11/screen_judge.py](velociraptor_stance_2026_11/screen_judge.py).

## 1. The runs

There are two certify runs of the Velociraptor stance, on `main` 02d5551e:

| | |
|---|---|
| Model | velociraptor_mongoliensis anatomical, physics r6, policy interface r15 |
| Recipe | 752fd4bd, with the critic phase on |
| Task | 9bb2c75d |
| Gate | `stance_quality_heading/v1`, 3db02ead |
| Schedule | 11M steps, evaluation every 100k |
| Runs | seed 42 is `20261128_204415`, seed 46 is `20261128_204438` |

Both certify (replication 2) on their robust_best handoffs, taken at 100k steps (seed 42) and 300k steps (seed 46).
Both handoffs also pass the fresh-seed audit (seeds 7042-7081): 40/40 clean at every heading, LCB 0.9278.

Neither run ever beat the zero-action statue (3241.68 ± 2.76): 1 of 110 evaluations reached it on seed 42 and none
on seed 46. Each run's handoff is a statue clone, with action offsets of 0.26° and 0.56° RMS.

## 2. What the raptor learns

For the first 0.1-0.3M steps both seeds stand like the statue.

From then on, at an action std of about 0.08-0.10, both learn a toe-loaded, forward-leaning stance, complete by 1M:

- the centre of mass moves 4-5 cm forward (0.060 → 0.098-0.108 m);
- one metatarsal pad carries 0.000 of its foot's load (statue 0.28);
- both hips pitch +5 to +7°, and the ankles carry −1.7 to −3.1° (toe-ward) at 1-3M.

The lean recovers only 6.9 → 5.3° (hip) from 1M to 11M, as the std falls to 0.03 and the learning rate to its floor.

**Why PPO goes there.** The policy learns feedback that keeps both feet loaded under its own exploration noise,
which the noisy statue cannot do:

- seed 42's 3M policy at its own std (0.08) beats the statue under the same noise by +172 per episode
  (bilateral support +106, the support-gated alive bonus +74);
- seed 46's 1M policy does so by +193.

**Why no evaluation beats the statue.** Deterministically the statue maxes every term, so the lean costs 27-38
per episode, almost all of it in `leg_home_pose`: −26.9 / −26.5 of the late −27.2 / −28.0.

**What differs from the T. rex.** It faced the same noise pressure, more of it, and did not drift. What differs is
the leg term:

| Leg term | 2° on both hip pitches costs | Restoring gradient near the observed offset |
|---|---|---|
| Raptor, 0.5 / 0.20 rad | 3.75 per episode | 1.9-3.7 per episode per degree |
| T. rex LTSB, 1.0 / 0.05 | 96.5 per episode | 41-57 per episode per degree |

There is also no raptor term that reads where the load sits under each foot. The T. rex's per-foot CoP band
needs a box sole, which the raptor does not have.

## 3. Evidence

| Hypothesis | Verdict | Key numbers |
|---|---|---|
| The lean avoids falls | Refuted | Training falls *rose* during the drift (seed 42 1.5% at 0-0.2M → 18.7% at 0.5-1M; seed 46 → 17.0% at 0.2-0.5M), mostly nosedives. They fell below 1% only after 4M. At σ 0.10 the finals stand 21-26/40 against the statue's 40/40. Subtracting the hip offset restores the seed 46 final to 39-40/40. |
| Noise-time reward pays for it | Supported for the feedback | +172 and +193 (above). Held open-loop, the same posture gains nothing (2955 against 2990). |
| Weak leg restoring force | Supported; the difference from the T. rex | The table above. The noisy-against-deterministic leg-term gap is 0.5% on the raptor, against 22% on the T. rex. |
| The hip is the lever that unloads the pad | Corrected: the ankle | Open-loop holds on the statue: a toe-ward ankle hold of 0.5-2.5° drops the pad share from 0.24 to 0.085. A hip-pitch hold loads the pad. Two reset seeds only. |
| The critic prefers the lean | Supported; an early warning | V(ankle_minus_0.03) − V(statue) stays above 0 from 0.139M (seed 42) and 0.172M (seed 46). Every T. rex run (r10 s43/s44, r11 A/B/C) stays below 0. |
| Phase-critic clock (200 against the gate's 100) | No evidence | No raptor term is step-gated. No ablation was run. |
| Missing mirror-KL | Only the one-sided residuals | Knee L−R −3.4 / +2.6°, the pad lifting on opposite feet, claws of opposite sign. The +5-7° hip lean has the same sign in both seeds. |
| Exploration std alone | Weak | A fixed lean policy still earns +117 at std 0.056 and +68 at 0.040. |

## 4. What the gate sees

Six-heading certificate of each checkpoint, rolled offline at 02d5551e:

| Checkpoint (both seeds) | Certificate | Failing bars | Reward − statue |
|---|---|---|---|
| Handoff (100k / 300k) | PASS 40/40 (3042-3081 and 7042-7081) | — | −0.4 / −9.7 |
| 1M | FAIL 1/40 and 0/40 | `min_support_geom_duty` 0 (bar 0.5), `min_support_geom_coverage` 0.667 (bar 0.8) | −107.5 / −32.2 |
| 3M, 6M | FAIL 0/40 | the same | −30.5 to −37.5 |
| 11M final | FAIL 0/40 at every heading | the same, on 240 of 240 episodes | −27.4 / −27.6 |

**What it catches.** The pad lift, so the drift does not certify.

**What it misses:**

- the reward gap: the rail is 0.60 of the statue;
- whether the policy does anything: the statue passes 40/40;
- a partial pad shift: the certified seed 46 handoff's lighter pad sits at 0.169 against the statue's least 0.267;
- robustness: under σ 0.10 the seed 46 handoff stands 30/40 against the statue's 38/40, and under lateral
  pushes of 0.4 m/s it stands 0-1/10 against 9/10.

The six headings are identical for these heading-free policies (largest per-seed spread 0.02), so archive sweeps
can roll fewer episodes with `--episodes 8`.

## 5. The screens

| Arm | `stance.toml` | Code | Task | Recipe (critic phase on) | Gate |
|---|---|---|---|---|---|
| control | main 02d5551e | — | 9bb2c75d | 752fd4bd | 3db02ead |
| A | `[env] leg_home_pose_weight = 1.0`, `leg_home_pose_tolerance = 0.05` (the T. rex's LTSB values, narrow only). `[curriculum] collapse_peak_floor_reference = 3728.4`. | none | **04770e4f** | 752fd4bd | 3db02ead |
| B | arm A, plus `[ppo] symmetry = "mirror_kl"`, `symmetry_kappa = 0.3`, `symmetry_sigma_floor = 0.01`, `symmetry_mirror_critic = true`, and the derived `mirror_map.json` beside the config | none | 04770e4f | **08ac74b7** | 3db02ead |

A run's `01_stance/stage_config.json` records the task and recipe digests, so check them to tell which arm a run trained.
A run launched with `CRITIC_PHASE = False` records arm A's 637ec12d or arm B's 18fa72a2 instead; it is not one of
these screens.

Arm A's statue, measured with `zero_action_baseline.py --model-id velociraptor_mongoliensis anatomical
--episodes 40 --seed 3042`, scores **3728.36 ± 14.29**, 40/40 at the horizon:

- out of sample it scores 3722.62 ± 20.72 (3082-3121) and 3721.91 ± 17.39 (7042-7081);
- it keeps 986.2 ± 13.9 of the leg term's 1000, and its least episode keeps 940.1. The narrow term now prices
  each reset's small settle error, so for the first time a policy that returns its joints to home can
  beat the statue deterministically.

`min_avg_reward` stays 1950, a gate key, so the screens are judged under the control's gate. The T. rex's LTSB
recipe kept its rail the same way, and 1950 stays under 0.60 × 3728.4.

Exact re-scoring of the recorded control trajectories under arm A's term:

- the drifted checkpoints are priced at −356 to −459 per episode, against −27 to −38;
- seed 42's +172 noise trade turns into −189 on fresh seeds.

### Launch

Run four Colab sessions, two at a time, with these settings. Seeds 43 and 44 are neither control seed, and a later
certification takes two seeds the screens did not train.

```python
REPO_REF = "<arm A or arm B commit sha>"
SPECIES = "velociraptor_mongoliensis"
EMBODIMENT = "anatomical"
ALGORITHM = "ppo"
BEHAVIOR = "stance"
RUN_KIND = "screen"
CRITIC_PHASE = True
SEED = 43            # and 44
RUN_ID = "vr_screenA_s43"   # one id per arm and seed: vr_screenA_s44, vr_screenB_s43, vr_screenB_s44
TRUNK_FROM = ""
RETRAIN_FROM = ""
QUICK_TEST = False
```

Leave `[curriculum] timesteps` at 11M and stop the session once `models/stage1_2000000_steps.zip` is saved,
about 2 h on an L4. A shorter budget would compress the cosine learning rate and flatter the arm.

The archive rule keeps the 0.5M, 1M, 1.5M and 2M checkpoints beside the newest five.

### Judging

1. Copy the stage directory (`ppo_screen/<run>/01_stance`) from Drive.
2. Roll the 1M and 2M archives, from the arm's commit:

   ```bash
   GR="python environments/shared/scripts/stance_gate_report.py --species velociraptor_mongoliensis --embodiment anatomical"
   $GR --model $STAGE/models/stage1_1000000_steps.zip --vecnorm $STAGE/models/stage1_vecnormalize_1000000_steps.pkl --out-dir OUT/1M
   $GR --model $STAGE/models/stage1_2000000_steps.zip --vecnorm $STAGE/models/stage1_vecnormalize_2000000_steps.pkl --out-dir OUT/2M
   ```

3. Run the judge, from anywhere:

   ```bash
   python docs/investigations/velociraptor_stance_2026_11/screen_judge.py $STAGE --report-1m OUT/1M --report-2m OUT/2M
   ```

The judge prints each readout beside the control's value and the bar.

**Live readouts.** All must hold:

- the critic lean probe does not turn persistently positive before 1M;
- hip DC ≤ 2° at 1M;
- ankle DC ≥ −1° at 1M;
- the median CoM fore-aft of truncated training episodes over 0.5-1M ≤ 0.075 m.

**Offline bars,** at both archives:

- the lighter metatarsal pad's share is ≥ 0.15 on at least 36 of 40 seeds;
- the duty and coverage bars hold on 40/40;
- no episode ends early.

Both control seeds fail every readout, and the certified handoffs pass the offline bars (least pad 0.169 and 0.268),
so the judge separates the two. The thresholds are proposed mid-gap values, not calibrated bars.

**Decision rule:**

- An arm passes only if both seeds pass.
- A passing arm goes to a `main` PR that recaptures what the task change moves, then to a certify run on two new
  seeds for 11M. In that run, watch the ankles' `action_ac_rms_per_actuator`: in the control it rose from 0.011 at
  4-5M to 0.17-0.21 at 6M.
- If arm A fails on the pad share while its hip lean stays under 2°, go to arm C (§6).
- Reject any arm that falls or hops more than the control.

**On this branch,** `test_none_stage_rollout_golden.py` fails for the raptor stance by design. That fixture pins
every command-free stage's D-D61 rollouts, and both arms change the stance's reward and task digest
(04770e4f in place of 9bb2c75d). A landing PR recaptures it; the branch does not.

## 6. Not on this branch

- **Arm C.** Two changes, both needing code:
  - the leg term's broad component: `leg_home_pose_broad_fraction = 0.25`, `leg_home_pose_broad_scale = 6.0`. That
    is about six lines in `environments/velociraptor_mongoliensis/base_env.py` (its soft-home-pose call passes
    no broad arguments; `reward_functions.reward_soft_home_pose` takes them). Past about 0.1 rad the narrow term
    pulls back more weakly than the 0.5 / 0.20 term does.
  - a window-aggregated pad-load term on the Compsognathus `support_geom_coverage_weight` model, opt-in, sized
    against the +172 noise trade and calibrated on the deterministic and noisy statue.
- **Telemetry.** The in-training floor-truth screen returns early for feet without a box sole
  (`eval_diagnostics._begin_pad_capture`), so the `screen_v2_*` counts never reach the raptor's
  `gate_progress.npz`. They would have flagged the pad lift live at 0.5-1M.
- **The baseline watch.** It has no warm-up (`baseline_watch.py`): seed 42's 100k evaluation "beat" the statue by
  0.05.
- **Handoff choice.** robust_best has no warm-up. Under D-D80 the stance now chooses among robust_best, best_model
  and the final model by the gate's statistic, but a policy that only stands still still wins. Whether a trained
  handoff is wanted is the maintainer's decision.
- **Two recipe changes the analysis advises against:** lowering exploration noise alone (weak; and never the T. rex's
  −1.5: the statue stands 0/40 at σ ≥ 0.20), and smoothing aimed at the late 3-4 Hz oscillation. That oscillation
  is load-bearing: at a 2 Hz action low-pass both finals nosedive 8/8 and both handoffs stand.

## 7. T. rex diagnostics that apply

| Tool | What it showed here |
|---|---|
| `stance_gate_report.py` on archived checkpoints (`support_geom_share` / `_duty` in `stance_heading_panel_selected.csv`; geoms r_mtp_pad, r_d3, r_d4, l_mtp_pad, l_d3, l_d4) | the pad share at 0.000 from 1M |
| The critic lean probe (`policy_probe.npz` `bank_value_now`; not `bank_value_frozen`, whose sign reverses here) | the earliest warning, at 0.14-0.17M |
| `gate_progress.npz` `leg_dc_l_r_mean_{hip_pitch,ankle}_deg` (`plot_gate_progress.py`) | the lean, live |
| `train_episodes.csv` `com_fore_aft_mean_m` | the CoM moving forward, live |
| `--filter-actions 2.0` and `--hold-constant` | the late oscillation is load-bearing |
| `compare_run_diagnostics.py` | clip fraction 0.26-0.29 at the KL limit over 0-7M; explained variance 0.69-0.87 (the T. rex 0.95-0.99) |
| `python -m environments.shared.symmetry --write` | a clean raptor map |
| `warm_start_noise_scan` | not run; run it on whichever handoff a walk warm-starts from |

The T. rex's whole-foot fore-aft CoP (`max_foot_cop_fore_aft`) is NaN here, because no support span is declared.
The impulse probe's default grid is above anything the raptor survives (the statue stands 0/8 at 0.5 m/s).

## 8. Caveats

- Posture and feedback were not separated: no feedback policy that holds the home pose was tested.
- The ankle-as-lever result rests on open-loop holds on two reset seeds.
- Arm A alone may not hold fore-aft balance. T. rex r10 arm L had this leg term and still went onto its toes until
  the CoP band was added; arm C is the answer if so.
- From 4M a late fall cluster sits at episode steps 150-250 (seed 42: 58 of 70 training falls, 17 of 22
  evaluation falls). It is unexplained, and no raptor run with the critic phase off exists to test the clock.
