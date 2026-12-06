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

Only one of 220 evaluations reached the zero-action statue (3241.68 ± 2.76): seed 42's at 100k, by 0.05. Each run's
handoff is a statue clone, with action offsets of 0.26° and 0.56° RMS.

## 2. What the raptor learns

For the first 0.1-0.3M steps both seeds stand like the statue.

From then on, at an action std of about 0.08-0.10, both learn a toe-loaded, forward-leaning stance, complete by 1M:

- the centre of mass moves 4-5 cm forward (0.060 → 0.098-0.108 m);
- one metatarsal pad carries 0.000 of its foot's load (statue 0.28);
- both hips pitch +5 to +7°, and the ankles carry −1.3 to −3.1° (toe-ward, L/R mean) at 1-3M.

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

| Leg term (both hip pitches moved) | 2° costs, per episode | Restoring gradient at 1-2°, per episode per degree | At 5-7° |
|---|---|---|---|
| Raptor, 0.5 / 0.20 rad | 3.75 | 1.9-3.7 | 7.9-9.2 |
| Arm A: 1.0 / 0.05, narrow only | 96.4 | 54-75 | 14.5 → 1.1 |
| T. rex LTSB: 1.0 / 0.05 with a 0.25 × 6 broad part, on the settled pose | 73.2 | 41-57 | 12.8 → 3.3 |

Arm A is a barrier against the onset, not a recall from an established lean: past about 6° it pulls back less than
the raptor's own term. The broad part (arm C, §6) restores the recall.

There is also no raptor term that reads where the load sits under each foot. The T. rex's per-foot CoP band
needs a box sole, which the raptor does not have.

## 3. Evidence

| Hypothesis | Verdict | Key numbers |
|---|---|---|
| The lean avoids falls | Refuted | Training falls *rose* during the drift (seed 42 1.5% at 0-0.2M → 18.7% at 0.5-1M; seed 46 → 17.0% at 0.2-0.5M), nosedives and excessive tilt (nosedives dominate from 1M). They settle near 0.5-1.3% per million from 4M, with rebounds (seed 42 3.4% at 8-9M). At σ 0.10 on the certification panel with paired noise the finals stand 21-26/40 against the statue's 40/40 (16-27/40 against 38/40 on 7042-7081 with an independent noise stream). Subtracting the hip offset restores the seed 46 final to 39/40 (40/40 holding the hips at 0). |
| Noise-time reward pays for it | Supported for the feedback | +172 and +193 (above). The posture alone buys nothing: the statue with its hip pitch held at +0.10 loses 35 (2955 against 2990). |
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
| Handoff (100k / 300k) | PASS 40/40 (3042-3081 and 7042-7081) | — | −0.4 / −9.7 (on 7042-7081) |
| 1M | FAIL 1/40 and 0/40 | `min_support_geom_duty` 0 (bar 0.5), `min_support_geom_coverage` 0.667 (bar 0.8) | −107.5 / −32.2 |
| 3M, 6M | FAIL 0/40 | the same | −30.5 to −37.5 |
| 11M final | FAIL 0/40 at every heading | the same, on 240 of 240 episodes | −27.4 / −27.6 |

**What it catches.** The pad lift, so the drift does not certify.

**What it misses:**

- the reward gap: the rail is 0.60 of the statue;
- whether the policy does anything: the statue passes 40/40;
- a partial pad shift: the certified seed 46 handoff's lighter pad sits at 0.169 against the statue's least 0.267;
- robustness: under σ 0.10 (7042-7081, independent noise) the seed 46 handoff stands 30/40 against the statue's
  38/40, and under lateral pushes of 0.4 m/s it stands 0-1/10 against 9/10.

The six headings are identical for these heading-free policies (largest per-seed spread 0.02). A quick look at an
archive can therefore roll fewer episodes with `--episodes 8`, but judging a screen rolls the full 40 (§5).

## 5. The screens

| Arm | `stance.toml` | Code | Task | Recipe (critic phase on) | Gate |
|---|---|---|---|---|---|
| control | main 02d5551e | — | 9bb2c75d | 752fd4bd | 3db02ead |
| A | `[env] leg_home_pose_weight = 1.0`, `leg_home_pose_tolerance = 0.05` (the T. rex's LTSB values, narrow only). `[curriculum] collapse_peak_floor_reference = 3728.4`. | none | **04770e4f** | 752fd4bd | 3db02ead |
| B | arm A, plus `[ppo] symmetry = "mirror_kl"`, `symmetry_kappa = 0.3`, `symmetry_sigma_floor = 0.01`, `symmetry_mirror_critic = true`, and the derived `mirror_map.json` beside the config | none | 04770e4f | **08ac74b7** | 3db02ead |

A run's `01_stance/stage_config.json` records the task and recipe digests, so check them to tell which arm a run trained.
A run launched with `CRITIC_PHASE = False` records arm A's 637ec12d or arm B's 18fa72a2 instead; it is not one of
these screens.

The launch refs below also carry PR #714 (main 9349cd56). It changes how each physics substep checks for a ground
strike: a cached lookup table replaces two `np.isin` calls. No digest or number moves:

- trained from seed 43 for 8,192 steps with the critic phase on, arm A's first ref (ae95d3a2) and its rebuilt
  ref (40379991) wrote the same policy and optimizer weights, normalisation statistics, `evaluations.npz`,
  `gate_progress.npz`, `diagnostics.npz`, `train_episodes.csv`, `eval_episodes.csv` and `policy_probe.npz`
  (all but its wall-clock `bank_build_seconds`);
- `stance_gate_report.py --episodes 8` on that run's final checkpoint wrote the same report at both refs;
- random-action rollouts that include ground strikes stepped bit for bit alike on both arms' old and new refs.

It only saves time. On a 4-core sandbox, 106,496 steps of arm A's training plus one 40-episode evaluation took 229
and 252 s at 40379991 against 261 and 268 s at ae95d3a2 (two interleaved pairs), 6-12 % less. On an L4 that would
be about 7-15 minutes of a 2M screen if Colab splits its time the same way; this was not measured on Colab.

Arm A's statue, measured with `zero_action_baseline.py --model-id velociraptor_mongoliensis anatomical
--episodes 40 --seed 3042`, scores **3728.36 ± 14.29**, 40/40 at the horizon:

- out of sample it scores 3722.62 ± 20.72 (3082-3121) and 3721.91 ± 17.39 (7042-7081);
- it keeps 986.2 ± 13.9 of the leg term's 1000, and its least episode keeps 940.1. The narrow term now prices
  each reset's small settle error, so for the first time a policy that returns its joints to home can
  beat the statue deterministically.

`min_avg_reward` stays 1950, a gate key, so the screens are judged under the control's gate. The T. rex's LTSB
recipe kept its rail the same way, and 1950 stays under 0.60 × 3728.4.

Exact re-scoring of the recorded control trajectories under arm A's term:

- the drifted checkpoints are priced at −356 to −459 per episode, against −27 to −108 under the current term;
- seed 42's +172 noise trade turns into −189 on fresh seeds.

### Launch

Run four Colab sessions, two at a time, with these settings. Seeds 43 and 44 are neither control seed, and a later
certification takes two seeds the screens did not train.

```python
REPO_REF = "40379991c05f9a7ba7dbb0b44122b41312051237"   # arm A; arm B: "760d287121a9f9bf0e836a37acca1a659a4e4aa7"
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

`REPO_REF` takes the full 40-character sha: the notebook fetches it by name, and a short sha is not a ref. A later
commit on this branch that leaves the configs alone trains the same arm; the judge reads the arm from the run's
recorded digests, not from the commit. The first refs, ae95d3a23a1a827f1c24f258c2170fbe29bdf101 (A) and
ca6c37cddbfb67721800260181501cc42ebea0f3 (B), train the same arms without PR #714's lookup table.

Leave `[curriculum] timesteps` at 11M and stop the session once `models/stage1_2000000_steps.zip` is saved,
about 2 h on an L4. A shorter budget would compress the cosine learning rate and flatter the arm. The archive rule
keeps the 0.5M, 1M, 1.5M and 2M checkpoints beside the newest five, and every file the judge reads is written as
training goes.

**Stopping.** A manual stop skips the flush the notebook's own halt does, so:

1. once `models/stage1_2000000_steps.zip` is listed (in Drive itself, not only the Colab file pane), interrupt the
   training cell (Runtime > Interrupt execution);
2. run `from google.colab import drive; drive.flush_and_unmount()` in a new cell;
3. then end the runtime (Runtime > Manage sessions). `AUTO_DISCONNECT` does not fire after an interrupt.

Waiting for the 2.1M checkpoint before stopping is also safe: the archive keeps the 2M pair.

**If a session drops before 2M,** start a fresh runtime with the same settings (`REPO_REF`, `RUN_ID`, `RUN_KIND`,
`SEED`, `CRITIC_PHASE`) and `RESUME_STAGE = "stance"`; the resume keeps the 11M schedule and the probe's earlier
rows. A session that died before its first 100k checkpoint leaves a stage directory with no model, which a relaunch
under that `RUN_ID` refuses: give it a new one (`vr_screenA_s43b`).

### Judging

From the root of a checkout of this branch's tip (both arms share the task 04770e4f the report rolls):

```bash
STAGE=/path/to/ppo_screen/vr_screenA_s43/01_stance   # copied whole from Drive
OUT=/path/to/judging/vr_screenA_s43                  # outside the run directory: the report refuses one inside it
GR="python environments/shared/scripts/stance_gate_report.py --species velociraptor_mongoliensis --embodiment anatomical"
$GR --model $STAGE/models/stage1_1000000_steps.zip --vecnorm $STAGE/models/stage1_vecnormalize_1000000_steps.pkl --out-dir $OUT/1M
$GR --model $STAGE/models/stage1_2000000_steps.zip --vecnorm $STAGE/models/stage1_vecnormalize_2000000_steps.pkl --out-dir $OUT/2M
python docs/investigations/velociraptor_stance_2026_11/screen_judge.py $STAGE --report-1m $OUT/1M --report-2m $OUT/2M
```

Each roll takes about 9-10 minutes on one core and exits 1 when its certificate fails, which a 1M or 2M archive may
well do: run both regardless, and leave `--episodes` at its default (the judge refuses a report on fewer than 40
seeds). The judge prints which arm the run trained, each readout beside the control's value and its bar, and the
verdict: FAIL on any failing readout, INCOMPLETE while a readout's data is missing (the critic probe needs about
1.2M of training to clear 1M), PASS only with every readout ok, NOT A SCREEN RUN when the recorded digests are
neither arm's.

**Live readouts.** All must hold:

| Readout | Control (s42 / s46) | FAIL if |
|---|---|---|
| Critic lean probe onset | 139264 / 172032 | before 1M |
| Hip pitch DC at 1M (L/R mean) | 6.16 / 6.05° | above 2° |
| The worse ankle's DC at 1M | −2.68 / −3.08° | below −1° |
| Median CoM fore-aft, truncated training episodes, 0.5-1M | 0.084 / 0.092 m | above 0.075 m |
| Training fall share, 0.5-1M and 1-2M | 18.7 / 16.7% and 7.8 / 6.4% | above 18.7% or 7.8% (the worse control seed) |

**Offline bars,** at both archives (the certification panel, 40 seeds × 6 headings):

- the lighter metatarsal pad's share is ≥ 0.15 at every heading on at least 36 of 40 seeds;
- the duty and coverage bars hold on 40/40;
- no episode ends early.

Both control seeds fail every readout but the fall shares (they set those bars); their offline check used the 1M
and 3M archives, since the 2M was not downloaded. The certified handoffs pass the offline bars (least pad 0.169 and
0.268). The bars are proposed values set nearer the statue than the drift, not calibrated ones: the pad bar sits
0.019 under the certified seed 46 handoff, and the hip bar near the pre-drift 0.5M values (1.5 / 1.9°).

**Decision rule:**

- An arm passes only if both seeds pass.
- A passing arm goes to a `main` PR that recaptures what the task change moves, then to a certify run on two new
  seeds for 11M. In that run, watch the ankles' `action_ac_rms_per_actuator`: in the control it rose from 0.011 at
  4-5M to 0.17-0.21 at 6M.
- If arm A fails on the pad share while its hip lean stays under 2°, go to arm C (§6).
- The fall readouts reject an arm that falls more than the control; a hop shows in the offline early ends.

**On this branch,** these checks fail by design, because both arms change the stance's reward and its task digest
(04770e4f in place of 9bb2c75d), and none of them is read by training:

- `test_none_stage_rollout_golden.py` (exact and portable) for the raptor stance: it pins every command-free stage's
  D-D61 rollouts;
- the CI step `python -m environments.shared.harnesses.digest_snapshot --check` (5 lines at arm A, 6 at arm B) and
  the two tests that read the same snapshot, `test_task_fingerprint_stage.py` (the raptor stance case) and
  `test_phase_d_command_plumbing.py::test_every_committed_stage_keeps_its_snapshot_fingerprint`;
- three `test_walk_stand_block.py` tests: the walk's stand block (`locomotion.toml`) still pays the stance's old
  leg term, 0.5 / 0.20, and its `stance.toml:NN` citations point at the wrong lines (the arms add comment
  lines above them).

A landing PR decides whether the walk's stand block takes the arm's leg term (moving the walk's task digest) or
lists the difference, renumbers the citations, regenerates `configs/digest_snapshot.generated.txt`, recaptures the
rollout golden, and adds the Velociraptor to the committed maps that `website/docs/training/mirror-symmetry.md`
names.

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
| `stance_gate_report.py` on archived checkpoints (`support_geom_share` / `_duty` in `stance_heading_panel_selected.csv`; geoms r_mtp_pad, r_toe_d3_geom, r_toe_d4_geom, l_mtp_pad, l_toe_d3_geom, l_toe_d4_geom) | the pad share at 0.000 from 1M |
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
