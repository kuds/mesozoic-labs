# Velociraptor stance: the forward-lean drift and the leg-term screens

**Date:** 2026-11-29 (the analysis of 2026-11-28 and 2026-11-29); screen results 2026-12-08; B′ results 2026-12-09

**Status:** the registered screen (§5) is judged: **both arms fail**, every seed under the judge fixed before launch
([velociraptor_stance_2026_11/screen_judge.py](velociraptor_stance_2026_11/screen_judge.py)). Arm A fails on a
left-right drift that unloads the right pad, which the decision rule sends to arm C (§6). Arm B shows no pad drift
through 2M; it fails on the probe's sign-only hold near a zero gap (s44) and on one real early fall in three of its
four archives, on reset seeds 3063 and 3069, which it outgrows by 2-3M. The amended screen B′ for arm B, written after
those results and committed before its seeds trained, **fails too**, on both seeds: each ended more panel seeds early
in its 1M archive than the one B′ allows (s50 two, s54 three; each ended 3063 and 3069, the two that allowance was set
knowing, and s54 also 3057), and seed 50 also fails the critic lean probe (its smoothed gap held above 0.02 from
458752 to 1.5M), while its hip pitch DC stayed under 0.4° through 2.4M. Both seeds' pads stayed at the statue's level
at 1M and 2M on the panel seeds that stood, and both 2M archives pass the offline bars. On a fresh panel (7042-7081),
which does not enter the verdicts, the 1M archives ended three (s50) and six (s54) panel seeds early, and the 2M
archives none. B′'s Then paragraph (§5) now sends the work to arm C (§6), whose own commit says how it answers the
early ends. Nothing here changes `main`.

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

A run's `01_stance/stage_config.json` records the task and recipe digests; check them to tell which arm a run trained.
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

### Results of the registered screen (2026-12-08)

All four seeds trained from the launch refs above on Colab CPU runtimes (no L4 GPU was free, the maintainer
reported), at 255-395 steps/s, and were judged with the judge at 94302b0f. Every seed fails, so both arms fail.

| Readout (FAIL if) | A s43 | A s44 | B s43 | B s44 |
|---|---|---|---|---|
| Critic lean onset (before 1M) | 172032 **FAIL** | 860160 **FAIL** | none | 950272 **FAIL** |
| Hip pitch DC at 1M (above 2°) | 0.28 | 0.30 | 0.23 | 0.31 |
| Worse ankle DC at 1M (below −1°) | −0.33 | −0.53 | −0.17 | −0.27 |
| CoM fore-aft, truncated episodes, 0.5-1M (above 0.075 m) | 0.062 | 0.063 | 0.063 | 0.063 |
| Training falls 0.5-1M / 1-2M (above 18.7 / 7.8%) | 5.6 / 4.2% | 6.1 / 4.7% | 3.3 / 1.1% | 6.5 / 5.3% |
| Offline 1M: seeds with pad ≥ 0.15 / duty and coverage / early ends | 39 / 39 / 1 **FAIL** | 38 / 38 / 2 **FAIL** | 39 / 39 / 1 **FAIL** | 39 / 39 / 1 **FAIL** |
| Offline 2M, the same | 0 / 30 / 1 **FAIL** | 0 / 38 / 0 **FAIL** | 40 / 40 / 0 | 39 / 39 / 1 **FAIL** |
| Seed verdict | FAIL | FAIL | FAIL | FAIL |

The early ends (panel seed, episode length): A s43 3069 (191 at 1M, 244 at 2M); A s44 3063 (327) and 3069 (252)
at 1M; B s43 3069 (354) at 1M; B s44 3063 (162 at 1M, 256 at 2M).

On the panel seeds that stood, the median metatarsal pad shares (right / left; the statue 0.296 / 0.307) and the
live ankle split:

| | Pads at 1M | Pads at 2M | Ankle L−R at 1M / 2M |
|---|---|---|---|
| A s43 | 0.257 / 0.333 | 0.007 / 0.560 | −0.36 / −3.25° |
| A s44 | 0.225 / 0.350 | 0.093 / 0.497 | −0.79 / −2.94° |
| B s43 | 0.300 / 0.283 | 0.284 / 0.296 | +0.05 / −0.08° |
| B s44 | 0.285 / 0.278 | 0.277 / 0.316 | −0.03 / −0.22° |

**Under the decision rule,** arm A fails on the pad share with its hip lean under 2° (at most 0.46° to 2M) on
both seeds, which goes to arm C (§6). Arm B fails on the critic probe (s44) and on one early-ended panel seed per
archive (s43 at 1M; s44 at 1M and 2M); its pads stay at the statue's level through 2M.

B s44's session ran on past the 2M stop, to 5.4M. Its verdict reads only its 1M and 2M; the later checkpoints
enter only the analysis below.

### What the failures are

**Arm A drifts left-right, not forward.** On both seeds the ankles split from about 1M and the knees and hips
follow (A s44 at 2M: ankle −2.94°, knee −1.48°, hip pitch −0.96° L−R), while the hip-pitch mean stays at 0.2-0.5°.
The right metatarsal pad unloads, to 0.007 (s43) and 0.093 (s44) at 2M, against a left pad of 0.50-0.56. Both
seeds drift the same way (left ankle lower, right pad unloading); with two seeds that may be chance. No live
readout catches it: the probe's bank rows move both ankles together, and the worse ankle at 1M is still above −1°.
The 1M pad shares already lean right-light on both seeds (0.257 / 0.225 against 0.333 / 0.350).

**The early ends.** The five early ends of the A s43, B s43 and B s44 archives reproduce exactly with
`stance_gate_report.py --seed <seed> --episodes 1` at every heading, and all are the same slow fall to the left:

- the reset on 3063 and 3069 leaves the body drifting left (root velocity 0.034 and 0.031 m/s to the left; 3063's
  left-leg reset noise is the panel's largest), and the statue rides it out;
- the policy, instead of returning the legs to home, pushes a lopsided leg posture (both hip rolls negative, the
  right ankle extending and the left flexing); the roll reaches −4 to −11° by step 100, the right foot unloads
  and lifts, and the body tips over the planted left foot. It is neither a hop nor a nosedive;
- the statue and every control checkpoint tried (1M, 3M, 6M and robust_best of both control seeds) stand on 3063
  and 3069; the control has its own early weak seed (s42 at 1M nosedives on 3050);
- arm B outgrows it: B s43 stands on both seeds at 2M, and B s44 from 3M (3M, 4M, 5M and 5.4M). On 3063 the
  largest multiple of the seed's own reset noise that B s44 survives rises from 0.5 at 1M to 2 or more at 4M
  (1.5 at 5M and 5.4M);
- arm A has not been shown to outgrow it: A s43 still falls on 3069 at 2M, with the same margin (0.75) as at 1M.
  A s44's two early ends at 1M (on the same two seeds, not traced) are gone at 2M;
- with each seed's reset noise mirrored left-right, arm B falls the other way at about the same step, while
  A s43 stands: A s43's weakness is one-sided (A s44 was not tested), arm B's falls mirror.

**The critic probe's sign-only rule.** It separates the control's symmetric forward lean (gap +0.17 to +0.19 over
1-3.3M, held from 0.14-0.17M, before the hip lean passes 2°) from the arms. Within the arms it in effect tests
whether the mean gap is above zero; it switches within about ±0.005:

- at a zero mean, a 25-update positive hold before 1M happens by chance 37-73% of the time under AR noise models
  fitted to the B s43, B s44 and A s43 series (37-56% under AR(1)); at B s43's mean (−0.031) it does not happen;
- B s44 (a mean of +0.008 over its hold, +0.001 over 1-1.5M) and A s44 (+0.006) fired near zero; B s44's hold
  came mostly from V(statue) falling;
- A s43's onset (172032) was not a near-zero crossing: an early excursion (61 updates, mean +0.064, peak +0.21)
  that ended by 0.66M, about 1M before its drift. The null model does not cover that early transient;
- with a margin of 0.02 the onsets read: the controls 237568 and 278528; A s43 180224 (the same excursion: 55
  updates, mean +0.070); A s44, B s43 and B s44 none. Under the same noise models a zero-mean gap fails the
  0.02 rule in 1% of runs or fewer (4% in one model). That margin was chosen after seeing these runs.

### The amended screen B′

Written on 2026-12-08, after the four registered seeds were judged, and revised after review on 2026-12-09,
before any B′ seed trained. It changes no registered verdict: seeds 43 and 44 fail as recorded, and
`screen_judge.py --screen b-prime` prints their readouts with the verdict NOT COUNTED.

**Why.** Arm B kept both pads at the statue's level through 2M on both seeds, and B s44's gate readouts (hip
≤ 0.49°, ankle L−R ≤ 0.43°) show no drift through 5.4M. It failed on the probe's near-zero hold and on one real
early fall in three of its four archives, which it outgrew by 2-3M. B′ asks whether it passes a screen whose probe
needs a margin and whose offline bars allow the one early-ended panel seed that the stance gate's own panel rail
allows (one hop or fall per heading). Arm A's result does not hinge on these rules: its 2M pad share fails both
screens.

**Rules.** Everything is as registered except three rules:

- the critic lean probe fails only if the 8-update smoothed gap stays above **0.02** for 25 updates from before 1M
  (the controls: 237568 and 278528); a non-finite probe value reads not reached;
- each archive allows **one** panel seed that ends early, and that seed fails the pad bar (36 of 40);
- the duty and coverage bars are read on the seeds that reach the horizon (every early end seen so far reads
  duty 0).

All three were chosen after seeing these runs, and under them B s43 and B s44 would pass. That is why only new
seeds count, and the judge enforces it:

- arm B only, on training seeds **50 and 54**, with four environments (`run.n_envs` 4). Each run steps its
  environments seeded seed to seed + 3; the controls (42, 46) and the registered screens (43, 44) used 42-49;
- trained from B′'s launch commit, 62397966, whose training code is arm B's launch ref 760d2871 (it differs only
  in this doc and the judge). A run whose `stage_config.json` records any other commit does not count: arm B's
  pre-B′ commits (ca6c37cd, d0489efb, 760d2871, 94302b0f), later commits, and a missing, shortened or `unknown`
  one;
- each report must roll the stage's own archive and task: the judge checks the report's `checkpoint_sha256` and
  `normalization_sha256` against `models/stage1_<N>_steps.zip` and `models/stage1_vecnormalize_<N>_steps.pkl` in
  the stage directory, and its `task_sha256` against the one `stage_config.json` records. A report that rolls
  anything else leaves the seed INCOMPLETE until the archive is rolled again.

The arm passes only if both seeds pass. The same panel (3042-3081) judges B′, and its allowance was set knowing
that panel's 3063 and 3069; the fresh-seed panel below is reported beside it for that reason.

**Launch.** Two Colab sessions with the registered settings (Launch, above) and B′'s ref and seeds:

```python
REPO_REF = "6239796699dc905d177d17b3e3cde44fab0f8c24"   # B′'s launch commit: arm B (04770e4f / 08ac74b7)
SPECIES = "velociraptor_mongoliensis"
EMBODIMENT = "anatomical"
ALGORITHM = "ppo"
BEHAVIOR = "stance"
RUN_KIND = "screen"
CRITIC_PHASE = True
SEED = 50            # and 54
RUN_ID = "vr_screenBp_s50"   # and vr_screenBp_s54
TRUNK_FROM = ""
RETRAIN_FROM = ""
QUICK_TEST = False
```

Set `REPO_REF` to exactly that sha, not the branch or a later commit (the judge counts no other), and leave
`N_ENVS = 4`. Stop and resume as above. Train each seed once: a dropped session resumes its `RUN_ID`
(`RESUME_STAGE = "stance"`). Only a session that died before its first 100k checkpoint, leaving no model,
relaunches, under the same seed and ref as `vr_screenBp_s50b` (or `vr_screenBp_s54b`).

**Judging.** B′ is judged by the `screen_judge.py` of commit 900e5eeda857a25fc00b0e0dd4526755a5767580, whose
sha256 is `a853c93dc07434d4abee9d61227895dc577735209c9d21af6f7992ebdcc015ea` (it prints the first 12 characters
on its `screen` line); a later change to the file does not change B′. Judge from the root of a checkout of that
commit (`git checkout 900e5eeda857a25fc00b0e0dd4526755a5767580`), as above, except that `STAGE` is copied with its
`models/` folder (the judge hashes the archives there), and with `--screen b-prime` on the judge's command:

```bash
python docs/investigations/velociraptor_stance_2026_11/screen_judge.py $STAGE --report-1m $OUT/1M --report-2m $OUT/2M --screen b-prime
```

A seed that reads INCOMPLETE is judged again once its data are complete. Also roll each archive on the fresh-seed
panel (`$GR ... --seed 7042 --out-dir $OUT/1M_7042`, and the same at 2M) and record its pad shares and early ends
beside the verdict; they do not enter it.

**Then.** On 2026-12-08, after the registered results, the maintainer chose to run B′ before arm C. If both B′
seeds pass, arm B goes on as a passing arm would (the decision rule above): a `main` PR that states it failed the
registered screen and passed B′, whose rules were set after seeing those results, then a certify run on two seeds
whose training environments no screen used (58 and 62) for 11M; arm C is set aside. If either fails, arm C (§6),
where the registered result already points. Arm C's changes aim at drift; if B′ fails on something else (a second
early end in an archive, a fall share), arm C's own commit, which fixes its base and screen before it trains, says
how it answers that failure.

### Results of B′ (2026-12-09)

Both seeds trained from 6239796699dc (each `stage_config.json` records the full commit, and each run's
`provenance.json` records `repository_dirty` false) with arm B's digests 04770e4f / 08ac74b7 and four environments,
each in one session with no resume or relaunch, on Colab T4 GPU runtimes (the registered seeds ran on CPU), at 256-267
steps/s. The judge at 900e5eed (sha256 a853c93dc074, as it prints) counts both: neither reads NOT COUNTED or
UNVERIFIED. The offline reports were rolled from the root of a clean checkout of 900e5eed, which differs from 62397966
only in this doc and the judge, and each binds to its stage's archive and task. The judge was run as a byte-identical
copy of that commit's file (the sha256 it prints); run from the checkout's root, it prints the same output. **B′ fails
on both seeds:** each ended more panel seeds early in its 1M archive than the one B′ allows, and seed 50 also fails
the critic lean probe; the arm passes only if both seeds pass. So arm B goes neither to a `main` PR nor to a certify
run, and the work goes to arm C (§6), as B′'s Then paragraph says.

| Readout (FAIL if) | s50 | s54 |
|---|---|---|
| Critic lean onset, gap > 0.02 (before 1M) | 458752 **FAIL** | none |
| Hip pitch DC at 1M (above 2°) | 0.29 | 0.32 |
| Worse ankle DC at 1M (below −1°) | −0.24 | −0.30 |
| CoM fore-aft, truncated episodes, 0.5-1M (above 0.075 m) | 0.064 | 0.063 |
| Training falls 0.5-1M / 1-2M (above 18.7 / 7.8%) | 11.5 / 4.3% | 8.4 / 3.7% |
| Offline 1M: seeds with pad ≥ 0.15 / duty and coverage on the seeds that stood / early ends (at most 1) | 38 / 38 / 2 **FAIL** | 37 / 37 / 3 **FAIL** |
| Offline 2M, the same | 40 / 40 / 0 | 40 / 40 / 0 |
| Seed verdict | FAIL | FAIL |

Both sessions ran on past the 2M stop (s50 to 2.4M, s54 to 2.3M when their files were copied; both `progress.json`
files still read `training`). The verdicts read the 1M and 2M archives and, of the live logs, the probe, the 1M
evaluation and the training episodes to 2M; the later evaluations enter only the analysis below.

The early ends (panel seed, episode length), all at 1M: s50 3063 (251) and 3069 (242); s54 3057 (517), 3063
(232) and 3069 (219). Neither 2M archive ended a panel seed early. On the panel seeds that stood, the median
metatarsal pad shares (right / left; the statue 0.296 / 0.307) and the live ankle split:

| | Pads at 1M | Pads at 2M | Ankle L−R at 1M / 2M |
|---|---|---|---|
| B′ s50 | 0.283 / 0.288 | 0.312 / 0.280 | +0.16 / +0.15° |
| B′ s54 | 0.279 / 0.279 | 0.290 / 0.296 | −0.04 / 0.00° |

On the fresh panel (7042-7081, rolled from the same archives beside the verdicts and not entering them; the
statue stands on all 40, with pads 0.302 / 0.304), the 1M archives ended more panel seeds early than on 3042-3081:
s50 three, 7047 (402), 7049 (193) and 7077 (213), with 37 / 37 seeds passing the pad and the duty and coverage bars;
s54 six, 7044 (209), 7049 (197), 7055 (243), 7067 (254), 7073 (241) and 7077 (309), with 34 / 34. Both 2M archives
read 40 / 40 / 0. The median pads on the seeds that stood were s50 0.299 / 0.279 at 1M and 0.311 / 0.281 at 2M,
s54 0.277 / 0.278 and 0.290 / 0.295. No registered archive was rolled on this panel, so it has no registered
comparison.

**Seed 50's probe.** Its smoothed gap held above 0 from 409600 (the registered sign-only rule's onset, so it
fails that rule too) and above 0.02 from 458752, which it stayed above for 128 updates, to 1.5M. Its raw gap
averaged +0.038 over 0.5-1M, +0.032 over 1-1.5M and +0.014 over 1.5-2M: a positive gap of about +0.035 over its
hold, about a fifth of the control's +0.17 to +0.19. After 1.5M the smoothed gap fell below 0.02, apart from
returns of one to nine updates, and stayed above 0 through 2.4M, apart from three updates at 2.33-2.34M (raw
+0.008 over 2-2.4M). It is not the near-zero hold B′'s margin was set against (§5, The critic probe's sign-only
rule). Seed 54's smoothed gap stayed below zero after 0.27M, where one update reached +0.015 (raw −0.034, −0.033
and −0.066 over the same windows), like B s43's after its early excursion (smoothed peak +0.175 at 0.25M).

**No physical lean followed** by 2.4M, the latest evaluation in seed 50's copied files: from 1M to 2M its hip pitch DC
stayed at 0.19-0.32°, its worse ankle at −0.29 to −0.10° and its ankle L−R within −0.16 to +0.28°, against the
control's hip lean of 6° at 1M. Seed 54's were 0.25-0.36°, −0.30 to −0.09° and ±0.21°, and at its later evaluations
(2.1-2.3M, the latest in its copied files) 0.30-0.44°, −0.21 to +0.20° and +0.05 to +0.65°.

**Seed 50 fell more early on.** At 0.5-1M 11.5% of its training episodes ended in falls (tilt 27, skull low 24,
nosedive 12), against 8.4% for s54 and 3.3 / 6.5% for B s43 / s44, under the 18.7% bar; at 1-2M 4.3%. Both seeds'
evaluations ended one to five of 40 episodes early at most points from 0.2-0.3M to 1.3-1.5M, and none after 1.5M
(s50) or one at 2.2M and 2.3M (s54); seed 50's notebook flagged the 92.5% full-horizon plateau at 0.6M and 1.2M.

**B′'s early ends.** At 1M every registered seed ended 3063, 3069 or both early (§5, Results of the registered screen:
A s43 3069, A s44 both, B s43 3069, B s44 3063), and B′'s allowance of one was set knowing them: it covers each of
registered arm B's 1M archives, which ended one each, but not A s44's, which ended both. Both B′ seeds ended both at
1M, so each exceeds the allowance on the two panel seeds it was set knowing, and s54 also ended 3057, which no
registered archive ended. On 3063 and 3069 the B′ ends resemble the registered ones in the reports: they came at steps
219-251 (162-354 in the registered archives), with the right foot carrying 0.08-0.15 of the load (0.00-0.20). 3057
does not: it ended at step 517, with the left foot carrying the smaller share (0.24 against 0.76) and its left
metatarsal pad unloaded (share and duty 0). None of B′'s early ends, on either panel, was traced. At 2M neither B′
seed ended any, nor did B s43 or A s44; B s44 still ended 3063 and A s43 3069. The B′ seeds also fell more in training
at 0.5-1M (above), though not at 1-2M (4.3 and 3.7% against B s43 / s44's 1.1 / 5.3%); these comparisons cross the T4
/ CPU difference and the training seeds (§8). Seed 50 also fails the probe, so the arm's verdict does not rest on the
allowance; seed 54's rests on it alone. The fresh panel (above), which does not enter the verdicts, shows the 1M early
ends are not confined to the panel seeds the allowance was set knowing: both 1M archives also ended more than one
there. Of its nine early ends, three came with the right foot light, as on 3063 and 3069, at steps 213-402 with
0.09-0.26 of the load, against 162-354 and 0.00-0.20 on those two in every archive (s50's 7047 and 7077, s54's 7077);
six with the left foot light, as on 3057, but at steps 193-254 with 0.03-0.16, against its 517 and 0.24 (s50's 7049
and five of s54's six). Each had the light foot's metatarsal pad at duty 0, as every early end on 3042-3081 had.

**For arm C.** B′ failed on one of the screen's lean readouts, seed 50's critic lean probe, though no lean
followed (above), and on something else, the early ends of both seeds' 1M archives. Under its Then paragraph the
work goes to arm C (§6), whose changes aim at drift, and arm C's own commit, which fixes its base and its whole
screen (the probe's rule and the early-end allowance included) before it trains, says how it answers the early
ends.

## 6. Not on this branch

- **Arm C.** The registered screen's arm A result points here (§5, Results of the registered screen), and B′ failed
  (§5, Results of B′), so it is next. Its base (arm A, or arm B with mirror-KL) and the screen that judges it are to
  be fixed in its own commit before it trains, and that commit says how it answers the 1M early ends on which both B′
  seeds failed. Arm A drifted left-right rather than forward: the pad-load term below aims at the pad it unloaded, the
  broad component at a forward lean it did not show. Two changes, both needing code:
  - the leg term's broad component: `leg_home_pose_broad_fraction = 0.25`, `leg_home_pose_broad_scale = 6.0`. That
    is about six lines in `environments/velociraptor_mongoliensis/base_env.py` (its soft-home-pose call passes
    no broad arguments; `reward_functions.reward_soft_home_pose` takes them). Past about 0.1 rad the narrow term
    pulls back more weakly than the 0.5 / 0.20 term does.
  - a window-aggregated pad-load term on the Compsognathus `support_geom_coverage_weight` model, opt-in, sized
    against the +172 noise trade and calibrated on the deterministic and noisy statue.

  The plan for arm C (drafted 2026-12-09, decisions settled 2026-12-10) is in
  `velociraptor_stance_2026_11/ARM_C_PLAN.md`. It puts the pad-load term on arm A's recipe, leaves the broad component
  out, runs arm B's training beside it on new seeds, and lists corrections to this section and to §2 and §8.
  `TELEMETRY.md` beside it ranks the logging that would help.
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
- Arm A held fore-aft balance (CoM 0.062-0.063 m at 0.5-1M, hip lean under 0.5°) but drifted left-right and unloaded
  the right pad (§5, Results of the registered screen). T. rex r10 arm L had this leg term and still went onto its
  toes until the CoP band was added.
- From 4M a late fall cluster sits at episode steps 150-250 (seed 42: 58 of 70 training falls, 17 of 22
  evaluation falls). It is unexplained, and no raptor run with the critic phase off exists to test the clock.
- The screen ran two seeds per arm. Both arm A seeds unloaded the right pad; whether that is chance or an
  asymmetry in the plant or the resets is unchecked.
- B′'s three changed rules were set after seeing these runs (§5, The amended screen B′). Its null-model figures
  come from three arm series (B s43, B s44, A s43); the controls and A s44 enter only through their onsets. The fall
  traces, the reset-noise ablations and the null model were run from a session scratchpad and are not committed;
  their inputs are the runs' Drive folders and archives.
- Each training seed's four environments are seeded seed to seed + 3, so the registered screens' seeds 43 and 44
  shared environment seeds with each other and with the controls (42-49). B′'s 50 and 54 (50-57) and the certify
  seeds 58 and 62 (58-65) share none, at four environments.
- The B′ seeds trained on T4 GPU runtimes and the registered seeds on CPU runtimes (neither on the L4 the Launch
  paragraph assumed), so their policy updates ran on different hardware and B′'s runs are not like-for-like with the
  registered ones. Seed 54, also on a T4, showed no lean preference, so the T4 does not by itself produce one; with
  two seeds on T4s, whether the hardware changes the odds is untested. Comparisons across the two cross that
  difference, and the training seeds, two against two: at 0.5-1M the fall shares were 11.5 and 8.4% on the T4 against
  3.3 and 6.5% for arm B on CPU (5.6 and 6.1% for arm A), and the 1M archives ended two and three panel seeds early
  against one and one (one and two for arm A); at 1-2M the fall shares (4.3 and 3.7% against 1.1 and 5.3%) and the 2M
  early ends (none and none against none and one) do not differ that way.
- Seed 50's probe held above 0.02 from 458752 to 1.5M while its hip pitch DC stayed under 0.4° through 2.4M and its
  pads stayed at the statue's level at 1M and 2M; in the control the probe led the lean (§5, The critic probe's
  sign-only rule). Whether the probe predicts a lean under the arms' 1.0 / 0.05 leg term is open: under the 0.02
  margin it has fired on two arm seeds, A s43 (an early excursion that ended by 0.66M) and B′ s50 (a hold to 1.5M),
  and neither leaned forward (hip pitch DC under 0.5° to 2M).
- No live readout watches the ankle split, which is how arm A drifted; the worse-ankle readout reads the 1M
  evaluation only.
