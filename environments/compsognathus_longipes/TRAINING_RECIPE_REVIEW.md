# Compsognathus longipes training recipe review

## Anatomical control at 100 Hz

Interface r9 takes five 2 ms physics steps per decision. Hold scores seconds
2–10. The additional 20-second diagnostic measures drift from second 4 and
cannot change the selected checkpoint. The 50 Hz robot retains its own recipe.

At zero heading all 40 zero-action trials (3042–3081) were clean. Mean return
was 4,569.4, maximum drift 0.16 mm. This single heading cannot certify Hold.
[Push recovery](RECOVERY_CALIBRATION.md) remains a separate test.

### Check against a known failure

Replaying a saved 6.45M-step policy on reset 48001 reproduced 94.80 mm of
net drift at 50 Hz. The same policy queried at 100 Hz drifted 0.25 mm.
The peak one-second 25 Hz action RMS fell from 0.05225 to below 0.000001.
Replay holds the weights fixed. It cannot predict convergence at either rate.
The report tracks both 25 Hz and every-other-step commands because the latter
move to 50 Hz under the new controller.

### Early PPO comparison

Each arm collected eight updates on four CPU environments, 20.48 simulated
seconds per worker per update. The previous recipe at `e8612182` used 32,768
decisions and the current recipe used 65,536. For each seed, both completed
ten short evaluations at their own horizon and two paired 20-second trials
at zero heading. The table shows the larger net drift in each pair, in mm.

| Training seed | 50 Hz policy | 100 Hz policy | Zero action |
|---|---:|---:|---:|
| 42 | 0.028 | 0.009 | 0.015 |
| 60 | 0.049 | 0.054 | 0.031 |
| 80 | 0.030 | 0.045 | 0.036 |

All trials maintained bilateral support during the measured endurance window.
Neither arm reproduced the late instability in eight updates. Keep the current
reward weights until full runs can compare the selected and final policies
with zero action across headings and training seeds. Checkpoint returns at
different horizons have different scales.

```bash
for seed in 42 60 80
do
  python -m environments.compsognathus_longipes.scripts.probe_ppo_updates \
    --embodiment anatomical --seed "$seed" --updates 8 --output "/tmp/hold-$seed"
done
```

## Historical recipe and measurements at 50 Hz

September 8, 2026. Applies separately to the anatomical and robot variants.
Reviewed against repository revision `21dfa4521b0822f0bee60be927893c2099c139c7`
and Stable-Baselines3 2.9.0. This is an experimental recipe update, not a
claim of learned balance, walking, or recovery.

**Hold protocol update, 2026-12-12.** Both embodiments now require a
six-heading certificate. For a new run, use the current [anatomical](../../configs/compsognathus_longipes/anatomical/hold.toml)
or [robot](../../configs/compsognathus_longipes/robot/hold.toml) criteria.
The touch-duty limits and consecutive evaluations below describe earlier
runs. See the [robot measurements and migration steps](../../docs/investigations/BIPED_HOLD_2026_12.md).

## Evidence and reference choice

Tyrannosaurus rex is the project's successful reference for the updated
training workflow. Successful older Velociraptor mongoliensis and
Brachiosaurus altithorax runs are historical context; their recipes have not
been qualified on the updated code base. Package version alone is insufficient:
compare captured commit, plant identity, task, and gate configuration.

The August 21 Tyrannosaurus rex run `20260821_142144` trained stance for
11,001,856 steps in 13h 7m 9s and passed its independent stance evaluation.
Its first numerical screening pass was at 6.75M steps, with three consecutive
qualifying evaluations by 6.85M. These are different milestones from the full
training duration. Sources: [stage summary](https://drive.google.com/file/d/1GyFVI-C0Gq90wBz1lszv3sDTu5BdcT4K/view),
[screening history](https://drive.google.com/file/d/1Diq_PTuitJAS8EeYyUDdfzRx7pPXYLw1/view),
and [independent stance report](https://drive.google.com/file/d/1rk90nXWhLwRwfmJVzOiC-y4HBdZ1a8co/view).

The new anatomical Compsognathus run `20260908_140150` was only at 151,552
steps in the September 8, 14:10 UTC snapshot. At 150k, its evaluation mean
length was 44.3 of 1,000 steps, with no full-horizon episodes. Approximate KL
was about 0.215 and clip fraction about 0.70 in the latest recorded update.
That supports investigating update size; it does not diagnose eventual
failure. Sources: [evaluations](https://drive.google.com/file/d/1dDjWD-hCFPlp6FuKOP8Rr8iFvmsN6NWI/view)
and [diagnostics](https://drive.google.com/file/d/1UeJXzemOddzhKv91m8wZ7RwYZoYwKt-v/view).
There is no corresponding full robot training result in this review.

The earlier proposed 6M budget was not established by compatible successful
Compsognathus runs. The revised **11M stance ceiling** gives the experiment
the same sample allowance as the current Tyrannosaurus rex reference, including
time beyond its first stance pass. It is not a predicted time to learn.
The **notebook's stage cells normally train the full allowance**, then apply
the publication gate; a passing screening evaluation does not stop that
training call. The shared CLI's `curriculum` runner can advance early after
its consecutive gate passes. Budget notebook stance for approximately 11M
steps, allowing for a final partial-rollout overshoot.
Timesteps count aggregate environment interactions across workers; do not
multiply the budget by the number of environments. Wall-clock time depends on
the plant, runtime, evaluation cost, and worker configuration.

## Recipe changes

Both Compsognathus variants receive the same PPO update controls, while keeping
their distinct plants, task thresholds, and checkpoint identities.

| Setting | Original Compsognathus recipe | Revised stance | Revised later stages |
|---|---|---|---|
| Stage allowance | 1M stance; 3M each later stage | 11M | 3M each, still pilots |
| Learning rate | Constant `3e-4` | Linear `3e-5` to `1e-5` | Same |
| KL early stopping | Unset | `target_kl=0.03` | Same |
| Entropy coefficient | Constant `0.005` | `0.005` to zero over 7M | `0.005` to `0.001` over 2M |
| Stage-entry warm-up | Implicit shared defaults | None | Explicit 100k steps, clip `0.02`, entropy `0.005` |
| Network / initial log std | `[128,128]` / `-2` | Preserved | Preserved |
| Rollout / batch / epochs | 1024 / 64 / 5 | Preserved | Preserved |
| Discount / GAE | `0.99` / `0.95` | Preserved | Preserved |

The previous shared warm-up implicitly boosted entropy to `0.02`. Keeping it
at `0.005` avoids that fourfold bonus increase during stage transitions. The
existing PPO warm-up constrains clipping and entropy; its LR scaling option
is SAC-specific. The existing locomotion reward ramp remains in effect.

Budgets and stage-entry settings live in the shared curriculum table, so the
11M ceiling and `0.005` transition entropy also apply to SAC. SAC's optimizer
table is unchanged and its entropy remains automatically tuned; PPO's entropy
decay callback is not used for SAC. This review does not qualify SAC learning.

The PPO sweep ranges included `3e-5` until D-D17 retired the sweeps (cleanup
PR-A, 2026-09-27). Their 100k-step trials were only wiring and early-stability
probes: rankings at that budget could not select a converged controller or
evaluate a 7M entropy schedule.

## What transfers, and what does not

- **KL control:** SB3 documents that clipping alone does not prevent large
  updates. In version 2.9, `target_kl=0.03` stops the remaining optimizer work
  when sampled approximate KL exceeds `1.5 * target_kl` (0.045). It is not a
  hard bound and does not undo earlier updates. Clip fraction measures policy
  probability ratios outside the clipping interval, not actuator saturation.
  See [PPO parameters](https://stable-baselines3.readthedocs.io/en/v2.9.0/modules/ppo.html)
  and [the implementation](https://stable-baselines3.readthedocs.io/en/v2.9.0/_modules/stable_baselines3/ppo/ppo.html).
- **Schedules:** SB3 accepts learning rates expressed in remaining training
  progress; the repository already constructs these schedules and its separate
  entropy callback. The endpoints and duration are project hypotheses informed
  by Tyrannosaurus rex, not universal PPO prescriptions. See
  [learning-rate schedules](https://stable-baselines3.readthedocs.io/en/v2.9.0/guide/examples.html#learning-rate-schedule).
- **Exploration and capacity:** the PPO paper's MuJoCo experiments do not
  imply that every biped needs a large network or a positive entropy bonus.
  Preserve Compsognathus's smaller network and `log_std_init=-2`; copying the
  reference's default zero log std would increase initial standard deviation
  about 7.4-fold. Entropy decay does not force the learned action standard
  deviation to zero. See [PPO, sections 5–6 and Appendix
  A](https://arxiv.org/pdf/1707.06347). *Amended 2026-10-07 (decision D-D26):*
  on the anatomical model `-2` is also a measured ceiling. On physics r2 (its
  toe armature included) with the soft-cubic leg residual, the zero-action
  statue under zero-mean action noise on the stance task reaches the horizon
  on 40/40 episodes at σ 0.10, on 151/160 at σ 0.135, this recipe's initial
  standard deviation (four seed blocks of 40, each 37–39), and on 0/40 at σ
  0.20 (median 130–180 steps over two noise streams). The initial σ sits
  within 1.5× of that cliff, so a larger `log_std_init`, an entropy bonus that
  lets the learned σ grow, or a later stage that raises it trains on a plant
  that falls; watch the learned standard deviation and re-measure the cliff
  with any plant or interface change. On the r1 plant with the linear residual
  the statue fell at σ 0.135 in a median of 12 steps, which is why both
  certified r1 stances learned a noise-robust march instead.
- **Physical scale:** Compsognathus acts at 50 Hz while the reference Tyrannosaurus
  rex environment acts at 100 Hz. Do not copy discount factors, force thresholds,
  noise, joint residual magnitudes, or reward coefficients without checking
  their meaning on this plant. Those settings and both MJCF models are preserved.
- **Stopping:** leave automatic reward-collapse stopping unarmed for this first
  qualification experiment. The shared resolver uses an infinite floor when
  no floor is specified. A statue reward alone cannot calibrate the timing of
  healthy exploration dips. Baseline reporting remains advisory and advancement
  gates remain enforced. Do not copy Tyrannosaurus rex's measured statue constants.

This changes several update controls together. A better result would support
the combined recipe, not identify which individual change caused it.

## Next full-run protocol

1. Use an updated checkout and a fresh runtime/run directory. Select
   `Compsognathus longipes`, `ALGORITHM="ppo"`, `N_ENVS=4`, `SEED=42`, and
   `QUICK_TEST=False` in the SB3 notebook. Start with the stance stage. Its
   existing loader reads the revised TOMLs; no additional notebook section is
   needed. Repeat separately for `Compsognathus longipes (Robot)`.
2. Capture the zero-action baseline and preserve run provenance, stage config,
   evaluation/gate histories, diagnostics, and each policy's matching
   VecNormalize sidecar. Zero action already supports standing; approaching
   its reward is a useful reference, not proof of active recovery. A reward-only
   baseline warning is not the stance gate's verdict.
3. Review at roughly 1M, 3M, 6M, 9M, and the stage end. These are diagnostic
   checkpoints, not new pass/fail deadlines. Compare full-horizon fraction,
   support duty and its bound, reward, action variation, KL, clip fraction,
   and learned standard deviation. Repeated non-finite values or broken
   artifacts require investigation; an early reward dip alone does not.
4. Require the current stance gate for each variant: at least 40 evaluation
   episodes, at least 95% full horizon, mean unsupported duty at most 2%, its
   one-sided 95% upper confidence bound at most 2%, reward at least 1,800,
   and three consecutive qualifying screening evaluations. Measure duty on
   full-horizon episodes after 200 settling steps. Require the selected
   checkpoint's independent publication evaluation too; the last or
   highest-return checkpoint alone is insufficient.
5. Before calling the recipe reliable, repeat with additional training seeds
   (for example 43 and 44) and independent evaluation seeds, keeping settings
   and version identifiers fixed. Evaluate biological and robot variants
   independently. SB3's [experiment guidance](https://stable-baselines3.readthedocs.io/en/v2.9.0/guide/rl_tips.html)
   supports multiple seeds, separate evaluation, and environment-specific tuning.

Both variants take their mechanical gate settings from
[Tyrannosaurus rex's stance configuration](../../configs/tyrannosaurus_rex/anatomical/stance.toml),
including the 200-step settling window and 40-episode panel. The window is
20% of each 1,000-step horizon: **4 seconds** at Compsognathus's 50 Hz control
rate and **2 seconds** at Tyrannosaurus rex's 100 Hz rate. The control rates,
horizons, models, and reward functions are unchanged. Locomotion and target
reaching retain their 20-episode minimum; all three advancing stages require
three consecutive passing checkpoint evaluations.

The fixed reward rail of 1,800 is 60% of both variants' 3,000-point stance
ceiling and approximately 60% of the anatomical zero-command baseline
(2,998.74), matching the fraction used by Tyrannosaurus rex's fixed threshold
(`2,100 / 3,495.2`). The robot's
baseline and learned performance must still be evaluated independently.
This rail does not automatically normalize rewards by the baseline. Archived
probe JSON retains its original 1,500 rail and mechanical criteria as
historical evidence; already-running experiments retain their captured settings.

Existing checkpoints remain plant/task compatible because optimizer settings
and budget do not change the environment identity. Resuming with the optimizer changes above
is a **mixed-recipe continuation**, with inherited normalization, learned action
standard deviation, and optimizer state. It is useful for exploration but is
not a fresh test of this recipe. Do not relabel the already-running experiment
or overwrite its captured settings. A duration-only control, if needed, should
use the original optimizer settings with the same 11M allowance and seeds.

## Recovery and qualification limits

This recipe review originally covered stance → locomotion → target reaching.
The subsequent [recovery extension](RECOVERY_CALIBRATION.md) adds an opt-in
push-recovery pilot with a separate physical calibration. Bilateral support
remains a diagnostic: the shared stance gate sets no minimum bilateral duty.
Passing therefore does not establish sustained two-foot loading, disturbance
recovery, or a moving gait.

The recovery extension implements reproducible, physically scaled
perturbations; seeded evaluation panels; a measured zero-action/held-action
comparison; and a physical recovery judge measured separately on each variant.
It uses the shared task/provenance and frozen gate machinery, while learned
policy qualification remains outstanding and recovery remains non-advancing.
Copying Tyrannosaurus rex's shove forces or declaring a recovery stage alone
would not supply that evidence. The robot's head and tail remain fixed and unpowered.

## Original September 8 optimizer validation

These historical checks preceded the current stance-gate alignment. Validation
used MuJoCo 3.10.0, SB3 2.9.0, Gymnasium 1.3.0, NumPy 2.3.5, and PyTorch 2.9.0+cpu.

| Check | Result |
|---|---|
| Focused physical, environment, configuration, gate, schedule, and catalog regressions | 420 passed; the generated catalog was refreshed and its previously failing freshness check rerun successfully |
| Real shared-trainer and notebook integration | 8 passed across both variants and PPO/SAC |
| Live updates and checkpoint reloads | LR schedules, KL forwarding, entropy decay, and stage warm-up release verified |
| Model and task changes | Environment tables, gate thresholds, SAC optimizer tables, and policy architectures compared against the parent and preserved; plant manifest current |
| Generated interfaces | Species catalog and README regenerated and checked; notebook code parses |
| Python style and typing | Full `environments/` Ruff lint/format and CI mypy command pass (304 source files), using the lint job's dependency versions |
| Reusable probe CLI | Four-arm end-to-end smoke passed with `--updates 1`; configuration mapping explicitly matches the shared trainer's stage-key type |

The [bounded optimizer probe](scripts/probe_ppo_updates.py) compared the original
and revised stance settings on the same current implementation. Each of four
arms collected 32,768 steps with four environments and seed 42: eight complete
rollout/update cycles using the production network, minibatches, and horizon.
The `learn()` target remained the full configured stage allowance so this
short probe did **not** compress the 11M learning-rate or 7M entropy schedules.
All policy parameters remained finite. Exact configurations, versions, per-cycle
measurements, and raw illustrative evaluations are in
[ppo_recipe_probe_v1.json](data/ppo_recipe_probe_v1.json).

| Variant | Mean approximate KL: original → revised | Mean clip fraction: original → revised |
|---|---:|---:|
| Anatomical | 0.1442 → 0.0153 | 64.2% → 14.5% |
| Robot | 0.0949 → 0.0147 | 58.7% → 13.6% |

Each cycle reached its fifth attempted PPO epoch. The epoch counter and mean
KL log do not establish whether a late minibatch triggered KL early stopping.
These results support smaller early update sizes, not an isolated benefit from
the KL backstop or long entropy schedule. Ten held-out deterministic episodes per
arm were deliberately below the certification panel size. Anatomical mean
length increased from 156.1 to 272.7 steps, but full-horizon episodes fell from
1/10 to 0/10. Robot full-horizon episodes increased from 9/10 to 10/10 while
mean reward decreased. These mixed outcomes cannot qualify or rank learned
balance; the existing gates still need full, independent evaluation.

Reproduce the eight-cycle probe from a Git checkout containing the pinned
baseline commit, with the training dependencies installed:

```bash
python -m environments.compsognathus_longipes.scripts.probe_ppo_updates --output /tmp/compso-probe
pytest environments/shared/tests/test_compsognathus_longipes_training.py
```

The reusable CLI was refactored from the executed probe, preserving its training
and evaluation operations. Its configuration snapshots may differ in comments
and descriptive wording from the final TOMLs; environment and optimizer values
are captured in the evidence. Full 11M-step qualification runs, multi-seed
learning, locomotion, and recovery performance are not established by these checks.

## Amendment (2026-10-07): the anatomical plant revision and its stance gate

*Appended 2026-10-07; the sections above keep their September 8 evidence.*
Decision D-D26 revised the anatomical model (physics r1 → r2, policy interface
r2 → r3; `configs/plant_versions.toml` note 15): the tail's mass at one
density, a metatarsus that clears the floor, digit II medial on both feet,
toe-joint armature against a numerical heel chatter of the MTP servo, and
`CompsognathusBiologicalEnv` (now `CompsognathusLongipesAnatomicalEnv`), whose soft-cubic leg residual lets the statue
survive this recipe's initial exploration noise (above). Its stance task
gains the stance-quality reward terms, which recovery inherits, and its
stance certifies under `stance_quality/v2`, judged after the stage on the
handoff pair. For the anatomical variant this replaces three statements
above: the stance gate in the protocol's step 4 is now v2 (at least 37 of 40
panel episodes clean on floor truth, with no hop in the settle or after it,
and reward rails at 2,740, 0.60 × the r2 statue's 4,570.4 under the new terms
rounded to the nearest 10, and at 0.60 × the statue panel the report rolls);
the 1,800 rail applies to the robot only, and the 2,998.74 baseline above is
the physics-r1 statue's; and existing anatomical checkpoints are no longer
plant compatible, because the plant contract refuses every physics-r1
checkpoint. The optimizer settings, budgets, network and `log_std_init` are
unchanged. Two 200k-step PPO runs on the r2 stance task (seeds 11 and 12)
kept a statue-like deterministic mean, clean on 40/40 under v2, while their
stochastic rollouts bounced (clean on 0/20); that shows only that the mean
does not drift to a march or a hop early, and the trex physics-r8 runs
entered a hop regime by 2–4M steps (seed 42 froze into it by 6.5M, while
seed 44 left it at 5–6M). Train at least two seeds of the anatomical stance
(the maintainer's plan) on the policy-interface revision of the heading-free
observations the maintainer chose on 2026-10-07 for this species and the
T. rex (one PR after this revision and before either trains, where the
spawn-yaw probe becomes a gate check; a stance trained on the current
observation, which reads the world heading, would be stranded by it:
`docs/GAIT_QUALITY_PLAN_2026_09.md` §15), and judge each stance on seeds
3042–3081 and again on 7042–7081. The gate does not see everything on this
plant: a two-foot bounce that lands under 2 body weights, a foot lifted for
less than half a control step and a weight shuttle faster than 1 Hz all
certify (`docs/KNOWN_ISSUES.md`). So before a certified stance is used, roll
it once more with the floor-truth recorder and count each foot's lift-offs
over the window (a foot at or under 0.1 N on a substep; the statue has none,
σ 0.03 command noise 53–99 a foot, the scripted flutters 130–190) and view
the root height for a steady rhythm (σ 0.03 noise moves it through
0.6–0.9 mm, the certified 5 Hz bounce 1.0–1.1 mm); neither number is a bar,
because they overlap the admitted noise. The robot's recipe and gate are
unchanged.
