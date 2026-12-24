# Mesozoic Labs - Roadmap & Timeline

> Progress summary updated December 13, 2026

This roadmap covers phases 0 through 6. Each phase builds on
the previous one. Items within a phase can often be worked in parallel.

Legend: `[x]` done | `[-]` in progress | `[ ]` not started

> Run metrics in this roadmap are intentionally not copied here. The generated
> [species catalog](SPECIES_CATALOG.md#training-results), backed by versioned result summaries,
> is the public source for provenance-labelled historical results and current stage budgets.

> **Update (2026-12-10, decision D-D82):** the behaviors took their role names. The recipe labels
> `stance` and `walk` are `hold` and `locomote` (`recover` is unchanged); the stage ids `stance`,
> `locomotion` and `recovery` are `hold`, `locomote` and `recover`, with their config files, run
> folders (`01_hold`, `02_recover`, `03_locomote`, or `02_locomote` with no recover stage) and
> `ancestors/<id>/` records; and the gate kinds `stance_quality/v1`, `/v2`,
> `stance_quality_heading/v1` and `recovery_quality/v1` are `hold_quality/v1`, `/v2`,
> `hold_quality_heading/v1` and `recover_quality/v1`. The `command_tracking/v1` profiles `walk`
> and `follow` keep their names. Where this roadmap names the old ones it records the names of
> their dates; the old names are refused naming the new ones, and results saved under them do not
> resolve. Phase 3's Stegosaurus curriculum, not yet started, uses the new names.

---

## Progress Summary

The [package metadata](../pyproject.toml) gives the current development
version. The versions in the phase table are roadmap milestones.

All nine registered land models, including the [Triceratops robot](SPECIES_CATALOG.md#triceratops_horridus-robot),
can train `hold → locomote → follow_direction` on flat ground. Follow changes heading
and speed within an episode and tests stops and restarts. The
[training guide](TRAIN_DIRECTION_AND_TERRAIN.md#follow-direction-on-flat-ground)
shows how to run it. Randomized terrain remains a separate pilot.

A configured stage means training is available. Certification requires a
checkpoint that passes the gate for its model and task. See the
[generated catalog](SPECIES_CATALOG.md) for the gates and
[recorded results](SPECIES_CATALOG.md#training-results) for published evidence.

| Phase | Name | Status | Done | Remaining |
|-------|------|--------|------|-----------|
| **0** | Clean Slate (v0.2.0) | **COMPLETE** | 5/5 items | — |
| **1** | First Steps (v0.3.0) | **In Progress** | 10/12 items | Brachiosaurus Stage 3; Stage 3 terminal-bonus rescale (design debt); both moot since D-D59 removed the hunt (2026-11-23) |
| **2** | Into the Wild (v0.4.0) | **In Progress** | 0/8 items | Flat-ground Follow is available. Policy validation and [terrain contact](TRAIN_DIRECTION_AND_TERRAIN.md#legacy-terrain-and-direction-pilots) remain open. |
| **3** | Evolution (v0.5.0) | **In Progress** | 2/9 items | Dibothrosuchus and Compsognathus landed early; rest blocked on Phases 1-2 |
| **4** | The Pack (v0.6.0) | Not Started | 0/6 items | Blocked on Phase 3 species |
| **5** | Hyperdrive (v0.7.0) | **Retired** (D-D17) | 3/5 items | — (JAX SAC and large-scale experiments dropped) |
| **6** | Life Finds a Way (v1.0.0) | Not Started | 0/5 items | Blocked on Phases 2-4 |

### Historical milestones

These notes describe the models, checkpoints and stage names at the dates
shown. The current training instructions are [above](#progress-summary).

**Focus on 2026-10-05** — the behavior recipes
([BEHAVIOR_RECIPES_PLAN.md](BEHAVIOR_RECIPES_PLAN.md)). T-Rex, Velociraptor,
Compsognathus and the Compsognathus robot have certified stance and walk
nodes, though the 2026-09-28 gait audit found three of the five certified
walkers hopping; the Dibothrosuchus and Brachiosaurus sessions remain
([NEXT_STEPS.md](NEXT_STEPS.md)). The cleanup's 0.3.9 gate has landed, and
0.3.9, the clean base release, was tagged on 2026-10-02
([CLEANUP_PLAN_2026_09.md](CLEANUP_PLAN_2026_09.md), D-D21); `main` now
carries the development version `0.4.0.dev3` (from 2026-11-24, at the
maintainer's request once the hunt removal and the command-driven walk
were done; `0.4.0.dev2` from 2026-10-27, at the maintainer's decision of
2026-10-25 20:13 UTC to bump it once the work then in hand was done;
`0.4.0.dev1` from 2026-10-12, when training restarted on the D-D33
names). The deferred cleanup PRs, in the
order of the cleanup plan's §3.1 item 5, which follows the maintainer's
answers of 2026-10-02, come before the direction and terrain nodes
(consolidation PR-8..PR-15, [CONSOLIDATION_PLAN_2026_09.md](CONSOLIDATION_PLAN_2026_09.md))
and the gait-quality work ([GAIT_QUALITY_PLAN_2026_09.md](GAIT_QUALITY_PLAN_2026_09.md)),
which build on 0.3.9. The phase items below are the long-range plan they
feed. On 2026-10-05 the maintainer paused the consolidation after PR-10
until one or two species walk well (walk, not hop or limp); the next work
is training the walkers (the consolidation plan's status table).
Historical summaries exist for Velociraptor PPO/SAC, T-Rex PPO, and
Brachiosaurus PPO; their provenance and metrics are shown in the generated
[species catalog](SPECIES_CATALOG.md#training-results).

> **Update (2026-11-24):** the hunt and the prey are removed (decision
> D-D59; the 2026-11-23 update below), and with them the four historical
> summaries just named. Every model's plant moved in one revision
> (`configs/plant_versions.toml` note 24), so the certified nodes named
> above no longer load and every stance and walk retrains. The walk is now
> the first stage with a live command on all seven models (decisions D-D60
> to D-D62): it follows a forward cruise command and stands still on a zero
> one, judged by the walk profile of `command_tracking/v1`, whose bars are
> provisional and not yet shown attainable; D-D62 (16) leaves the open
> risks to the maintainer. *2026-11-25:* the first of them, per-step
> tracking, is decided by D-D63 (2): a stride-averaged tracking measure in
> the reward and the gate, implemented by the next decision row. The other
> risks stay open. *2026-11-26:* D-D64 implements it: at a moving command
> the walk's tracking is scored on a one-stride trailing mean, under the
> panel protocol `command_panel/v2`, so at a command it matches every
> reference walk clears the in-tolerance fraction and the speed ratio (the
> T. rex and Allosaurus fail heading_settle on their scripted starts, and
> since physics r2 the adult Triceratops's clears the first on only 18 of 20
> episodes, 2026-12-24); the
> bars stay provisional, no controller has passed a committed walk panel,
> and the other risks stay open. At that point direction following was
> planned and the terrain recipes had no compatible parent.

---

## Phase 0 — Foundation & Code Quality (Weeks 1-3)

Quick wins that pay dividends on everything that follows. Low effort, high leverage.

### Milestone: v0.2.0 — "Clean Slate"

- [x] **Externalize reward configs to TOML files**
  - Create `configs/` directory with per-species, per-stage TOML files (per model,
    `configs/<species>/<embodiment>/`, since decision D-D33)
  - Refactor the training scripts and env constructors to load from config
  - Enables rapid reward experimentation without code changes
  - _Dependency: None_

- [x] **Register the Gymnasium environments**
  - `environments/__init__.py` registers every model of the species manifest in the
    `MesozoicLabs` namespace (decision D-D33; each species' env module called
    `gym.register` before it)
  - Users can then do `gym.make("MesozoicLabs/VelociraptorMongoliensis-Anatomical-v0")` after `import environments`
  - Auto-registration on `import environments`; the `pyproject.toml` entry-point
    groups first added for this were never read by Gymnasium and were deleted
    (cleanup CU-7a, #572)
  - _Dependency: None_

- [x] **Developer tooling**
  - Add `.pre-commit-config.yaml` with Ruff (format + lint), mypy
  - Add `[tool.mypy]` and `[tool.ruff]` sections to `pyproject.toml`
  - Add `pytest-cov` to dev dependencies; set coverage threshold (70%+)
  - Replace `print()` with `logging` module in training scripts
  - _Dependency: None_

- [x] **Package metadata & distribution prep**
  - Add authors, license, URLs, classifiers to `pyproject.toml`
  - Add `CHANGELOG.md` with semantic versioning
  - Add `CONTRIBUTING.md` with code style, PR process, testing requirements
  - Add GitHub issue templates (bug report, feature request, new species)
  - _Dependency: None_

- [x] **Testing improvements**
  - Add reward function unit tests (specific scenarios → expected values)
  - Add curriculum stage transition tests (config loading, reward changes)
  - Add `pytest-cov` coverage reporting to CI
  - _Dependency: None_

**Exit criteria:** All three species pass mypy, Ruff, and 70%+ test coverage.
Config-driven reward weights are loaded for at least one species.

---

## Phase 1 — Complete Core Training (Weeks 3-8)

Finish what's started: all three species fully trained through the 3-stage
curriculum with published results and reproducible checkpoints.

> **Update (2026-09-13):** since Phase A of
> [BEHAVIOR_RECIPES_PLAN.md](BEHAVIOR_RECIPES_PLAN.md) (merged 2026-09-12)
> each species publishes stand, walk and hunt as separately certified
> deliverables on one certified trunk, and a later run reuses that trunk
> (`curriculum --trunk-from`, the notebook's `TRUNK_FROM`) instead of
> retraining it; "fully trained" below means every deliverable certified.

> **Update (2026-11-23):** decision D-D59 removed the hunt: every chain now
> ends at walk, and the published deliverables are stance, walk and, on the
> T-Rex and both Compsognathus models, recover. The four historical ladder
> summaries under `results/` (three from March 2026, which the v0.3.0 items
> below published, and the Brachiosaurus run of 2026-07-18) were deleted with it (`results/README.md`
> names the last commit that holds them). Walk becomes command-driven, and
> following a commanded direction is the path after walk. The stage-3 items
> below record the plan before that day.

Stage 3 task names below are simulation labels: T-Rex "bite success" is fixed
head-geom contact (the model has no articulated jaw), and Brachiosaurus
`food_reach` is a head-tip distance threshold rather than physical food contact.

### Milestone: v0.3.0 — "First Steps"

- [x] **Publish historical Velociraptor 3-stage summaries**
  - [x] Record PPO and SAC run summaries with explicit provenance status
  - [x] Record reward curves, training GIFs, final evaluation metrics
  - [ ] Publish checkpoints as GitHub release artifacts
  - _Dependency: Phase 0 config externalization (helpful, not blocking)_

- [-] **Complete Brachiosaurus 3-stage training**
  - [x] Publish the existing PPO run summary as historical and unverified
  - [-] Improve and rerun the Stage 3 head-tip distance task
  - _Superseded (2026-11-23, decision D-D59): the food-reach stage and its
    food target are removed, and the summary was deleted with the hunt
    results; the Brachiosaurus chain is stance then walk._
  - _Dependency: None (parallel with Velociraptor)_

- [x] **T-Rex environment buildout**
  - [x] Implement `TyrannosaurusRexAnatomicalEnv` subclass (env, tests, training script)
  - [x] The MJCF model, assets, and Gymnasium registration exist
  - [x] Publish the existing PPO run summary as historical and unverified
  - [ ] Run Stages 1-3 with SAC
  - _Dependency: None (parallel with other species)_

- [x] **Automated curriculum transitions**
  - Build `CurriculumManager` class that monitors eval metrics
  - Auto-advance stages when performance thresholds are met
  - `CurriculumCallback` for SB3 integration (stops training on threshold)
  - `curriculum` subcommand in all training scripts for end-to-end runs
  - Per-stage thresholds defined in TOML config `[curriculum]` sections
  - `thresholds_from_configs()` helper to extract thresholds from TOML
  - _Dependency: Phase 0 config externalization_

- [x] **W&B experiment tracking integration** (removed in November 2026: unused; TensorBoard remains the run logger)
  - Add `wandb` to optional dependencies
  - `WandbCallback` for SB3 logs per-component rewards and hyperparameters
  - Save git commit hash and full config snapshot per run
  - Video recording of evaluation episodes via `WandbCallback(video_env=...)`
  - _Dependency: None_

- [x] **Expanded evaluation metrics** (gait symmetry, cost of transport and stride frequency removed in
  November 2026: they measured the wrong thing, and nothing but log lines read them)
  - Gait symmetry (left/right contact balance; no phase difference is computed)
  - Cost of transport (energy / distance / weight)
  - Stride frequency and regularity
  - Forward velocity consistency (std dev)
  - Time-to-target (for Stage 3)
  - `LocomotionMetrics` class with `aggregate_episodes()` for multi-episode reports
  - _Dependency: None_

- [x] **Dockerfile for containerized training**
  - Python 3.13-slim base with MuJoCo headless rendering (`MUJOCO_GL=osmesa`)
  - Installs training dependencies via `pip install -e ".[train]"`
  - Packages `environments/` and `configs/` for cloud deployment
  - _Dependency: None_
  - _Retired by D-D17 (cleanup PR-A2;
    [BEHAVIOR_RECIPES_PLAN.md](BEHAVIOR_RECIPES_PLAN.md) §6.2): the
    `Dockerfile` and `.dockerignore` are removed and recoverable from the
    `0.3.8` tag and git history_

- [x] **Vertex AI cloud training guide**
  - Step-by-step guide for single-stage and full curriculum training on GCP
  - GCS checkpoint persistence configuration
  - Parallel multi-species training job submission
  - Machine type recommendations and cost estimates
  - Spot/preemptible VM configuration for cost savings
  - Published at `website/docs/training/vertex-ai.md`
  - _Dependency: Dockerfile_
  - _Retired by D-D17 (cleanup PR-A2): the guide and
    `scripts/setup_vertex_ai.sh` are removed and recoverable from git history;
    `/docs/training/vertex-ai` returns 404_

- [x] **Full linting and type-checking compliance**
  - Fixed 92 Ruff lint errors, formatted 25 files, fixed 40 mypy type errors
  - All checks pass: `ruff check`, `ruff format`, `mypy` (0 errors)
  - All 155 tests passing with pytest
  - _Dependency: Phase 0 developer tooling_

- [x] **Codebase consolidation**
  - Extracted shared training logic into `environments/shared/train_base.py` (~2,000 lines removed)
  - Extracted shared test utilities into `environments/shared/test_env_base.py` (~500 lines removed)
  - Moved common reward calculations to `BaseDinoEnv` helper methods (~300 lines removed)
  - Centralized sensor constants and VecNormalize defaults in `environments/shared/constants.py`
  - Created shared reward test helpers in `environments/shared/tests/reward_test_helpers.py`
  - Cleaned up unused website exports and naming inconsistencies
  - Consolidated SB3 training into the parameterized `notebooks/sb3_training.ipynb`
  - See [CODE_CONSOLIDATION.md](CODE_CONSOLIDATION.md) for full implementation plan
  - _Completed: 2026-03-19_

- [x] **SAC VecNormalize reward-normalization fix**
  - Disabled `norm_reward` for SAC in `create_vec_env` (replay buffer stores
    rewards at write time — running return stats drift across training, so old
    samples end up with inconsistent scale relative to new ones; also
    destabilises SAC's auto entropy coefficient)
  - Forwarded `gamma` to VecNormalize so discounted-return stats match the
    algorithm's discount factor instead of silently defaulting to `0.99`
  - PPO unchanged (on-policy, no replay buffer)
  - _Completed: 2026-04-18_

- [ ] **Stage 3 terminal-bonus rescale (reward design debt)**
  - _Superseded (2026-11-23, decision D-D59): the Stage 3 hunt tasks and
    their bonuses are removed, so there is nothing left to rescale; the
    lines below record the debt as it stood._
  - Stage 3 `strike_bonus` / `bite_bonus` / `food_reach_bonus` are all
    `1000`, ~2 orders of magnitude larger
    than accumulated per-step shaping. This produces a bimodal,
    non-stationary return distribution that VecNormalize was papering over.
  - Likely contributor to the underperforming Brachiosaurus Stage 3 run
    (food_reach is the sparsest of the three Stage 3 tasks).
  - Proposed fix, validation plan, open questions, and risks captured in
    [investigations/REWARD_SCALE_REDESIGN.md](investigations/REWARD_SCALE_REDESIGN.md).
  - Breaking change to reward landscape — no cross-boundary checkpoint
    resume; historical reward curves get a discontinuity.
  - _Dependency: SAC VecNormalize fix (done) so the rescale is evaluated
    against a clean algorithm configuration_

**Exit criteria:** All three species have published training results (PPO + SAC),
downloadable checkpoints, a fully automated end-to-end curriculum pipeline, and
consolidated codebase with shared training/test infrastructure.

---

## Phase 2 — Simulation Realism & Robustness (Weeks 8-14)

Make the simulation closer to reality and the policies more robust. This is the
critical bridge between "cool demo" and "transferable research."

### Milestone: v0.4.0 — "Into the Wild"

- [-] **Domain randomization** — friction, mass, servo-gain and force-limit
  randomisation are done, as opt-in shared features (below); joint damping and
  gravity are not started
  External pushes exist in another form: the recover stages of T-Rex and the
  Compsognathus pair train against scheduled pushes (`perturbation_*` `[env]`
  keys, `environments/shared/perturbation.py`), as the task rather than as
  randomization of later stages.
  - [x] **Per-episode physics randomisation** (2026-11, design record
    [TRICERATOPS_ROBOT_PORT_2026_11.md](TRICERATOPS_ROBOT_PORT_2026_11.md) §6;
    `environments/shared/episode_physics.py`): six opt-in `[env]` keys, each
    `None` (off) or `(low, high)`. Each episode restores the nominal plant
    (exact copies taken at the model's first episode) and writes one draw of
    its own stream, before the keyframe is loaded. Off for every model: a
    species opts in by listing the keys in its constructor.
    - [x] **Ground friction** (`randomize_friction`): an ABSOLUTE sliding
      coefficient, one per episode, on every floor geom and the species'
      friction geoms (every colliding animal geom unless it narrows them),
      not the multiplicative `friction_range` planned here, so the range reads
      in the units of a measured coefficient and means the same on every model.
    - [x] **Mass** (`randomize_body_mass_scale`, per animal body, mass and
      inertia; `randomize_total_mass_scale` and `randomize_payload_kg`, the
      whole animal and an added payload, in a trainer's rollout envs only).
    - [x] **Actuator strength**, split in two: `randomize_actuator_kp_scale`
      (per position servo, kp with its bias term, damping kept) and
      `randomize_actuator_force_limit_scale` (per force-limited actuator, both
      ends of `forcerange`), in place of one `actuator_strength_range`.
  - **Joint damping** (`joint_damping_range`): Per-joint multiplicative scaling
    each episode (e.g. `[0.9, 1.1]`). Simulates wear, temperature variation,
    and model uncertainty in joint dynamics.
  - **Gravity perturbation** (`gravity_range`): Additive offset on Z-gravity
    each episode (e.g. `[-0.5, 0.5]` around -9.81 m/s²). Prevents overfitting
    to the exact gravity constant.
  - **External force perturbations** (`push_force_scale`, `push_interval`):
    Random 3D pushes applied to the root body every N steps during the episode
    (e.g. 5 N every 100 steps). Most impactful single technique for locomotion
    balance recovery.
  - Introduce in Stage 2+ configs only — Stage 1 (balance) should train
    without perturbations so the agent learns to stand first. The 60 cm
    Triceratops robot of the design record (§8) departs from this on purpose:
    it randomises in both its stages, hold included, as its build does.
  - _Dependency: Phase 1 (need working trained policies to evaluate against)_

- [-] **Sensor noise & action delay** — observation noise and the action delay
  are done, as opt-in shared features (below); accelerometer bias drift and
  touch-sensor thresholds are not started
  - [x] **Observation noise** (2026-11, design record
    [TRICERATOPS_ROBOT_PORT_2026_11.md](TRICERATOPS_ROBOT_PORT_2026_11.md) §7;
    `environments/shared/observation_noise.py`): per-segment keys in place of
    one `obs_noise_scale`. `observation_noise_std` is `None` (off) or a table
    of observation segment (the plant contract's segment names for the
    model's observation schema) to standard deviation, in each segment's own
    units; the command is never noised. Additive Gaussian noise on the
    observation `BaseDinoEnv.step()` returns, after `_get_obs()` and the
    command recompute, never on the reset observation; each noised unit
    segment (the root's projected gravity, on every current heading-free
    schema) is renormalised. A trainer's rollout envs are noised, and every
    other env only when
    `observation_noise_eval` is true. It draws from its own stream, never
    `np_random`, and sits inside the env, before `VecNormalize`. Off for every
    model: a species opts in by listing the keys in its constructor.
  - Add accelerometer bias drift model
  - Add touch sensor activation thresholds
  - [x] **Action delay** (2026-11, design record
    [TRICERATOPS_ROBOT_PORT_2026_11.md](TRICERATOPS_ROBOT_PORT_2026_11.md) §5):
    `actuation_delay_range_s` and `actuation_delay_eval_s` in `[env]`, in
    seconds, each a whole number of physics steps
    (`environments/shared/actuation_delay.py`). A FIFO in `BaseDinoEnv.step()`
    hands every control target to the plant k physics steps late, the FIFO
    primed with the reset ctrl. A trainer's rollout envs draw k per episode
    from the range; every other env holds the fixed evaluation value (or
    draws from the range when it is `None`). The delay
    is counted in physics steps, not control steps, so it may be shorter than
    one control step. Off for every model: a species opts in by listing the
    keys in its constructor.
  - All noise parameters in TOML config `[env]` sections, disabled by default
  - _Dependency: Phase 0 config externalization_

- [-] **Terrain diversity** — piloted: randomized heightfield terrain landed
  as an evaluation-only pilot pipeline (#540/#541, 2026-09-15; D-D9); certified
  terrain nodes wait for consolidation PR-8..PR-13 and the heightfield-contact
  investigation ([KNOWN_ISSUES.md](KNOWN_ISSUES.md))
  - Implement heightfield-based procedural terrain (sinusoidal, rough, steps)
  - Add slopes (5-15 degrees) as training variants
  - Add varying ground friction zones
  - Parameterize terrain difficulty for curriculum integration
  - _Dependency: None_

- [ ] **MuJoCo model improvements**
  - Tune contact parameters (condim, solref, solimp) per foot geom
  - Add actuator dynamics (time constants, force limits)
  - Improve collision geometry (more detailed foot/claw shapes)
  - _Dependency: None_

- [-] **Turning and steering** — the flat-ground `follow_direction` stage
  continues from a passed `locomote` checkpoint. Its `command_tracking/v1`
  gate uses the `follow` profile to judge changing commands, including turns.
  The [guide](TRAIN_DIRECTION_AND_TERRAIN.md) explains the provisional
  thresholds and which checkpoints qualify. D-D59 retired the earlier
  plan to steer toward prey.

- [ ] **Stage 4: Prey Pursuit (predator species only)**
  - _Superseded (2026-11-23, decision D-D59): the prey object left every
    scene (`configs/plant_versions.toml` note 24), so there is no prey to
    pursue; following a commanded direction is
    the path after walk. The plan below is kept as written._
  - Add a 4th curriculum stage where prey moves on predefined paths
  - `PreyPath` module with four path types: straight retreat, angled
    retreat (30-60 degree offset), smooth arc, and zigzag evasion
  - Path type, speed, and stochastic parameters randomised per episode
    to prevent memorisation and encourage a robust pursuit policy
  - Prey position updated each simulation step via mocap body
  - `prey_velocity` (3D) added to predator observation spaces so the
    agent can anticipate prey movement (zeros in stages 1-3 for
    backward-compatible observation dimensions across all stages)
  - TOML configs: `prey_path_types`, `prey_speed_range`, longer episodes
    (1500 steps), and higher approach reward weight
  - Curriculum threshold: 10% strike/bite success rate on moving prey
  - Applies to Velociraptor and T-Rex only (Brachiosaurus food is static)
  - Bridges the gap between static targets (Stage 3) and fully learned
    prey behaviour (Phase 4), forcing the agent to develop heading
    correction, speed modulation, and sustained pursuit
  - _Dependency: Phase 1 Stages 1-3 + turning and steering_
  - _Shape (2026-09-13): under [BEHAVIOR_RECIPES_PLAN.md](BEHAVIOR_RECIPES_PLAN.md)
    this lands as a new deliverable node with a `warm_start_from` edge off the
    certified walker (the follow-direction leaf of Phase D is its first step),
    and any new observation dims go through the Phase C reserved command
    slots rather than per-stage zero padding._

- [ ] **Reactive scripted prey**
  - _Superseded (2026-11-23, decision D-D59): see Stage 4 above._
  - Extend Stage 4's predefined prey paths with reactive evasion behaviours
  - Prey behaviors: flee when predator is within range, random wandering,
    dodge on approach (reactive to predator position, not just clock-based)
  - Configurable prey speed, perception radius, and evasion strategy
  - _Dependency: Stage 4 prey pursuit foundation_

- [ ] **Hyperparameter optimization**
  - Add Optuna integration for systematic sweeps (adding a tuning backend is a
    new decision under D-D17)
  - Sweep over learning rate, batch size, entropy coefficient, gamma
  - Run for Velociraptor first, then transfer best configs to other species
  - _Dependency: an experiment tracker for sweep results (TensorBoard today)_

**Exit criteria:** Policies can walk on rough terrain, handle noisy observations,
recover from pushes, and chase moving prey (predefined paths in Stage 4,
reactive evasion in scripted prey). Published ablation studies showing the
impact of each robustness technique.
_The prey-chasing clause is superseded by D-D59 (2026-11-23): there is no prey
object; following a commanded direction takes its place._

---

## Phase 3 — Advanced RL & New Species (Weeks 14-22)

Deepen the RL capabilities and expand the species roster.

### Milestone: v0.5.0 — "Evolution"

- [ ] **Custom policy networks**
  - Two-stream architecture: proprioception branch + exteroception branch
  - Implement via SB3 `CustomActorCriticPolicy`
  - Benchmark against default MLP on every implemented species
  - _Dependency: Phase 1 (need baselines to compare against)_

- [ ] **TD3 algorithm support**
  - Add TD3 training configs alongside PPO and SAC
  - Compare sample efficiency and final performance
  - _Dependency: Phase 0 config externalization_

- [ ] **Recurrent policies (LSTM/GRU)**
  - Add `sb3-contrib` with `RecurrentPPO`
  - Useful for partially observable scenarios and memory-dependent tasks
  - _Dependency: None_

- [ ] **Hierarchical RL architecture**
  - High-level controller: selects goals (approach, circle, strike, retreat)
  - Low-level controller: executes locomotion primitives
  - Options framework or feudal architecture
  - _Dependency: Phase 2 turning/steering_

- [x] **Dibothrosuchus elaphros (erect-limbed crocodylomorph)** — delivered
  ahead of this phase
  - MJCF model: 8.65 kg, 1.24 m gracile quadruped with hindlimbs longer than
    forelimbs and paired paramedian osteoderm rows
  - **First non-dinosaur in the roster.** The locomotion problem is the erect,
    parasagittal posture that separates terrestrial crocodylomorphs from the
    sprawl of a modern crocodilian
  - **What makes it different from Brachiosaurus:** the other quadruped is
    175 kg with longer *front* legs and reaches *up* for stationary food;
    this one is 8.65 kg with longer *hind* legs and snaps *down* at small
    moving prey. It exercises the shared quadrupedal infrastructure at the
    opposite end of the scale
  - Curriculum: balance (hold the erect stance), locomotion (diagonal-pair
    walk), snap (snout-contact proxy on a 0.06 m prey sphere — the smallest
    stage-3 target in the roster); the snap and its prey were removed by
    decision D-D59 (2026-11-23), so the chain is stance then walk
  - Generalizing the shared MJX observation dispatch to admit a second
    quadruped bumped every species' `policy_interface_revision`; no
    observation dimension, layout, or value changed
  - _No training runs published yet_

- [ ] **Deinonychus (pack hunter species)**
  - MJCF model: mid-size bipedal raptor, optimized for agility
  - Gymnasium environment with pack-hunting-compatible observation space
  - Single-agent training first, multi-agent in Phase 4
  - _Dependency: Phase 1 (use Velociraptor as template)_

- [x] **Compsognathus (small fast biped)** — delivered ahead of this phase
  - Landed in #521 as two embodiments, the anatomical model
    (`MesozoicLabs/CompsognathusLongipes-Anatomical-v0`) and a twelve-servo robot prototype
    (`MesozoicLabs/CompsognathusLongipes-Robot-v0`); both have certified stance and
    walk nodes ([NEXT_STEPS.md](NEXT_STEPS.md) §2)
  - MJCF model: small, lightweight, fast
  - Focus on speed and agility benchmarks
  - Good candidate for eventual physical robot (small, cheap)
  - _Dependency: Phase 1 (use Velociraptor as template)_

- [ ] **Stegosaurus (armored quadrupedal defender)**
  - The [standalone anatomical reference](../examples/stegosaurus_stenops/README.md) provides the
    articulated MJCF, level-ground walking controller and measured foot contacts. Gymnasium
    integration and the training curriculum are future work.
  - **First defensive species** — fundamentally different from all existing
    forward-attack species. Agent must orient its *rear* toward threats and
    swing the thagomizer, flipping the reward structure entirely.
  - **Unique biomechanics:**
    - A rearward center of mass increases the share of weight supported by the hindlimbs
    - Tail is the active weapon (unlike head-forward predators), requiring
      rotational/pivoting locomotion rather than linear sprinting
    - Tail mass contributes to turning inertia
    - Slow, deliberate quadrupedal gait — emphasis on stability over speed
  - **Curriculum (3 stages):**
    1. **Hold** — learn a stable stance with a rear-biased load distribution
    2. **Locomote** — slow quadrupedal walking with turning/pivoting emphasis
    3. **Tail Defense** — detect approaching threat, pivot to orient rear
       toward threat, swing thagomizer for contact (defensive strike bonus)
  - **What makes it different from Brachiosaurus:**
    - Brachiosaurus reaches *up* (neck); Stegosaurus strikes *behind* (tail)
    - Brachiosaurus moves toward food; Stegosaurus holds ground against threats
    - Introduces rotational control as the primary locomotion objective
  - Reuses quadrupedal infrastructure from `BaseDinoEnv` and Brachiosaurus
  - _Dependency: Phase 1 (use Brachiosaurus as quadrupedal template)_

- [ ] **Benchmark suite**
  - Standardized evaluation scenarios: flat, slope, rough, perturbation
  - Automated benchmark runner producing structured JSON reports
  - Leaderboard across species, algorithms, and training configs
  - _Dependency: Phase 2 terrain diversity_

**Exit criteria:** 7 species in the roster (including the first defensive species),
hierarchical policies demonstrating goal-directed behavior, published benchmark
results across algorithms.

---

## Phase 4 — Multi-Agent & Ecosystem (Weeks 22-32)

The signature feature: coordinated pack hunting and interspecies dynamics.

_Since decision D-D59 (2026-11-23) no model has a prey or a hunt task, and
the Phase 2 scripted prey these items depend on is superseded; the hunting
items below, and the Deinonychus pack-hunter species of Phase 3, are the
long-range plan as written before it and would need a new task design._

### Milestone: v0.6.0 — "The Pack"

- [ ] **Multi-agent environment framework**
  - PettingZoo-compatible multi-agent wrapper around BaseDinoEnv
  - Shared physics simulation with multiple dinosaurs
  - Configurable number of agents and species mixing
  - _Dependency: Phase 3 Deinonychus species_

- [ ] **2-agent cooperative hunting**
  - Two Deinonychus coordinating to corner prey
  - CTDE (centralized training, decentralized execution)
  - Emergent flanking and herding behaviors
  - _Dependency: Multi-agent framework + Phase 2 scripted prey_

- [ ] **Predator-prey with learned prey**
  - Train prey (Compsognathus) to evade
  - Train predator (Velociraptor/Deinonychus) to catch
  - Co-evolution / self-play training loop
  - _Dependency: Multi-agent framework + Compsognathus species_

- [ ] **Inter-agent communication**
  - Learned latent message passing between pack members
  - Analyze emergent communication protocols
  - _Dependency: 2-agent cooperative hunting_

- [ ] **Pre-trained model zoo**
  - Publish all checkpoints on Hugging Face Hub
  - Per-model, per-stage, per-algorithm checkpoints
  - Include training configs and evaluation results
  - Loading script: `load_pretrained(ModelId("velociraptor_mongoliensis", "anatomical"), stage=3, algo="sac")`
  - _Dependency: Phase 3 (need a critical mass of trained models)_

- [ ] **Web-based visualizer**
  - MuJoCo WASM build or Three.js renderer
  - Load and run pre-trained policies in the browser
  - Interactive: change target position, apply perturbations
  - _Dependency: Pre-trained model zoo_

**Exit criteria:** Compelling demo of pack hunting with emergent coordination.
Model zoo with downloadable checkpoints. Browser-based interactive demo.

---

## Phase 5 — JAX/MJX & Performance (retired)

_Retired by D-D17 (2026-09-26; [BEHAVIOR_RECIPES_PLAN.md](BEHAVIOR_RECIPES_PLAN.md)
§6.2): Stable-Baselines3 is the only training, evaluation and evidence backend
until every species' stage chain and behavior is certified. Cleanup PR-B
removed what this phase had completed (the MJX environment, the JAX-native PPO
pipeline and its notebook, the species ports) and dropped its open items
(JAX-native SAC, large-scale training experiments) and its exit criteria. The
removed code is recoverable from the `0.3.8` tag (`afad625`) and git history.
The frozen MJX interface core PR-B kept for the species' policy-interface
digests was removed once Brachiosaurus and Dibothrosuchus, the last two,
declared themselves SB3-only (`configs/plant_versions.toml` note 23;
[PLANT_CONTRACT.md](PLANT_CONTRACT.md)). Adding a backend
back is a new decision ([CLEANUP_PLAN_2026_09.md](CLEANUP_PLAN_2026_09.md)
§4.10). The mjlab pilot item was retired unrun by D-D17 as well; its scaffold is
recoverable from the same tag._

---

## Phase 6 — Sim-to-Real & Hardware (Weeks 32-48+)

**Status: planned.** Physical robot construction and sim-to-real policy transfer
are roadmap goals. The repository does not currently include a hardware prototype,
a ROS 2 bridge, or published sim-to-real validation results.

- **Where hardware goes** (2026-11-22): this repository holds the simulation, the
  anatomical and robot models. The physical build, with its design files, firmware
  and bench data, has [its own repository](https://github.com/mesozoic-labs/triceratops-robot). The high-level hardware notes (parts
  and costs, sizes tried, lessons learned and the current plan) are in
  [hardware/](hardware/README.md). The first planned build is a 60 cm Triceratops,
  chosen on 2026-11-18 and adopted for building on 2026-11-27 (the build's decision
  D41; adopting it orders nothing). The D-D33 note and the milestones below (the
  hardware abstraction layer, the ROS 2 bridge and the Compsognathus prototype)
  predate this split.

- **The 60 cm Triceratops robot in simulation** (2026-11-28): the adopted design is
  the robot model `triceratops_horridus/robot`, derived by a script from the build's
  own MuJoCo model, cited by commit ([its README](../environments/triceratops_horridus/README.md),
  [design record](TRICERATOPS_ROBOT_PORT_2026_11.md)). It trains on the main
  pipeline's Hold, Locomote and Follow stages and was the first model to turn on the
  shared opt-in sim-to-real features: the actuation delay, the per-episode physics
  randomisation and the observation noise. Its first stance round (two seeds,
  30 Nov 2026) failed its certificates, and a second is set (the build's D67); no
  policy of it runs on hardware.

- **Where robot code goes** (decision D-D33, 2026-10-11): a robot is an
  embodiment of its species, at `environments/<species>/robot/` and
  `configs/<species>/robot/` beside the anatomical model, as the Compsognathus
  robot is ([SPECIES_NAMING.md](SPECIES_NAMING.md)). What robots share (servo
  and IMU models, system identification, and the ROS 2 bridge behind an
  optional extra) goes in one shared package, `environments/shared/robot/`,
  never per species. None of it is built yet.

### Milestone: v1.0.0 — "Life Finds a Way"

- [ ] **Hardware abstraction layer**
  - Unified interface for sim and real: `step(action) → obs`
  - Servo command mapping (simulation units ↔ PWM/position/torque)
  - Sensor data normalization to match simulation observation format
  - _Dependency: Phase 2 sensor noise (policies must handle noisy input)_

- [ ] **ROS 2 bridge**
  - Gymnasium ↔ ROS 2 topic bridge
  - Publish joint commands, subscribe to sensor data
  - Integration with RViz for monitoring
  - _Dependency: Hardware abstraction layer_

- [ ] **Compsognathus physical prototype**
  - 3D-printed frame, servo-driven joints
  - ESP32 or Raspberry Pi onboard controller
  - IMU + joint encoder sensor suite matching simulation
  - Match MJCF model mass/dimension specs
  - _Dependency: Phase 3 Compsognathus species + HAL_

- [ ] **Sim-to-real transfer pipeline**
  - System identification: auto-tune MJCF parameters from real data
  - Policy distillation/quantization for embedded deployment
  - Real-world evaluation protocol and metrics
  - _Dependency: Physical prototype + domain randomization policies_

- [ ] **Documentation & publication**
  - Full technical report on sim-to-real transfer results
  - Open-source hardware design files (STL, BOM, assembly guide)
  - Blog post / video walkthrough
  - _Dependency: Successful sim-to-real demo_

**Exit criteria:** Physical robot walking with a policy trained entirely in
simulation. Open-source hardware designs. Published results.

---

## Timeline Overview

```
         Wk 1     Wk 4     Wk 8     Wk 14    Wk 22    Wk 32    Wk 48
          |        |        |         |         |         |         |
Phase 0:  |████████|        |         |         |         |         |
          | Foundation     |         |         |         |         |
Phase 1:  |    ████|████████|         |         |         |         |
          |     Core Training        |         |         |         |
Phase 2:  |        |    ████|█████████|         |         |         |
          |        | Simulation Realism         |         |         |
Phase 3:  |        |        |     ████|█████████|         |         |
          |        |        |  Advanced RL + Species     |         |
Phase 4:  |        |        |         |     ████|█████████|         |
          |        |        |         |  Multi-Agent + Ecosystem   |
Phase 6:  |        |        |         |         |     ████|█████████|
          |        |        |         |         | Sim-to-Real + HW  |
```

## Versioning Plan

| Version | Phase | Name | API Stability |
|---------|-------|------|---------------|
| v0.2.0 | 0 | Clean Slate | Config format may change |
| v0.3.0 | 1 | First Steps | Env API stable, config format stable |
| v0.4.0 | 2 | Into the Wild | Observation space grows (prey_velocity for predators), Stage 4 added (superseded by D-D59: no prey; command-driven walk and follow-direction instead) |
| v0.5.0 | 3 | Evolution | Multi-species API stable |
| v0.6.0 | 4 | The Pack | Multi-agent API stable |
| v0.7.0 | 5 | Hyperdrive (retired, D-D17) | — |
| v1.0.0 | 6 | Life Finds a Way | Full API freeze, PyPI publish |

## Key Dependencies (Critical Path)

```
Config externalization (P0) → Automated curriculum (P1) → Domain randomization (P2)
                                                        → Sensor noise (P2)

Velociraptor training (P1) → Custom networks (P3) → Hierarchical RL (P3)
                           → Terrain (P2) → Benchmark suite (P3)

Locomotion (P1) → Turning (P2) → Stage 4 prey pursuit (P2) → Reactive prey (P2) → Multi-agent (P4)
                                                                                 → Learned prey (P4)
(The prey-pursuit branch above is superseded by D-D59, 2026-11-23: Locomotion → command-driven walk → follow-direction.)

Compsognathus species (P3) → Physical prototype (P6) → Sim-to-real (P6)
Sensor noise policies (P2) → HAL (P6) → ROS 2 bridge (P6)
```
