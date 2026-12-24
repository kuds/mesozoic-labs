# Contributing to Mesozoic Labs

Thanks for your interest in contributing! This document covers the development
workflow, code standards, and how to submit changes.

## Repository Layout

```
mesozoic-labs/
├── environments/
│   ├── <species>/        # one package per species, named by its binomial (docs/SPECIES_NAMING.md)
│   │   ├── base_env.py   # the species base class <Species>Env, shared by its embodiments
│   │   ├── <embodiment>/ # one model: anatomical, or a robot of the species
│   │   │   ├── env.py    # <Species><Embodiment>Env and the embodiment's body data
│   │   │   └── assets/   # MuJoCo MJCF model <species>_<embodiment>.xml
│   │   ├── scripts/      # view_model.py and species tools
│   │   ├── tests/
│   │   └── README.md     # with a Models table, one column per embodiment
│   └── shared/           # base environment, training CLI, stage manifests, curriculum and gates,
│                         # plant contract, result bundles, species catalog generator, harnesses
│                         # and the shared tests
├── configs/              # species_manifest.toml, the plant-contract, certification and digest
│                         # files, and configs/<species>/<embodiment>/ per model with its
│                         # stages.toml, stage TOMLs and behavior recipes
├── media/                # what the website takes from here: the species catalog JSON and the training
│                         # videos with their posters
├── tools/                # scripts that draw the models for the website's turntables and 3D explorer
├── notebooks/            # Jupyter and Colab notebooks (.ipynb only)
├── notebook_support/     # Python helpers for notebooks run from a source checkout
│   ├── colab/            # runtime setup and dependency installation
│   └── sb3/              # training sessions, curricula and saved reports
├── results/              # curated run summaries and GIFs (see results/README.md)
├── docs/                 # plans, records, living reference and the generated species catalog
│                         # (map: docs/README.md)
├── examples/             # standalone MuJoCo experiments, with common scenes and measurements in shared/
└── deploy/               # training jobs on Google Batch
```

The documentation site (Docusaurus) has a repository of its own,
[mesozoic-labs/website](https://github.com/mesozoic-labs/website). Clone it beside this one: the scripts in `tools/`
write into it there. Below, a path that starts with `website/` is a path in that clone.

For registered environments a model is the pair (species, embodiment). `environments/<species>/` holds
species-level material and `environments/<species>/<embodiment>/` holds one
registered model. Its identifiers follow the rule in
[docs/SPECIES_NAMING.md](docs/SPECIES_NAMING.md).

## Development Setup

```bash
git clone https://github.com/mesozoic-labs/mesozoic-labs.git
cd mesozoic-labs

python -m venv .venv
source .venv/bin/activate

# Install with all development dependencies
python -m pip install -c constraints.txt -e ".[all]"

# Install pre-commit hooks
pre-commit install
```

## Code Style

Run the same checks as CI from the repository root. Ruff lints notebook
cells and leaves their JSON formatting to Jupyter. Both Ruff and mypy
check the Python helpers in `notebook_support/`.

```bash
ruff check environments/ examples/ tools/ notebook_support/ notebooks/ .github/scripts/ conftest.py
ruff format --check environments/ examples/ tools/ notebook_support/ notebooks/ .github/scripts/ conftest.py
mypy environments/ examples/ tools/ notebook_support/ .github/scripts/ conftest.py --ignore-missing-imports
```

Use `ruff check --fix` or `ruff format` on the files you changed to apply fixes.

CI runs mypy with and without Stable-Baselines3. To reproduce the training
job's type checks, create a fresh Python 3.12 environment and install the
CPU build of PyTorch before the development dependencies.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.13.0"
python -m pip install -c constraints.txt -e ".[all]"
mypy environments/ examples/ tools/ notebook_support/ .github/scripts/ conftest.py --ignore-missing-imports
```

The `dev` extra, pre-commit hooks and CI use the same Ruff and mypy versions.
Keep the mypy hook's Gymnasium version in sync with `constraints.txt`. Several
shared packages also check untyped function bodies and unused type ignores.
Expand the mypy override in `pyproject.toml` as each package passes both jobs.
[`test_ci_tool_pins.py`](environments/shared/tests/test_ci_tool_pins.py) checks that they agree.
The hooks exclude model assets, behavior recipes, plant manifests, `plant_versions.toml`
and recovery calibrations because even whitespace edits can change their digests.

### Moving Python APIs

Use documented public imports in new code. For example, use
`environments.shared.result_bundle.sha256_file` for portable file hashes.
For helpers with a compatibility alias in `train_base`, use the owning module
in new code and tests. Patch `policy_loading._ensure_sb3` where the trainer
looks it up. Existing callers can still import it through `train_base`.

When moving an exported name, keep its old import path working and test
that both names resolve to the same object. Check scripts, notebooks,
documented examples and serialized checkpoints before retiring the alias.
An old checkpoint can still import a class by its original module name even
when a repository search finds no callers. Document the replacement and
migration in the changelog. Remove the alias only after supported callers
have migrated and older supported checkpoints still load, or as part of an
announced compatibility break.

## Running Tests

```bash
# Run all tests
pytest

# Run tests for a specific species
pytest environments/velociraptor_mongoliensis/tests/ -v

# Run with coverage
pytest --cov=environments --cov-report=term-missing
```

### CI checks

Python CI runs the shared and species suites on Python 3.11, 3.12 and 3.13.
The two Stable-Baselines3 jobs run in parallel. The curriculum job handles
the curriculum, critic phase and resume continuation modules. The other job
handles the remaining integration tests and training smoke tests. Keep each
module in one job so expensive fixtures run once. Adding the `full-ci` label
to a PR expands the training cases and adds the full heading comparison.
Nightly and manual runs use the same expanded selection.

The package check builds a wheel from the source distribution, installs it in
a clean environment and runs every model outside the checkout. Keep tests and
their checkout-only fixtures out of the wheel. Training from a wheel writes to
`logs/` under the current directory. Source installs keep the checkout's
`logs/` default. Use `--output-dir` to choose a different location.

Site PRs run keyboard and accessibility checks (`website/ACCESSIBILITY.md`)
on desktop and narrow screens. The nightly site run also scans every built page.

### Generated data and coverage

After changing a model, a stage config, a manifest entry, a notebook path, a
video or a result summary, regenerate the generated public data (the root
README's species and notebook tables, `docs/SPECIES_CATALOG.md` and
`media/species.generated.json`) and verify it, as CI does:

```bash
python -m environments.shared.species_catalog
python -m environments.shared.species_catalog --check
```

The website copies the catalog, the videos and their posters from `media/`. So
a change to a model page takes a second pull request: once your change here is
merged, pull the new data in the website, as its README explains, and edit the
page there. The website also copies the two octopus trials from `examples/` and
the figures of the model pages. If you move one of those files, change its path in
the website's `scripts/pull-labs-data.mjs` too.

All tests must pass before submitting a PR. We target 70%+ code coverage;
CI's `coverage` job requires all six matrix results and the individual SB3
results before it combines them and applies `fail_under = 70`. Update the
expected file list when adding a coverage producer.
Coverage counts all of `environments/` except tests and the hand-run or
one-off files that `[tool.coverage.run] omit` in `pyproject.toml` names one
by one, each with its reason, so a new script or harness counts unless you
add an entry. An entry names a file that no test imports by name and that
feeds no gate (`environments/shared/tests/test_coverage_config.py` checks
the first and holds the certification code and the statue baselines in);
`harnesses/digest_snapshot.py` is the one exception, checked by its own CI
step.

## Adding a marine reference

1. Put the standalone MJCF and its controller under `examples/<genus>_<epithet>/`. Describe the animal's
   habitat, which measurements come from fossils, and what you chose for the reconstruction. Specify what
   the simulation represents. An animal from the sea can be the basis for either a free swimmer or a dry
   mechanism study. See the [fin swimmer](examples/nanaimoteuthis_haggarti/README.md) and
   [tabletop arm](examples/keuppia_levante/README.md).
2. Choose physics and measurements for the experiment. For a fully submerged swimmer, reuse the
   [shared water preset and trajectory sampler](examples/shared/README.md#add-another-fully-submerged-animal).
   Choose the animal's mass, buoyancy, fluid geoms and actuator layout. A seafloor crawler also needs
   terrain contact. For a dry mechanism, use gravity, joints and surface contacts appropriate to the bench.
   For soft anatomy that crosses joints, MuJoCo skins can follow several bodies. The anatomical
   Velociraptor uses the [skin builder](environments/shared/skin_builder.py) for this. The anatomical
   T. rex wears a [sculpted skin exported from Blender](https://github.com/mesozoic-labs/mesozoic-skins/blob/main/tools/export_training_skin.py). Give collision,
   mass and fluid response to the underlying physics geoms. Compare trajectories before and after a
   visual change, and inspect both the resting and fully actuated poses for gaps or detached detail.
3. Publish a reproducible scripted trial. For swimming, measure forward and lateral travel, heading and
   depth from a common starting pose. Compare to the same model with neutral controls and with fluid forces
   disabled. For an arm, report tendon tension, tip displacement and return error. Put the run commands,
   pass criteria, measured results and replay alongside the model.
4. Add an animal profile under `website/src/pages/animals/` and a directory entry in
   `website/src/data/animals.ts`. Link the profile, experiment and replay from the
   [marine examples](README.md#marine-animal-examples) and the
   [aquatic modeling guide](https://mesozoiclabs.com/docs/aquatic-models). Label the animal's habitat, the simulated
   medium and the controller on the profile.

Scripted references run directly in MuJoCo. To make an animal selectable for policy training, also
implement a Gymnasium environment with observations, actions, rewards and evaluation criteria for
its task. The steps below cover registration and the training catalog.

## Adding a species

A new registered species starts with its first embodiment, normally `anatomical`. The
[embodiment guide](#adding-an-embodiment-a-robot) covers a robot of an existing species.
Use the binomial in snake_case for `<species>` and its PascalCase form for `<Species>`.
[Naming conventions](docs/SPECIES_NAMING.md)

> **Note:** The training and test scripts use shared base modules in
> `environments/shared/`; every model trains through the shared CLI,
> `python -m environments.shared.train --species <species> --embodiment <embodiment> ...`.
> See `docs/CODE_CONSOLIDATION.md` for the consolidation plan and architecture
> details.

1. **Create the directory structure:**
   ```
   environments/<species>/
   ├── __init__.py
   ├── README.md                 # with a Models table, one column per embodiment
   ├── base_env.py               # <Species>Env, the species base class
   ├── anatomical/
   │   ├── __init__.py
   │   ├── env.py                # <Species>AnatomicalEnv(<Species>Env)
   │   └── assets/<species>_anatomical.xml   # MuJoCo MJCF model
   ├── scripts/
   │   ├── __init__.py
   │   ├── view_model.py         # Model viewer (required --embodiment)
   │   └── test_env.py           # Quick env validation (wraps shared base)
   └── tests/
       ├── __init__.py
       └── test_anatomical_env.py  # Pytest suite
   ```
   Every Python directory gets an `__init__.py` (coverage skips a package
   without one); data directories get none.

2. **Create the MJCF model** (`anatomical/assets/<species>_anatomical.xml`, with
   `<mujoco model="<species>_anatomical">`):
   - Define the body hierarchy, joints, actuators, and sensors
   - Add no target, prey or marker body: no scene carries a mocap body (the
     plant contract refuses one), and the episode's forward reference is the
     spawn heading, which `BaseDinoEnv.reset` records as
     `_reference_heading_2d`
   - Add touch sensors on feet and relevant contact geoms

3. **Implement the environment:**
   - In `base_env.py`, subclass `BaseDinoEnv` from `environments.shared.base_env`
     as `<Species>Env` and implement the five abstract methods: `_cache_ids`,
     `_get_obs`, `_get_reward_info`, `_is_terminated`, `_reset_episode_state`.
     `BaseDinoEnv.reset` sets the drift anchor `_initial_pos_2d` and the
     reference heading `_reference_heading_2d` itself, just before it calls
     `_reset_episode_state`; the hook clears the species' per-episode state
     (action history, gait state), may read both anchors, and must neither
     set them nor draw from `np_random` (the one exception is the T. rex,
     which redraws a start whose feet touch). Put every method the plant
     contract hashes here, on the species base, so a later robot of the
     species does not move the anatomical model's policy-interface digest
   - Give the species base the class attributes the species registry reads:
     `HEIGHT_LABEL` and `SUCCESS_KEYS` (the info keys of the model's success
     event; `()` when it has none, and its evaluations then record no success
     rate)
   - In `anatomical/env.py`, subclass it as `<Species>AnatomicalEnv` with the
     embodiment's body data: `embodiment = "anatomical"`, `MODEL_PATH` built
     with `ModelId("<species>", "anatomical").asset_path(...)`, `FOOT_SUPPORT`
     (each foot's support geoms, sole and foot site, which the floor-truth gait
     measurement reads, and optionally its `ankle`, `heel_line` and
     `toe_line`, all three or none: the ankle, a hinge of the sole's own body
     about its lateral axis, and the support span the whole-foot centre of
     pressure is measured on) and `REWARD_PROBE` (the digest harness's
     reward-roll amplitude and, only when the species declares
     `SUCCESS_KEYS`, its success probe's effector: `("root_displacement",
     "<attribute>")` moves the root along the reference heading by that env
     attribute's metres, as the Allosaurus's `COURSE_LENGTH_M`)
   - Do not call `gym.register`: `environments/__init__.py` registers every
     model of the species manifest as `MesozoicLabs/<Species>-Anatomical-v0`,
     and the species registry imports the manifest's `env_entrypoint`

4. **Declare the species SB3-only** (`base_env.py`):
   - Set the class attribute `supported_training_backends = ("stable-baselines3",)`,
     as every species base does. Stable-Baselines3 is the only training backend
     (decision D-D17); the plant contract refuses any other value, `jax-mjx`
     included: the JAX/MJX backend and its frozen interface core were removed
     (`docs/PLANT_CONTRACT.md`, "Training backend and runtime binding")
   - Every model's observation is heading-free: a biped declares
     `bipedal-heading-free/v1` (root body `pelvis`) and a quadruped
     `quadrupedal-heading-free/v1` (root body `torso`) in
     `configs/plant_versions.toml`; the plant contract refuses any other
     schema. Build the root block with
     `environments/shared/heading_observation.heading_free_root_segments`
     in the contract's segment order (joint positions, joint velocities,
     projected gravity, gyro, heading-frame velocity, accelerometer, foot
     channels, then the 3-wide command last)
     (`docs/PLANT_CONTRACT.md`, "The heading-free observation schema")

5. **Add curriculum configs** (`configs/<species>/anatomical/`):
   - Create `hold.toml` and `locomote.toml`, each named by its stage
     with no number (the hunt stage that once followed the locomote stage was
     removed by decision D-D59), plus `stages.toml` and the eleven
     behavior recipes under `behaviors/`, each with
     `[behavior] species = "<species>"` and `embodiment = "anatomical"`
   - Follow the TOML structure from an existing species
   - Calibrate `reset_noise_scale` for stage 1 against
     `python -m environments.shared.scripts.zero_action_baseline --model-id <species> anatomical --sweep-noise`:
     a level at which a do-nothing policy reaches the full horizon in nearly
     every episode makes the stage reward a statue

6. **Write tests** (`environments/<species>/tests/test_anatomical_env.py`):
   - Use the shared test utilities in `environments/shared/`
   - Verify observation/action space shapes, reward components, determinism
   - Add the new model to the per-model tables of the shared tests
     (`test_species_integration.py`, `test_mjcf_assets.py`,
     `test_plant_contract_digest_snapshot.py`'s `_SUCCESS` and
     `_POSE_REASONS`, and the others): each table asserts that it covers
     every model of the manifest, or exempts it explicitly, so a missing
     entry fails by name

7. **Declare the plant revisions** (`configs/plant_versions.toml`):
   - Add a `[plants.<species>.anatomical]` table starting every revision at 1,
     with the model's `observation_schema`, and a numbered note
   - Run `python -m environments.shared.plant_contract --write` to regenerate
     `configs/plant_manifest.generated.json`. If a shared interface function
     changed, the generator will refuse until the affected models' revisions
     are bumped

8. **Add the manifest entry** (`configs/species_manifest.toml`):
   - Add `[species.<species>]` with its `display_order` and `display_name`, and
     `[species.<species>.embodiments.anatomical]` with the presentation
     metadata, the environment entry point
     (`environments.<species>.anatomical.env:<Species>AnatomicalEnv`) and the
     MJCF path
   - Set `training_backends = ["stable-baselines3"]` and
     `training_notebooks = ["sb3_training"]`; `plant_contract/manifest.py`
     raises when `training_backends` differs from the environment's
     `supported_training_backends` (step 4)
   - Declare success semantics for `stable-baselines3`
   - Declare only existing, provenance-labelled result summaries or stage videos.
     A video goes into `media/videos/` and a still from it, with the same name,
     into `media/posters/`
   - Run `python -m environments.shared.species_catalog` to regenerate the
     README blocks, `docs/SPECIES_CATALOG.md` and
     `media/species.generated.json`
   - Run `python -m environments.shared.species_catalog --check` to verify that
     generated data and declared artifacts are current
   - Once its stages and behavior recipes are in place, run
     `python -m environments.shared.harnesses.digest_snapshot --block-optional-backends --write`
     to add the model's lines to `configs/digest_snapshot.generated.txt`; the
     reward section reads the class's `REWARD_PROBE` (step 3)

9. **Update CI** (`.github/workflows/python-ci.yml`):
   - Add `environments/<species>/tests/` to the `species` suite's `tests` in
     the `test` job's matrix (`include`); the species directories run in one
     pytest run per Python version

10. **Update pyproject.toml**:
    - Add the test path to `testpaths` in `[tool.pytest.ini_options]`
      (`environments/shared/tests/test_ci_tool_pins.py` checks that the CI
      matrix runs every `testpaths` directory exactly once)

11. **Add the documentation** (`environments/<species>/README.md`,
    `website/docs/models/<species>/`):
    - A `_category_.json` holding `{"label": "<display name>", "position": <display_order>}`
      and the model page `anatomical.mdx`, which renders
      `requireModel('<species>', 'anatomical')` from `website/src/data/species.ts`
      and sets `sidebar_label: Anatomical`; the Models sidebar is
      autogenerated, so `website/sidebars.ts` needs no edit
    - Add the model to the model list in `website/docs/intro.md`, its row to
      the model table in `docs/SPECIES_NAMING.md` and its Gymnasium ID to the
      list in `website/docs/api/overview.md` (tests compare the three lists and
      the `_category_.json` with the manifest or the catalog), and update the
      counts those pages state, as step 6 of the next section lists them
    - Add the animal page's still image
      `website/static/img/animals/<species>-anatomical.webp` and its rotating
      view (`python -m tools.render_turntables <species>-anatomical`).
      Run `python -m tools.export_specimens <species>-anatomical` to
      export the 3D explorer's GLB and update its reference-pose dimensions.
    - Write `website/docs/fossil-record/<species>.md` for the species profile.
      Identify the fossil material, cite the published descriptions or studies,
      and explain the assumptions used to reconstruct the model. Robot and
      anatomical versions of the same species share this page.

## Adding an embodiment (a robot)

A robot of an existing species is a new embodiment of that species, not a new
species: it shares the species' base class, task, rewards, stage graph and
docs, and adds its own body. It takes exactly these, and nothing in
`environments/shared/` beyond its per-model test tables (step 7), CI,
`pyproject.toml`, pre-commit, the website sidebar or the notebooks (the
notebook's `EMBODIMENT` dropdown already offers `robot`). Only the adopted
design takes these steps: a species has one robot model, and alternative
designs studied in parallel (the [hardware notes](docs/hardware/README.md)
compare 75 cm and 60 cm bodies) stay in `examples/` or on hardware branches
until one is adopted (the maintainer's decision of 2026-11-26):

1. **The package** `environments/<species>/robot/`:
   - `__init__.py`
   - `env.py` with `<Species>RobotEnv(<Species>Env)`: `embodiment = "robot"`,
     `MODEL_PATH`, `FOOT_SUPPORT` and `REWARD_PROBE`, as in step 3 above
   - `assets/<species>_robot.xml` (with `assets/meshes/` if it uses meshes),
     and `references/` for third-party sources, with their licence notice
     beside the files it covers
2. **The configs** `configs/<species>/robot/`: the stage files and
   `stages.toml`, and every behavior recipe of the species with
   `embodiment = "robot"`. Write each file whole: never `extends` another
   embodiment's TOML (`extends` resolves only inside its own directory).
   Once steps 3 and 4 are in place (both tools accept only a model of the
   manifest), re-measure on the robot every number the stage files set from
   a zero-action statue, such as a hold reward rail (`min_avg_reward`), a
   locomote stage's collapse floor reference (`collapse_peak_floor_reference`,
   beside the `statue_constants_physics_revision` it was measured on, which
   `test_statue_constant_freshness.py` checks) and each bar their comments
   say was measured on the statue, on the 40-seed panel the stage files cite:
   `python -m environments.shared.scripts.zero_action_baseline --model-id <species> robot --episodes 40`
   measures standing reward, survival and touch contact using the robot's
   configured reset noise. Add `--noise <scale>` to test a different level
   or `--stage 2` to score locomotion under its live command.
   Never copy the anatomical model's numbers (the Compsognathus
   robot's `hold.toml` still holds the anatomical reward target, as its
   comment says).
3. **The manifest table** `[species.<species>.embodiments.robot]`, with its own
   `training_backends = ["stable-baselines3"]`.
4. **The plant table** `[plants.<species>.robot]` in
   `configs/plant_versions.toml`, at revisions 1 / 1 / 1, with a numbered
   note that records which hardware revision `physics_revision` 1 is. A later
   hardware revision is a physics revision of this embodiment, not a new one.
5. **A recovery calibration** `configs/<species>/robot/recovery_calibration.json`,
   when the stage graph has a recover stage, measured with
   `python -m environments.shared.scripts.calibrate_recovery --species <species> --embodiment robot --output <file>`
   and assembled into the profile with
   `python -m environments.shared.scripts.assemble_recovery_profile`
   ([the Compsognathus calibration guide](environments/compsognathus_longipes/RECOVERY_CALIBRATION.md)).
6. **The documentation** (tests compare the three model lists with the
   manifest or the catalog):
   - `website/docs/models/<species>/robot.mdx` and a robot column in the
     species README's Models table
   - a link to the model page in the model list of `website/docs/intro.md`
   - the model's row in the model table of `docs/SPECIES_NAMING.md`, and its
     Gymnasium ID in the list in `website/docs/api/overview.md`
   - the Key Features line of `intro.md` that counts the training models and
     species and names them, and the sentence of `api/overview.md` that says
     how many models `import environments` registers
   - the still image `website/static/img/animals/<species>-robot.webp` that
     `animalModelImage` (`website/src/data/animals.ts`) names for the model's
     animal page, with its source in `website/static/img/animals/SOURCES.md`,
     and the rotating view: `python -m tools.render_turntables <species>-robot`
     renders it from the robot's MJCF into `website/static/videos/turntables/`
     (`website/tests/animal_images.test.mjs` fails for a catalog model
     without both)
   - the 3D model and dimensions for comparison with a person or a metre cube.
     Run `python -m tools.export_specimens <species>-robot` and commit
     the GLB in `website/static/models/` and the updated
     `website/src/data/modelDimensions.generated.json`.
   - the robot page's text in
     `website/src/components/AnimalPage/interpretation.ts`: a `robot` entry
     under the species (the page header) and, in its `studies`, a label for
     every stage whose species label does not fit the robot (the page shows
     the species label otherwise; `website/tests/animal_interpretation.test.mjs`
     checks that every robot model has the entry)
7. **The tests:** the entries the per-model test tables ask for when their
   coverage assertions name the new model, and robot-specific tests in
   `environments/<species>/tests/` (already in CI and `testpaths`).
8. **Regenerate:** `python -m environments.shared.plant_contract --write`,
   `python -m environments.shared.harnesses.digest_snapshot --block-optional-backends --write`
   and `python -m environments.shared.species_catalog`.

Code that robots share (servo and IMU models, system identification, and the
ROS 2 bridge behind an optional extra) belongs in one shared package, never
per species (decision D-D33). Its first members are three opt-in per-episode
features in `environments/shared/`: `actuation_delay.py`, `episode_physics.py`
and `observation_noise.py`, each off for every model. The first is the
actuation delay, `environments/shared/actuation_delay.py`, with the
episode-start hook, the per-feature streams and the trainer's role flag all
three use
(`environments/shared/episode_start.py`; design record
`docs/TRICERATOPS_ROBOT_PORT_2026_11.md` §4-§5). A model opts in by listing
`actuation_delay_range_s` and `actuation_delay_eval_s` in its constructor,
forwarding them to `BaseDinoEnv`, and declaring the carve-out
`("actuation_delay_range_s", None, ACTUATION_DELAY_ENV_KEYS)` in its
`OPT_IN_TASK_KWARGS`, so a stage that leaves the delay off keeps its task
hash. The second is the opt-in per-episode physics randomisation,
`environments/shared/episode_physics.py` (design record §6): a model opts in
by listing the six `randomize_*` keys, forwarding them to `BaseDinoEnv`, and
declaring one carve-out per key, `(name, None, (name,))`. It may narrow the
geoms whose friction is randomised by overriding
`BaseDinoEnv._randomized_friction_geoms()` (integer ids of colliding animal
geoms, such as its soles), and must write no randomised model field after
construction (`docs/PLANT_CONTRACT.md`). The third is the opt-in
observation noise, `environments/shared/observation_noise.py` (design record
§7): a model opts in by listing `observation_noise_std` (default `None`) and
`observation_noise_eval` (default `False`), forwarding them to `BaseDinoEnv`,
and declaring the carve-out
`("observation_noise_std", None, OBSERVATION_NOISE_ENV_KEYS)`; its table names
the plant contract's observation segments of the model's observation schema
(`plant_contract.policy_layer.observation_segments`). Every other model is
unchanged.

## Pull Request Process

1. Create a feature branch from `main`
2. Make your changes with clear, focused commits
3. Ensure all tests pass and pre-commit hooks are clean
4. If the change moves a digest on purpose (a plant, the policy interface, a stage
   config, a recovery calibration, a behavior recipe, the environment code it
   hashes, or reward, info or termination code), regenerate the digest snapshot from the repository root with the
   canonical MuJoCo (`configs/plant_versions.toml`) and commit
   `configs/digest_snapshot.generated.txt` in the same PR:
   `python -m environments.shared.harnesses.digest_snapshot --block-optional-backends --write`.
   CI's plant-contract job fails on any digest line that moved without it; a
   change that claims to move no digest leaves the file unchanged. A refactor
   that claims to move no number also runs the harness's `--exact` on the base
   and the head, on one machine, and shows an empty `diff` (see its `--help`).
   A change to a plant or its policy interface also regenerates that model's
   committed mirror map, and a T. rex change that moves the statue's legs
   re-measures `_LEG_SETTLED_QPOS` (`docs/PLANT_CONTRACT.md`, "Regeneration",
   step 5). A physics revision re-measures the statue-derived constants of
   every stage that pins `statue_constants_physics_revision`
   (`environments/shared/scripts/zero_action_baseline.py`;
   `test_statue_constant_freshness.py` names each stale pin). A change to
   what `BaseDinoEnv.reset` draws (a draw added, removed or reordered)
   re-captures the reset golden with `environments/shared/tests/reset_golden.py
   --recapture ... --reason ...` after showing that only the fields such a
   change must move have moved (its module docstring), and re-measures, with
   `python -m environments.shared.scripts.calibrate_recovery`, every committed
   recovery calibration whose push schedule it moves, then rebuilds each
   profile from its new measurement with
   `python -m environments.shared.scripts.assemble_recovery_profile` (its
   `--check` re-assembles every committed profile byte for byte): a restamp
   (`environments/shared/scripts/restamp_recovery_calibration.py`) covers
   only an interface-only revision that leaves the task, the physics and the
   draw stream as they were. `configs/plant_versions.toml` note 24 did all
   three
5. Open a PR with a description of what changed and why
6. Link any related issues

## Reporting Issues

Use the GitHub issue templates:
- **Bug Report**: For environment crashes, training failures, or incorrect behavior
- **Feature Request**: For new capabilities or improvements
- **New Species** for proposing a Mesozoic animal, including a marine species
