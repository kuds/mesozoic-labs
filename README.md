# Mesozoic Labs

[![Python CI](https://github.com/mesozoic-labs/mesozoic-labs/actions/workflows/python-ci.yml/badge.svg)](https://github.com/mesozoic-labs/mesozoic-labs/actions/workflows/python-ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![Docs](https://img.shields.io/badge/docs-mesozoiclabs.com-blue.svg)](https://mesozoiclabs.com)

Study how Mesozoic animals might balance, walk and swim in [MuJoCo](https://mujoco.org).
Run a [Gymnasium](https://gymnasium.farama.org) environment, train a policy with
[Stable-Baselines3](https://stable-baselines3.readthedocs.io), or replay a scripted experiment.

<p align="center">
  <a href="https://mesozoiclabs.com/animals/velociraptor_mongoliensis"><img width="32%" src="https://mesozoiclabs.com/img/animals/velociraptor_mongoliensis-anatomical.webp" alt="Explore the feathered Velociraptor model"></a>
  <a href="https://mesozoiclabs.com/animals/triceratops_horridus"><img width="34%" src="https://mesozoiclabs.com/img/animals/triceratops_horridus-robot.webp" alt="Compare the Triceratops robot with the adult model"></a>
  <a href="https://mesozoiclabs.com/animals/nanaimoteuthis_haggarti"><img width="29%" src="https://mesozoiclabs.com/img/animals/nanaimoteuthis_haggarti-anatomical.webp" alt="Explore the fin swimmer Nanaimoteuthis"></a>
</p>

[Quick start](#getting-started) · [Train a policy](#train-a-policy) · [Land models](#species) ·
[Marine experiments](#marine-animal-examples) · [Documentation](#documentation)

## Getting started

Use **Python 3.11 or newer**. The base install includes MuJoCo, Gymnasium and NumPy.
In Windows PowerShell, replace the `source` line with `.\.venv\Scripts\Activate.ps1`.

```bash
git clone https://github.com/mesozoic-labs/mesozoic-labs.git
cd mesozoic-labs
python -m venv .venv
source .venv/bin/activate
python -m pip install -c constraints.txt -e .
```

Try one step with random controls. This works without a display or GPU.

```python
import gymnasium as gym
import environments  # Registers the MesozoicLabs environments

with gym.make("MesozoicLabs/VelociraptorMongoliensis-Anatomical-v0") as env:
    observation, info = env.reset(seed=0)
    action = env.action_space.sample()
    observation, reward, terminated, truncated, info = env.step(action)
    print(observation.shape, action.shape)
```

Expect `(67,) (17,)` for this model. Find other [Gymnasium IDs](docs/SPECIES_NAMING.md)
or open the interactive viewer on a computer with a display. On macOS, use `mjpython` in place of `python`.

```bash
python -m environments.velociraptor_mongoliensis.scripts.view_model --embodiment anatomical
```

## Train a policy

[Open the SB3 training notebook in Colab](https://colab.research.google.com/github/mesozoic-labs/mesozoic-labs/blob/main/notebooks/sb3_training.ipynb).
Choose `SPECIES`, `EMBODIMENT` and `BEHAVIOR` in section 2. With `TOTAL_TIMESTEPS`
blank, a full Hold run requests **11,000,000 steps** for every species and
embodiment. This can take hours. For a short first run, use one of these settings.

- To try standing balance, choose `velociraptor_mongoliensis`, `anatomical` and `hold`.
  For a short check in a separate run directory, leave `TOTAL_TIMESTEPS` blank
  and choose `RUN_KIND = "quick_test"`.
- For a [swimmer](#marine-animal-examples), choose `anatomical` and set
  `TOTAL_TIMESTEPS = 5120` for one PPO update.

Select **Runtime → Run all**. The notebook installs dependencies, trains the model,
displays the report and disconnects when results are safe on Drive.

Colab saves to [Google Drive](docs/DRIVE_LAYOUT.md) under `MyDrive/mesozoic-labs/logs/` by default.
Open `reports/summary.md` inside a new run for results, figures and replays.
For registered models, new runs keep checkpoints under
`stages/<stage>/checkpoints/` and the [result bundle](docs/RESULT_BUNDLES.md)
summary, CSV and manifest in `publication/`.
To reopen a saved run in the notebook, select `MODE = "view"` and set
`REPORT_DIR` to the absolute path of the run directory above `reports/`.
For interactive work, turn off `AUTO_DISCONNECT` and follow the [section-by-section guide](docs/SB3_TRAINING.md#run-all-or-work-section-by-section).

<!-- BEGIN GENERATED: NOTEBOOKS -->
| Notebook | Description |
|---|---|
| [`notebooks/sb3_training.ipynb`](notebooks/sb3_training.ipynb) | Train and evaluate species with Stable-Baselines3. |
| [`notebooks/google_drive_summary.ipynb`](notebooks/google_drive_summary.ipynb) | Collect and summarize training artifacts from Google Drive. |
<!-- END GENERATED: NOTEBOOKS -->

### Train locally

From the repository root, install the training dependencies and train a Velociraptor to hold its stance.
A full training run can take hours.

```bash
python -m pip install -c constraints.txt -e ".[train,viz]"
python -m environments.shared.train --species velociraptor_mongoliensis --embodiment anatomical \
    run --behavior hold
```

To change models, replace both IDs using the [model list](docs/SPECIES_NAMING.md).
The [managed CLI](docs/SB3_TRAINING.md#run-the-same-session-from-a-terminal)
and the notebook share training settings, checkpoints, evaluation and reports.
Use `run --mode preflight` to check the setup before training. Select
`--behavior locomote` after a successful hold, or `--behavior recover` for push
recovery on any land model. The standalone `curriculum` command trains
**Hold → Locomote** by default.

Training stops if a required stage fails its evaluation. The tracking
thresholds for locomotion and direction following are **provisional**. See
[behavior recipes](https://mesozoiclabs.com/docs/training/recipes) for PPO and SAC,
checkpoint reuse and training a single stage. The [direction guide](docs/TRAIN_DIRECTION_AND_TERRAIN.md)
describes the commands and how to read the results.

## Species

A registered land model pairs a species with an embodiment. The `anatomical` models use
estimated animal proportions. The `robot` models simulate twelve-servo designs for
*Compsognathus* and *Triceratops*. These are simplified research models. All results
come from simulation, and transfer to physical robots remains future work.

<!-- BEGIN GENERATED: SPECIES -->
<!-- Generated by `python -m environments.shared.species_catalog` from `configs/species_manifest.toml`
and the executable environments. Regenerate this block after changing a model. -->

| Model | Gait | Observations | Actions | Details |
|---|---|---:|---:|---|
| <a id="velociraptor_mongoliensis-anatomical"></a>[Velociraptor mongoliensis (Anatomical)](https://mesozoiclabs.com/docs/models/velociraptor_mongoliensis/anatomical) | Bipedal | 67 | 17 | [README](environments/velociraptor_mongoliensis/README.md) · [Stages](docs/SPECIES_CATALOG.md#velociraptor_mongoliensis-anatomical) |
| <a id="tyrannosaurus_rex-anatomical"></a>[Tyrannosaurus rex (Anatomical)](https://mesozoiclabs.com/docs/models/tyrannosaurus_rex/anatomical) | Bipedal | 59 | 15 | [README](environments/tyrannosaurus_rex/README.md) · [Stages](docs/SPECIES_CATALOG.md#tyrannosaurus_rex-anatomical) |
| <a id="brachiosaurus_altithorax-anatomical"></a>[Brachiosaurus altithorax (Anatomical)](https://mesozoiclabs.com/docs/models/brachiosaurus_altithorax/anatomical) | Quadrupedal | 81 | 30 | [README](environments/brachiosaurus_altithorax/README.md) · [Stages](docs/SPECIES_CATALOG.md#brachiosaurus_altithorax-anatomical) |
| <a id="dibothrosuchus_elaphros-anatomical"></a>[Dibothrosuchus elaphros (Anatomical)](https://mesozoiclabs.com/docs/models/dibothrosuchus_elaphros/anatomical) | Quadrupedal | 75 | 27 | [README](environments/dibothrosuchus_elaphros/README.md) · [Stages](docs/SPECIES_CATALOG.md#dibothrosuchus_elaphros-anatomical) |
| <a id="compsognathus_longipes-anatomical"></a>[Compsognathus longipes (Anatomical)](https://mesozoiclabs.com/docs/models/compsognathus_longipes/anatomical) | Bipedal | 51 | 14 | [README](environments/compsognathus_longipes/README.md) · [Stages](docs/SPECIES_CATALOG.md#compsognathus_longipes-anatomical) |
| <a id="compsognathus_longipes-robot"></a>[Compsognathus longipes (Robot)](https://mesozoiclabs.com/docs/models/compsognathus_longipes/robot) | Bipedal | 41 | 12 | [README](environments/compsognathus_longipes/README.md) · [Stages](docs/SPECIES_CATALOG.md#compsognathus_longipes-robot) |
| <a id="allosaurus_fragilis-anatomical"></a>[Allosaurus fragilis (Anatomical)](https://mesozoiclabs.com/docs/models/allosaurus_fragilis/anatomical) | Bipedal | 41 | 10 | [README](environments/allosaurus_fragilis/README.md) · [Stages](docs/SPECIES_CATALOG.md#allosaurus_fragilis-anatomical) |
| <a id="triceratops_horridus-anatomical"></a>[Triceratops horridus (Anatomical)](https://mesozoiclabs.com/docs/models/triceratops_horridus/anatomical) | Quadrupedal | 71 | 26 | [README](environments/triceratops_horridus/README.md) · [Stages](docs/SPECIES_CATALOG.md#triceratops_horridus-anatomical) |
| <a id="triceratops_horridus-robot"></a>[Triceratops horridus (Robot)](https://mesozoiclabs.com/docs/models/triceratops_horridus/robot) | Quadrupedal | 59 | 12 | [README](environments/triceratops_horridus/README.md) · [Stages](docs/SPECIES_CATALOG.md#triceratops_horridus-robot) |

The [species catalog](docs/SPECIES_CATALOG.md) lists each model's training budgets, pass criteria and run summaries.
<!-- END GENERATED: SPECIES -->

### Marine animal examples

These open-water PPO experiments use the same notebook selector as land training.
Both swimmers support `hold`, `locomote`, `follow_direction` and `recover`. In water,
`follow_direction` sets a 3D velocity for each episode, including climbs and dives.
Marine runs produce experimental checkpoints and reports outside the land certification process.

| Notebook species | Propulsion | Explore |
|---|---|---|
| [`nanaimoteuthis_haggarti`](https://mesozoiclabs.com/animals/nanaimoteuthis_haggarti) | Two fins with independent flap and pitch controls | [Replay and measurements](examples/nanaimoteuthis_haggarti/README.md) |
| [`keuppia_levante`](https://mesozoiclabs.com/animals/keuppia_levante) | Mantle jet and tendon-driven arm | [Open water](examples/keuppia_levante/OPEN_WATER.md) · [Dry arm trial](examples/keuppia_levante/README.md) |

The [swimming guide](examples/shared/SWIMMING.md) covers local runs, evaluation and reopening a saved report.
See [aquatic modeling](https://mesozoiclabs.com/docs/aquatic-models) to add a swimmer.

### Scripted walks and historical results

- [Stegosaurus](examples/stegosaurus_stenops/README.md) stands and walks under scripted control.
  Run `python -m examples.stegosaurus_stenops` with a display.
- Watch the [adult Triceratops walk](examples/triceratops_horridus/README.md) under scripted control.
  Its [anatomical review](docs/reviews/TRICERATOPS_HORRIDUS_ANATOMICAL_REFERENCE.md) compares the
  model with fossil specimens and shows measured foot loads.
- The [Velociraptor balance animation](results/velociraptor_mongoliensis/anatomical/ppo/hold.gif)
  comes from an unverified historical PPO run. See the [results guide](results/README.md)
  for how to check whether a run applies to a current model.

## Repository layout

| Directory | What to look for |
|---|---|
| [`environments/`](environments) | Gymnasium models by species and [shared training and evaluation code](environments/shared) |
| [`configs/`](configs) | [Species manifest](configs/species_manifest.toml), model versions and stage settings |
| [`examples/`](examples) | Swimmer training and scripted experiments |
| [`media/`](media) | Species catalog and training videos for the website |
| [`tools/`](tools) | Scripts that draw the models for the website |
| [`notebooks/`](notebooks) | Colab notebooks and setup helpers |
| [`results/`](results) | Curated run artifacts and offline judgments |
| [`docs/`](docs/README.md) | Model catalog, design decisions, investigations and reviews |
| [mesozoic-skins](https://github.com/mesozoic-labs/mesozoic-skins) | A repository of its own: Blender sources of the adult T. rex, its full-size skin and the tools that export skins |
| [triceratops-robot](https://github.com/mesozoic-labs/triceratops-robot) | A repository of its own: the physical build of the 60 cm Triceratops |

The source of [mesozoiclabs.com](https://mesozoiclabs.com) is in
[mesozoic-labs/website](https://github.com/mesozoic-labs/website).

## Documentation

- [Installation](https://mesozoiclabs.com/docs/getting-started/installation) · [Quick start](https://mesozoiclabs.com/docs/getting-started/quick-start) · [PPO](https://mesozoiclabs.com/docs/training/ppo) · [SAC](https://mesozoiclabs.com/docs/training/sac)
- [Reading training reports](docs/TRAINING_ARTIFACT_PRESENTATION.md) · [Hardware notes](docs/hardware/README.md) · [Documentation map](docs/README.md)
- [Contributing](CONTRIBUTING.md) · [Known issues](docs/KNOWN_ISSUES.md) · [Changelog](CHANGELOG.md) · [Project origins](https://www.findingtheta.com/blog/from-zero-to-dino-roar-teaching-a-t-rex-to-walk-with-mujoco-and-reinforcement-learning)

## Citation

If you use Mesozoic Labs in your research, please cite this software.

```bibtex
@software{mesozoic_labs,
  title     = {Mesozoic Labs: Dinosaur Locomotion via Reinforcement Learning},
  author    = {Michael Kudlaty},
  year      = {2025},
  url       = {https://github.com/mesozoic-labs/mesozoic-labs},
  license   = {MIT}
}
```

## License

Mesozoic Labs uses the [MIT License](LICENSE). The Compsognathus robot meshes and inherited
leg data come from Open Duck Mini v2 under Apache-2.0. See the
[third-party notice](environments/compsognathus_longipes/robot/references/NOTICE.md) and the adjacent license.
