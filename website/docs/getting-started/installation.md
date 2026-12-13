---
sidebar_position: 1
---

# Installation

Get started with Mesozoic Labs by setting up your development environment.

## Prerequisites

- Python 3.11+ (tested on 3.11–3.13)
- CUDA-compatible GPU (recommended for training, not required)

## Local Install

```bash
# Clone the repository
git clone https://github.com/kuds/mesozoic-labs.git
cd mesozoic-labs

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install the package with SB3 training dependencies
pip install -e ".[train]"

# Or install all optional dependencies (training, visualization, dev tools)
pip install -e ".[all]"
```

To run the cephalopod validators, the core package is sufficient (`pip install -c constraints.txt -e .` from the repository root). The `viz` extra adds replay rendering. [Run a swim or tendon trial](/docs/aquatic-models#reproduce-the-trials).

For a reproducible install, add `-c constraints.txt`: it pins MuJoCo, Stable-Baselines3 and Gymnasium to the versions CI tests and Colab trains with (`pip install -e ".[train]" -c constraints.txt`). It leaves torch and numpy unpinned, so a CUDA torch you already have is kept.

On Windows, the repository forces LF line endings on checkout (`.gitattributes`), because the plant contract hashes the checked-out MJCF and TOML bytes. A clone made before LF was forced (November 2026) must be re-cloned or re-checked out, or training and evaluation refuse with "generated plant manifest is stale". To re-check out, commit or stash your local edits first, since `git reset --hard` discards them, then run `git rm --cached -r . && git reset --hard`.

## Verify Installation

Run these from the repository root. Scripts run as modules, so they need no package install; the tests need the
`test` extra:

```bash
# View a model (requires a display; on macOS, use mjpython instead of python)
python -m environments.velociraptor_mongoliensis.scripts.view_model --embodiment anatomical

# Run the species' tests; pytest comes with the test extra
pip install -e ".[test]"
pytest environments/velociraptor_mongoliensis/tests
```

## Google Colab

The [SB3 training notebook](https://colab.research.google.com/github/kuds/mesozoic-labs/blob/main/notebooks/sb3_training.ipynb) installs dependencies in section 1. In section 2, choose `SPECIES`, `EMBODIMENT` and `BEHAVIOR` for either a land model or a [free swimmer](/docs/aquatic-models#train-the-preliminary-control-tasks). Launching a marine run downloads the swimming models and code it needs from the same checkout.

The setup cell checks out `REPO_REF` (a branch, a tag or a full commit) into `/content/mesozoic-labs` as a sparse checkout: only `environments`, `configs`, `notebooks` and `results`, plus the files at the repository root, which keeps a fresh runtime's download to about 14 MB. It then runs that checkout's `notebooks/colab_install.py`, which installs the project with its `train` and `viz` extras under `constraints.txt`, keeps Colab's own torch, and stops with a list of any version that does not match.

The training notebook's setup also chooses MuJoCo's headless renderer: EGL on a GPU runtime, otherwise OSMesa, which renders on the CPU, with a warning that the runtime has no GPU. It then renders one frame in a separate process and prints whether that worked; when EGL does not render, it switches to OSMesa and checks again, and when MuJoCo does not even import, it stops. Training, the gates, the figures and the replays all work without a GPU; the replays are slower on the CPU (minutes per node for a light model, hours for a heavy one). The replays render in a separate process, which is stopped only when it renders nothing for 10 minutes, so a renderer that fails costs a node's replays, never its training, verdict or figures. The opt-in `REPAIR_MEDIA` cell records them again only while the run's result bundle is not complete, and a run whose target passes is sealed complete, so when the render check warns, fix the runtime before training.

Both notebooks open in Google Colab.

- [`notebooks/sb3_training.ipynb`](https://colab.research.google.com/github/kuds/mesozoic-labs/blob/main/notebooks/sb3_training.ipynb) - Trains one behavior a session (`BEHAVIOR = "hold"` by default; `"recover"`, `"locomote"` or a deliverable's stage id) with SB3. The locomote stage trains in a later session on a certified hold: set `TRUNK_FROM` as described in [Behavior Recipes](/docs/training/recipes)
- [`notebooks/google_drive_summary.ipynb`](https://colab.research.google.com/github/kuds/mesozoic-labs/blob/main/notebooks/google_drive_summary.ipynb) - Training-run summaries and comparisons

## Dependencies

Core requirements (from `pyproject.toml`):

| Package | Version | Purpose |
|---------|---------|---------|
| mujoco | == 3.10.0 | Physics simulation (pinned; the plant contract requires this exact version) |
| gymnasium | >= 0.29.0 | RL environment API |
| numpy | >= 1.24.0 | Numerical computing |

Optional training dependencies (`pip install -e ".[train]"`):

| Package | Version | Purpose |
|---------|---------|---------|
| torch | >= 2.6 | Neural networks (2.6 fixes a `torch.load` safety bypass) |
| stable-baselines3 | >= 2.9.0 | RL algorithms (PPO, SAC) |
| tensorboard | >= 2.9.1 | Training logs |
| tqdm, rich | any | SB3's progress bar |
