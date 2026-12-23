---
sidebar_position: 1
---

# Installation

Use **Python 3.11 or newer**. The examples, training and evaluation can run on a CPU.
A CUDA GPU can speed up training and rendering.

## Local Install

```bash
git clone https://github.com/mesozoic-labs/mesozoic-labs.git
cd mesozoic-labs
python -m venv .venv
source .venv/bin/activate
python -m pip install -c constraints.txt -e .
```

In Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`.
The repository uses LF line endings because model checksums depend on the exact
file contents. If an older Windows checkout reports a stale plant manifest,
try a fresh clone in a separate folder so your local changes stay intact.

The base install runs the Gymnasium environments and the [cephalopod trials](/docs/aquatic-models#reproduce-the-trials).
Choose an optional install for the work you plan to do.

```bash
# Train policies with Stable-Baselines3
python -m pip install -c constraints.txt -e ".[train]"

# Render replays
python -m pip install -c constraints.txt -e ".[viz]"

# Install all extras, including test and development tools
python -m pip install -c constraints.txt -e ".[all]"
```

## Verify Installation

From the repository root, [try a simulation](/docs/getting-started/quick-start)
or open the model viewer on a computer with a display. On macOS, use
`mjpython` in place of `python` for the viewer.

```bash
python -m environments.velociraptor_mongoliensis.scripts.view_model --embodiment anatomical
```

## Google Colab

The [SB3 training notebook](https://colab.research.google.com/github/mesozoic-labs/mesozoic-labs/blob/main/notebooks/sb3_training.ipynb) installs its own dependencies. Choose `SPECIES`, `EMBODIMENT` and `BEHAVIOR` in section 2, then select **Runtime → Run all**. The same steps apply to registered models and [free swimmers](/docs/aquatic-models#train-the-preliminary-control-tasks).

The setup cell checks out `REPO_REF` (a branch, tag or commit) into
`/content/mesozoic-labs`. It fetches the root files and the `environments`,
`configs`, `notebook_support`, `notebooks` and `results` directories. The installer in
`notebook_support/colab/install.py` adds the `train` and `viz` extras, keeps Colab's
PyTorch installation and checks the pinned dependency versions.

Setup renders a test frame with EGL on a GPU runtime or OSMesa on a CPU.
If EGL fails, setup tries OSMesa. Check the result before training if you
need video. Rendering failures can leave replays missing even when training,
evaluation and figures succeed. Select `MODE = "repair"` to retry
missing replays while the result bundle is still open. Passing the target
stage seals the bundle. See the [training guide](https://github.com/mesozoic-labs/mesozoic-labs/blob/main/docs/SB3_TRAINING.md)
for repair and how to reopen a saved report with `MODE = "view"`.

The [Drive summary notebook](https://colab.research.google.com/github/mesozoic-labs/mesozoic-labs/blob/main/notebooks/google_drive_summary.ipynb)
compares audited training bundles and includes offline judgements from the repository ledger.
Runs without a verified bundle appear in the audit only.

## Dependencies

The base install includes MuJoCo, Gymnasium and NumPy.
[`pyproject.toml`](https://github.com/mesozoic-labs/mesozoic-labs/blob/main/pyproject.toml)
lists the supported versions and optional dependencies.
[`constraints.txt`](https://github.com/mesozoic-labs/mesozoic-labs/blob/main/constraints.txt)
pins MuJoCo, Gymnasium and Stable-Baselines3 to the releases used in CI and Colab.
It leaves NumPy and PyTorch unpinned so Colab can use its preinstalled CUDA build.
