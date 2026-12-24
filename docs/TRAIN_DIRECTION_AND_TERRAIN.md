# Direction following and randomized terrain

## Follow direction on flat ground

All nine registered land models share the chain `hold → locomote → follow_direction`.
In [the SB3 notebook](../notebooks/sb3_training.ipynb), set `BEHAVIOR = "follow_direction"`
in section 2. The notebook normally trains one stage per session. First train
hold, then locomote, and reuse their passed checkpoints for follow. On the
command line, the curriculum can train the whole chain in one run.

```bash
python -m environments.shared.train --species velociraptor_mongoliensis --embodiment anatomical \
    curriculum --algorithm ppo --target follow
```

Choose the desired species and embodiment. The default CLI target remains
`locomote`. Add `--trunk-from auto` to look for compatible, passed ancestors
in sibling runs. The chain stops if a parent fails. The optional recover
branch is independent. Follow has no numeric alias.

Locomote draws one command per episode. Follow draws another every 5–7 seconds
during a 25-second episode. It requests turns up to 30° in either direction
in the horizontal plane, straight segments, half to full cruise speeds,
stops and restarts. The simulated body keeps its full physics. The task
commands no vertical motion. The new stage retains the parent's command scales,
learned command weights and observation statistics, with no new cruise ramp.
Each model's `follow_direction.toml` beside `locomote.toml` sets a 3M-step budget.

In a new notebook run, open `stages/<stage_dir>/evaluation/` for
`command_tracking_report.json` and `command_tracking_panel_selected.csv`
for the chosen checkpoint. The `command_tracking/v1` follow profile checks
survival, tracking, event settling, stop and turn coverage and gait.
The thresholds are provisional. Under `reports/<stage_dir>/figures/`,
open `command_tracking.png` for a trace and `command_gate_progress.png` for
gate progress. See [the run layout](DRIVE_LAYOUT.md) for the verdict,
checkpoints and older paths.

## Follow direction in open water

Both experimental swimmers use `BEHAVIOR = "follow_direction"` in
the same form. Choose a swimmer, keep `anatomical` and select **Runtime → Run all**.
A command specifies one world-fixed 3D
direction and speed per episode. The vertical component sets a rising or
falling reference. [Swimming runs](../examples/shared/SWIMMING.md) have their
own checkpoints, reports and paired numerical checks. Start from scratch
or a matching Hold checkpoint when moving from the old planar task.

## Legacy terrain and direction pilots

The remaining sections document the earlier `train_behaviors` experiments.
They are historical reference. The pilot loader requires a command-free
parent and refuses current locomote checkpoints. Use the curriculum above
for follow training. Randomized terrain remains outside this chain.
See the [known issues](KNOWN_ISSUES.md) for the parent and contact limitations.

The blocker is heightfield contact. On 2026-09-25 three certified walkers
(T-Rex, velociraptor, compsognathus) finished every plane episode. On a flat
heightfield they finished only 1/13, 0/13 and 0/13 (the HIGH terrain blocker
in [KNOWN_ISSUES.md](KNOWN_ISSUES.md)). The Velociraptor's walker of
that day ran at 3.64–3.66 m/s against its recipes' 2.0 m/s cruise, so its maps
were too small. That walker no longer loads, and since 2026-12-23 the recipes
cruise at 1.88 m/s on 100 m maps.
The cleanup plan's decisions 11 (investigate heightfield contact first) and 13
(re-derive recipe speeds and map sizes from each walker) are recommended, not
taken. Until both are decided, no terrain pilot should start
([CLEANUP_PLAN_2026_09.md](CLEANUP_PLAN_2026_09.md) §2 and §5.1, item 6).

## The eleven behaviors

Each behavior is a recipe that the command-line runner below takes as
`--recipe configs/<species>/<embodiment>/behaviors/<behavior>.toml`, for any
registered model, with PPO.

For general terrain training, use **`difficult_terrain`** or
**`follow_direction_difficult_terrain`**. Each trains one policy across five of
the six terrain families (all but `terrain_contact`), with a new family and
randomized course selected at reset.

| Behavior / TOML filename | Training task | Default additional steps |
|---|---|---:|
| **`difficult_terrain`** | Straight locomotion across flat ground, slopes, bumps, depressions, and mixed terrain | 3M |
| **`follow_direction_difficult_terrain`** | Follow heading/speed commands across flat ground, slopes, bumps, depressions, and mixed terrain | 3M |
| `follow_direction` | Change heading while retaining cruise speed | 3M |
| `follow_direction_speed` | Change heading and speed; stop and restart | 3M |
| `terrain_contact` | Adapt foot contacts to a flat heightfield | 300k |
| `sloped_terrain` | Walk across randomized gentle slopes | 2M |
| `bumps_terrain` | Cross scattered smooth bumps | 2M |
| `depressions_terrain` | Cross shallow solid depressions | 2M |
| `mixed_terrain` | Cross both bumps and depressions | 2M |
| `combined_terrain` | Follow heading and speed commands on slopes | 3M |
| `combined_mixed_terrain` | Follow heading and speed commands over bumps and depressions | 3M |

The nine individual presets remain useful for focused comparisons and staged
adaptation. The two general terrain behaviors combine those terrain families in
one training run.

Each filename ends in `.toml`; for example,
[`configs/compsognathus_longipes/anatomical/behaviors/follow_direction_difficult_terrain.toml`](../configs/compsognathus_longipes/anatomical/behaviors/follow_direction_difficult_terrain.toml).
The notebook selects the current curriculum. In particular,
`BEHAVIOR = "follow_direction"` trains the [flat-ground stage](#follow-direction-on-flat-ground)
for land models. The older recipe with the same name runs only through
`train_behaviors`. The notebook has no terrain selection.

## Model-specific recipe settings

Speeds start from each model's locomotion target. Terrain sizes follow the
actual simulated animal, including the tail; the two Compsognathus models have
much smaller ground features and slower commands than T. rex. Each terrain map
fits a 25-second straight cruise and the animal's full extent. The Compsognathus
recipes use 1,250 control steps; the other models use 2,500, giving the same
25-second horizon at their respective control rates.

| Species ID | Embodiment | Cruise speed (m/s) | Bump height / depression depth (mm) | Feature radius (m) | Flat spawn radius (m) | Map width (m) |
|---|---|---:|---:|---|---:|---:|
| `velociraptor_mongoliensis` | `anatomical` | 1.88 | 8 | 0.38–0.56 | 1.50 | 100 |
| `tyrannosaurus_rex` | `anatomical` | 0.89 | 13.5 | 0.52–0.86 | 3.00 | 60 |
| `brachiosaurus_altithorax` | `anatomical` | 0.75 | 25 | 0.90–1.50 | 3.50 | 50 |
| `dibothrosuchus_elaphros` | `anatomical` | 0.90 | 6 | 0.32–0.50 | 1.25 | 60 |
| `compsognathus_longipes` | `anatomical` | 0.08 | 5 | 0.18–0.32 | 0.80 | 8 |
| `compsognathus_longipes` | `robot` | 0.04 | 4 | 0.15–0.25 | 0.50 | 5 |

These are initial training settings, not measured competence thresholds.
Feature heights are nominal maxima: overlapping features and the 3° grade cap
can change the final physical height. Maps record their measured height range,
maximum grade, and exact sample hash. Heightfield resolution and smooth feature
radii are specified in each TOML. Command normalization scales stay fixed across
one model's recipes so adaptation preserves the meaning of learned inputs.

Every recipe declares `[behavior] species` and `embodiment`, its stable behavior
`name`, and `parent = "locomote"`. The runner resolves that parent through the
model's `stages.toml`, loads its locomote environment settings, and checks the
supplied checkpoint's species, embodiment and stage. Parentage is explicit: the runner takes its
source only from an explicit `--checkpoint` / `--vecnormalize` pair, in every
load mode and for evaluation (it refuses a missing one), and it never adds these
behaviors to the canonical certification curriculum.

## Run training from the command line

Install training dependencies from the repository root:

```bash
pip install -e '.[train,test]'
```

Use a current-interface PPO locomote checkpoint and its matching,
identity-tagged normalization file for the selected model. Checkpoints are not
included in the repository.

```bash
python -m environments.shared.train_behaviors \
  --species compsognathus_longipes --embodiment anatomical \
  --recipe configs/compsognathus_longipes/anatomical/behaviors/follow_direction.toml \
  --checkpoint /path/to/compsognathus/walker.zip \
  --vecnormalize /path/to/compsognathus/walker_vecnormalize.pkl \
  --output /path/to/runs/compsognathus-follow \
  --steps 4096 --eval-episodes 5 --seed 42
```

The output directory must be new or empty. PPO completes full rollouts, so actual
steps can exceed the requested count; `run.json` records both. A short check
validates execution, while the recipe budget provides a starting training budget.
Omit `--seed` for a fresh run seed, saved in the results (an integer repeats the
course); omit `--steps` to use the recipe budget, or the remaining budget on
resume; `--steps 4096` is a quick pipeline check. `--eval-only` performs no
learning. No cloud job is submitted. A run uses one CPU environment and inherits
the parent checkpoint's PPO network and rollout settings.

The loading mode follows from the flags, always with the matching saved pair in
`--checkpoint` / `--vecnormalize`:

- no flag (preparation) starts from that model's current canonical
  **locomote** PPO checkpoint and activates its reserved command inputs;
- `--resume` continues the same behavior recipe from a matched behavior bundle;
- `--adapt` transfers a learned behavior to a compatible next recipe for the same
  model, retaining learned command connections and recording its parent.

Use at least five evaluation episodes (`--eval-episodes`, default 5) for the
general terrain behaviors to cover every enabled family. Results show each
family's episode count, survival, falls, and command tracking; fewer episodes
explicitly mark coverage as incomplete. Five episodes provide only one trial per
family, which checks coverage rather than establishing competence. Use 25 or 50
episodes for a more useful comparison, including unseen seeds, and inspect the
individual outcomes.

Runs made from the notebook before the PR-12 slice wrote to
`logs/<species>/ppo/behaviors/<behavior>/<run-id>/` (on Google Drive when it
was mounted, otherwise in that checkout's `logs/`). None is on Drive: nothing
was trained beyond 4,096-step smoke runs
([CLEANUP_PLAN_2026_09.md](CLEANUP_PLAN_2026_09.md) §5.2). Any such output is
evaluation-only pilot output (decision D-D9); leave it in place.

The recipes use a constant learning rate of 5e-5 and PPO clipping of 0.02 for the
first 100,000 adaptation steps, then 0.2. Exact-task resume retains that warmup
anchor. Reward normalization adapts during training and is disabled for scoring.
Preparation zeros only newly activated command columns and their optimizer
moments, preserving other weights and statistics and checking initial
policy-action/value equivalence. The three command inputs' statistics restart
at mean 0 / variance 1, so commands enter the policy at their own scale from
the first step, and then update like every other input (decision D-D3; the
manifest stages hold them at identity instead, decision D-D60). Preparation
refuses a walker that trained on live commands, one whose task fingerprint has
a `command` section, before it reads the walker's files: zeroing its command
columns would erase what it learned, and a command-trained walker continues as
a manifest node instead (decision D-D60). Since decision D-D62 every committed
locomote stage trains on a live command, so a recipe starts only from a command-free
walker on the current plant interface, and no committed path produces one:
that interface is this unreleased series' own (`configs/plant_versions.toml`
note 24), every committed locomote stage declares `[commands]`, and
`--override commands.*` is refused. The current `follow_direction` stage retains
the command inputs learned in `locomote`, so it also cannot supply a command-free
parent for the terrain pilots. A walker trained on live commands would interpret
the pilot's zero command as a request to stand still. See the
[original design](BEHAVIOR_RECIPES_PLAN.md#46-follow-direction) for the earlier
assumptions about the parent policy.

The normalization file is a plain SB3 `VecNormalize`. A bundle trained before
consolidation PR-8 neither resumes nor adapts: `--resume` and `--adapt`
refuse it, and its normalization file, which names
the deleted `BehaviorVecNormalize` class, is refused wherever a behavior
loader reads it. Evaluate it at the commit that trained it (`run.json`'s
`git_commit`). Resume and adaptation verify bundle hashes. Since
consolidation PR-9 a behavior checkpoint carries the canonical stamps: the
plant identity, the recipe env's task fingerprint (`run.json` and
`bundle.json` record it as `task_fingerprint`) and the preparation report
as its task lineage. `--resume` requires the same fingerprint; `--adapt`
the same species and embodiment, plant, command mode, scales and adapter, and the same
versioned implementation (the fingerprint's stage, `command-terrain/v2`,
not source-file hashes). A bundle saved earlier records no task
fingerprint: `--resume` and `--adapt` refuse it by name (its
`mesozoic.behavior-bundle/v1` schema), and the certification panel as
another task.

## Follow directions on difficult terrain

The historical pilot sequence was a command-free walker → `follow_direction` →
`follow_direction_speed` → `terrain_contact` → `difficult_terrain` →
`follow_direction_difficult_terrain`. The examples below assume a compatible
pilot checkpoint. Current curriculum checkpoints are ineligible.

Start terrain work with `terrain_contact`. Even a zero-height heightfield changes
foot contacts compared with the original plane. Every terrain recipe sets its
original-plane episodes in its terrain sampler: the focused presets, including
`terrain_contact`, run one plane episode in each shuffled block of four, and the
general recipes one in each block of five. Compare slopes, bumps, and
depressions separately as well as assessing the combined training run.

Use `--adapt` when transferring a behavior checkpoint to another compatible
recipe. For example, after contact adaptation and general terrain training:

```bash
python -m environments.shared.train_behaviors \
  --species compsognathus_longipes --embodiment anatomical \
  --recipe configs/compsognathus_longipes/anatomical/behaviors/follow_direction_difficult_terrain.toml \
  --checkpoint /path/to/runs/compsognathus-terrain/model.zip \
  --vecnormalize /path/to/runs/compsognathus-terrain/vecnormalize.pkl \
  --output /path/to/runs/compsognathus-combined --adapt
```

Use `--resume` for the same recipe. Without `--steps`, resume trains only the
remaining recipe budget; explicit steps are additional. Compatible command
schedules and terrain parameters can change through adaptation, while changes
to the animal, command scaling or adapter, control timing, or the versioned
implementation are rejected.
Matched snapshots are saved about every 100,000 steps after completed updates;
`latest_checkpoint.json` identifies the newest one. Keyboard interruption also
saves a bundle. Resume preserves learning progress and starts fresh episodes.

## Terrain templates and randomization

Every terrain recipe configures a weighted, balanced sampler. The two general
terrain recipes use:

```toml
[terrain_sampler]
flat = 1
sloped = 1
bumps = 1
depressions = 1
mixed = 1
terrain_contact = 0
```

Each shuffled five-episode block visits every enabled family once with these
weights. Positive integer weights repeat a family that many times per block; zero
disables it. A table states all six families, and the sum must be between 1 and
1,000. The original plane is the `flat` family. `terrain_contact` is a
zero-height heightfield on the recipe's map, which still changes foot contacts
compared with the plane; the other families are the gentle templates. Each
focused preset uses `flat = 1` with its own family at 3 (the `terrain_contact`
preset: `terrain_contact = 3`). A recipe with `[terrain]` and no
`[terrain_sampler]` runs every episode on that terrain. `env.flat_probability`
is retired, and a recipe that sets it is refused: `flat = 1` beside the
terrain's own family at 3 is the former 0.25.

At reset, the sampler chooses the episode's family and creates its seeded course.
**The family and the physical surface stay fixed throughout that episode.**
Commands can change during the episode, but the ground does not change underneath
the animal. The next reset advances the seeded family schedule and course
variation. The TOML's `[terrain]` section supplies the selected model's common
map dimensions, smoothness limits, spawn apron, and feature sizes; each family
sets its own surface on that map.

Templates define the kind and scale of ground; seeds change its layout. The
`sloped` template combines a broad grade with small smooth ripples. `bumps`,
`depressions`, and `mixed` have a level base and localized smooth features.
Depressions have solid bottoms: they are shallow bowls, not open gaps.

Each run gets its own course. Episodes vary that layout slightly, including
feature positions, sizes, and amplitudes, while preserving a flat spawn apron.
Terrain and command randomness use independent streams. Explicit reset seeds
repeat complete resets; resets without a seed advance the episode stream.
Evaluation uses a separate seed stream. Reserve fixed seeds for comparisons and
unseen seeds to check whether a learned behavior transfers to new layouts.
Evaluation visits each recipe's enabled families in a balanced sequence (the
plane alone for `follow_direction` and `follow_direction_speed`, which run
without terrain) and reports each family separately. Missing families are
listed as unevaluated, with no invented survival or tracking result. The
family counts and coverage flag make small evaluation budgets visible.

Every reset is recorded in `training_episodes.jsonl`. Rebuild an episode from its
saved terrain manifest:

```python
from environments.shared.terrain import TerrainConfig, generate_terrain

terrain = generate_terrain(
    TerrainConfig(**saved_manifest["config"]),
    run_seed=saved_manifest["run_seed"],
    episode_index=saved_manifest["episode_index"],
)
assert terrain.manifest()["samples_sha256"] == saved_manifest["samples_sha256"]
```

Surface queries use MuJoCo's triangular heightfield interpolation. Terrain-aware
clearance and contact checks use the animal's local ground height. This release
covers smooth solid terrain; steps, large obstacles, slippery patches, automatic
difficulty promotion, terrain look-ahead sensing, and MJX training are not part
of these recipes.

## Save video replays and their heat maps

Install `pip install -e '.[train,viz]'` and add `--record-video`. To replay a saved
behavior bundle, use the same compatible recipe and source revision with
`--eval-only --resume --record-video --eval-episodes 3 --seed 42`, writing to a
new output directory. `--video-fps` changes playback rate, not physics timing.
The bundled encoder does not require a system FFmpeg installation.

Each scored episode saves a directory such as `replays/episode_000_seed_12345/`:

- `replay.mp4`: the exact trajectory used for that episode's evaluation.
- `terrain_full_map.png`: the entire physical map with the actual path.
- `terrain_local_map.png`: a close-up with a local color range for small features.
- `terrain_and_path.npz`: exact physical height samples, trajectory, and timing.
- `manifest.json`: template, seeds, sample hash, episode outcome, and file hashes.

The terminal frame is captured before automatic reset. Maps use the physical
heightfield that the animal crossed. Exports check the sample hash and publish a
replay directory only after all files are complete; requested video or map
failures fail visibly. Original-plane episodes receive clearly labelled
`flat_plane_full_map.png` and `flat_plane_local_map.png` reference maps.

To inspect a downloaded or moved run, keep `run.json` and its complete
`replays/` directory together: each `replays/<episode>/manifest.json` names its
`replay.mp4` and map images relative to that directory, so a moved run stays
readable even where the run-level index still records another machine's
original paths. (The notebook's display helper left with the PR-12 slice.)

## Read the results

The output includes matched `model.zip`, `vecnormalize.pkl`, and `bundle.json`,
along with `run.json`, `progress.csv`, reset manifests, and per-episode command
and step logs. Results retain the starting checkpoint, species, embodiment and parent
identity, resolved settings, requested and actual steps, duration, and evaluation
measurements. Video recording adds the matched replay directories above.

Assess heading acquisition, speed error, sustained stopping, full-horizon
survival, and exposure to the terrain together. Radial distance is a course
progress diagnostic, not proof of success: the animal may walk the wrong way,
fall after progressing, or stay on the flat apron. Planned commands missed after
an early fall remain visible. Compare flat-ground retention separately from
terrain exposure and keep a frozen parent for paired checks.

### Existing T. rex runs

The eight `[pilot]` recipes that #540 shipped under `configs/trex/behavior_pilots/`
left with consolidation PR-6 (2026-09-20), together with the `[pilot]` recipe
dialect and the `environments/trex/scripts/train_behaviors.py` entry point. Six
of them were the `configs/trex/behaviors/` recipes with the defaults left
unwritten (`trex_gentle_terrain` was `sloped_terrain`); `trex_combined_terrain`
and `trex_follow_direction_speed` commanded a minimum speed of 0.5 where the
supported recipes then commanded 0.525 (half the 1.05 cruise speed of the time). A 2026-09-15 pilot
run stays self-describing, because its `run.json` `recipe` and `bundle.json`
`training_recipe` hold the recipe inline, and its outputs are evaluation-only
(decision D-D9); no recipe in the repository reproduces it for `--resume` or
`--adapt`. T. rex training uses `configs/tyrannosaurus_rex/anatomical/behaviors/` and
`python -m environments.shared.train_behaviors`. Do not edit old manifests or
rename old recipe contents to force a resume: bundle identities guard the
meaning of the saved evidence.

Consolidation PR-7 (#556) deleted the separate T. rex behavior class
(`environments/trex/envs/behavior_env.py`); T. rex now uses the same behavior
environment as every species. Its bundles carried the
`mesozoic.trex-command-terrain/v1` identity, which `--adapt` no longer accepts,
and every species' identity hashed the behavior sources that PR-7 changed. A
behavior bundle trained before PR-7, for any species, therefore cannot be
resumed, adapted or re-paneled; keep it as evaluation-only evidence (D-D9).
Since PR-9 the identity is the recipe env's task fingerprint, and every
bundle saved before PR-9 is refused by name.
