# T. rex training and selection

This review follows the registered stages in `configs/tyrannosaurus_rex/anatomical/stages.toml`
through `config.load_stage_config` and `train_base._train_stage_body`. Hold is the
parent of both Locomote and Recover. The separate terrain recipe trainer has its own protocol.

## What the policy sees

- Each reset loads the home keyframe, adds independent uniform ±0.05 noise to the
  21 hinge positions and all 27 velocities, and seats the root on the floor. Root XY
  and orientation start at home. Recover draws a push schedule after that jitter.
- The 59 inputs are 21 joint positions, 21 velocities, projected gravity, gyro,
  heading-frame velocity, acceleration, two summed foot touches and three command
  values. The six passive toe hinges are sensed. No input directly supplies world yaw.
- Hold and Recover supply three zeros. Locomote uses a separate command generator
  seeded by `[reset_seed, episode_index, 0xC044]` and a PCG64 schedule. It draws a
  heading offset uniformly within ±0.26 rad, then a stop with probability 0.15,
  else a uniform cruise speed. The 600 s switch interval exceeds the 10 s horizon.
  Yaw is 1.5 times heading error, capped at ±0.3 rad/s. Forward speed
  scales by cosine of error with a 0.25 floor. The command
  channels divide forward, lateral (always zero here) and yaw by 1.5, 1 and 0.6.
  Stops mask heading. Reward uses the executed command and the next observation
  carries the updated one.
- Fifteen residuals control neck/head (3), legs (4 each) and tail (4). Each is
  clipped, low-passed at 10 Hz from the first action and mapped asymmetrically
  about the home actuator control. Five 2 ms substeps give 100 Hz. Hold and
  Recover price clipped raw smoothness, jerk and saturation. Locomote uses
  filtered values even in the stand block. The energy proxy uses filtered actions.
- The episode ends for pelvis height outside 0.70–1.55 m, excessive tilt
  (1.047 rad), nosedive (drop in forward Z of 0.508 for Hold/Recover,
  0.62 for Locomote), snout below 0.12 m, skull below 0.45 m or a disallowed
  body-floor contact. The fall charge follows reward assembly. The 1000-step
  time limit alone truncates without a charge.

## Training path

| PPO setting | Hold | Locomote | Recover |
|---|---|---|---|
| Stage budget | 11M | 8M | 3M |
| Steps per worker / batch | 2048 / 128 | 4096 / 256 | 2048 / 128 |
| Linear learning rate | 3e−5 → 1e−5 | 5e−5 → 1e−5 | 3e−5 → 1e−5 |
| Discount / target KL | 0.98 / 0.03 | 0.995 / 0.05 | 0.98 / 0.03 |
| Entropy coefficient / decay horizon | 0.005 → 0 / 7M | 0.005 → 0.001 / 4M | 0.005 → 0 / 2M |
| Warm start from Hold | none | 300k | 100k default |
| Mirror KL | yes | no | yes |

All use separate 512→256 policy and value networks, 10 epochs, GAE λ 0.95
and clip 0.20. During the edge warm-up `StageWarmupCallback` replaces clip
and entropy with 0.02 each. Entropy decay resumes on the absolute step clock.
Same-stage resumes skip the warm-up. The Locomote speed range starts at
0.13125–0.2625 m/s and reaches 0.525–1.05 over 2M training steps in 10k
increments on subsequent resets. Evaluation always uses the final range.
Short PPO jobs compress the learning rate schedule while leaving warm-up,
speed ramp, entropy decay and collapse windows at their configured steps.

Hold initializes log standard deviation at −1.5. `MirrorKLPPO` uses the
plant-bound mirror map, symmetric observation moments, paired log standard
deviation gradients and a mirrored critic. The policy loss adds 0.3 × mirror
KL with detached target and σ floored at 0.01. Independent forward passes
can still differ under reflection. Critic phase is off in TOML and the smoke
run (recipe `054ab483…`). The proposed r12 Hold replication in
[Next steps](../../NEXT_STEPS.md) explicitly enables it (`c64211e8…`).
That option adds three critic-only inputs. Training drops or re-phases them
on the child edge as appropriate.

Training uses VecNormalize observations clipped at 10. Command statistics
stay at identity. PPO divides rewards by the running standard deviation
of discounted returns using the stage discount and clips at 50. Evaluation freezes the matching sidecar and reports raw rewards.
Across an edge, observation statistics carry, return statistics reset and
the child inherits the policy's learned noise. A first live task zeros
untrained command columns and optimizer moments, then checks command
blindness. No committed T. rex child sets `warm_start_log_std`.

SAC uses unnormalized rewards, batch 256, γ 0.99, τ 0.005, auto entropy,
10k learning starts and 8 gradients per 16 environment calls. Hold uses
LR 3e−4 and a 300k buffer. Locomote uses 1e−4 and 1M. Its edge warm-up
seeds the entropy coefficient at 0.02 and reduces LR to 1e−5. Recover
declares no SAC table. A SAC reload starts with an empty buffer and fresh
counter. Only a periodic same-stage PPO continuation restores its step
counter and evaluation history. Same-stage loads check task compatibility,
and a child checks the declared parent and records lineage. A manual CLI
load can use an uncertified pair for diagnostics.

## Which draws matter

| Role | Observed plan |
|---|---|
| Train | run seed + worker rank, one worker in the smoke jobs |
| Repeated in-training evaluation | Run seed + 1000, then unseeded resets. 40 episodes for Hold/Recover. Locomote gives 26 cruise / 4 stand at 1042, 29 / 1 at 1044. |
| Select Hold or Recover handoff | 2042–2081 |
| Certify Hold or Recover | 3042–3081 |
| Select Locomote handoff | 2042–2065 and 2069, including stands 2042, 2054, 2056, 2058, 2069 |
| Certify Locomote | 3042–3063, 3074, 3082, 3112, including stands 3052, 3060, 3074, 3082, 3112 |
| Explore PPO noise | 12042–12081, three independent noise streams by default |
| Compare learned policies in this review | fresh starts from 73001 |

The old noise scan reused **40/40** Hold certification starts and **23/25**
Locomote certification starts. We reused the calibration block and replay
path from the Velociraptor review (`b8622e20`). The regression test checks
the actual selection, certification, audit (7042) and calibration draws
pairwise across all models. These search intervals can overlap in principle.
If a command family were rare, certification could scan up to 10,000 seeds
through 13041 and draw from calibration. The current T. rex panel fills by
3112. Recheck when changing the command mix or panel size. Use `--seed 3042`
for historical replay only. Each setting receives the same noise draws
from `[seed, 20261126, stream]`. Check the actual worker
blocks as well. At four workers, the older proposed Hold seeds 43 and 44
would share reset streams 44–46 even though the policies have different
random seeds. Space independent training seeds by at least the worker
count and check against all panel draws. The one-worker comparisons here
use disjoint training blocks for seeds 42 and 44.

The PPO `policy_probe` reads a fixed, historical state bank at 3042 and 3043 under
an RNG guard without updating parameters or ranking checkpoints. Nine of ten
states were reachable. The +0.03 ankle lean at 3043 ended at step 515, before
its step 599 sample. These states are unsuitable for tuning. The command-blindness
check at 3042 uses synthetic observations only. Publication metrics seeded at run seed + 3000
can also coincide with certification and provide no fresh validation.

The default evaluation and checkpoint cadence is 100k. Retention keeps
five recent periodic pairs plus Hold's 500k archives. Best mean return and
robust best (mean − SD per family, then weighted 85/15 across cruise and
stand for Locomote) nominate candidates alongside the final pair. Handoff selection
orders passing candidates first and breaks ties in robust, best, final order
after the gate statistics. Hold compares the lower confidence bound for
seeds clean at **all** six whole-scene yaws (−90°, −45°, 0°, 45°, 90°, 180°),
then headings passed and the weakest heading bound. Two training seeds
are required for Hold replication. Locomote compares cruise success bound,
stand success fraction and cruise survival bound. Recover needs a frozen
resolution with paired nulls. The selected model and statistics digests go
into `models/handoff_choice.json`. Certification rolls its own panel.

## Which commands actually reached the learner

Before PR #737, `VecNormalize` updated its moments and normalized the live
command in one pass. Restoring those moments afterward left a stale input in
SB3's pending observation. Commit `96618d65` restores the pre-scaled command
there too, at training start and after every vector step, including automatic
resets. We reran the Locomote PPO and SAC jobs with that fix. The original Hold
and Recover jobs used exactly zero commands throughout. Their inputs were
unchanged. The frozen sidecars used for evaluation never update moments.

We reset a real Locomote environment at ramp entry under each Hold sidecar.
The table compares the pending input before and after the callback with the
environment's own scaled command. Errors are maximum absolute differences
over the three channels. The lateral request was always zero.

| Parent / reset seed | Forward | Yaw | Before | After |
|---|---:|---:|---:|---:|
| PPO / 42 | 0.140733 | 0.151258 | 2.354e−6 | 0 |
| PPO / 44 | 0.144714 | −0.103297 | 2.250e−6 | 0 |
| SAC / 42 | 0.140733 | 0.151258 | 6.288e−6 | 0 |

Carried observation counts were 32,770 for mirror PPO and 12,289 for SAC,
which kept the discrepancies small. The next five zero-action steps per
reset also matched after correction. This checks input handling only. At
transfer the actor's command weights start at zero. A learned response
requires updates. All 28 tests in `test_phase_d_identity_slice.py` passed
on the #737 base, including live PPO and SAC inputs and terminal replay.

<details>
<summary>Reproduce the live-input check</summary>

Set <code>RUNS</code> to the [local training directory](training.md).

```bash
python -m pytest -q environments/shared/tests/test_phase_d_identity_slice.py
python - "$RUNS" <<'PY'
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from environments.shared.config import load_stage_config
from environments.shared.curriculum.command_identity import CommandIdentityCallback
from environments.shared.model_id import ModelId
from environments.tyrannosaurus_rex.anatomical.env import TyrannosaurusRexAnatomicalEnv

kw = load_stage_config(ModelId("tyrannosaurus_rex", "anatomical"), "locomote")["env_kwargs"]
cmd = kw["command_config"]
kw["command_config"] = cmd.ramped(cmd.cruise_ramp_start_fraction)
for parent, seed in (("hold", 42), ("hold", 44), ("hold_sac", 42)):
    vec = DummyVecEnv([lambda: TyrannosaurusRexAnatomicalEnv(**kw)])
    path = Path(sys.argv[1]) / parent / "models/stage1_final_vecnorm.pkl"
    env = VecNormalize.load(str(path), vec)
    env.training = True
    env.seed(seed)
    count = env.obs_rms.count
    obs = env.reset()
    raw = env.get_original_obs()
    before = np.abs(obs - raw)[0, -3:].max()
    cb = CommandIdentityCallback()
    cb.model = SimpleNamespace(get_vec_normalize_env=lambda: env, _last_obs=obs)
    cb._on_training_start()
    print(parent, seed, count, raw[0, -3:], before, np.abs(obs - raw)[0, -3:].max())
    np.testing.assert_array_equal(obs, env.normalize_obs(raw))
    for _ in range(5):
        obs, _, dones, infos = env.step(np.zeros((1, 15), dtype=np.float32))
        cb.locals = dict(new_obs=obs, infos=infos, dones=dones)
        cb._on_step()
        np.testing.assert_array_equal(obs, env.normalize_obs(env.get_original_obs()))
    env.close()
PY
```

</details>

## Local checks

The [PPO probe rows](pipeline_ppo.csv) show that all three stages kept the
command moments at identity. The probe records statistics and cannot detect
the stale inputs above. Across eight updates of seed 42, Hold's learning
rate went from 2.75e−5 to 1e−5 while entropy barely changed (0.004999 to
0.004988). Locomote's two updates used 3e−5 and 1e−5. Recover's used 2e−5
and 1e−5. Both children trained entirely inside warm-up at entropy coefficient
0.02. The first Locomote and Recover actuator standard deviations match
Hold's saved values. These measurements are from the short jobs only.
`obs_rms_count` includes mirrored samples on Hold and Recover.
`rollout_max_abs_mu_mean` is the largest absolute entry of each
`policy_probe.npz` row's `rollout_mu_mean`, the policy's mean residual
per actuator averaged over the rollout. The two `stock_42` rows use
the Locomote rerun after #737.

To repeat, use the seed-42 Hold smoke run's models directory. The scan needs
a fresh output path. This uses the final pair regardless of the selection result.

```bash
M="${RUNS:?Set RUNS to the output directory from train.sh}/hold/models"
for seed in 15042 12042; do
    python -m environments.shared.scripts.warm_start_noise_scan \
        --species tyrannosaurus_rex --embodiment anatomical \
        --model "$M/stage1_final.zip" --vecnorm "$M/stage1_final_vecnorm.pkl" \
        --seed "$seed" --episodes 4 --streams 1 --log-std -3.5 -3 -2.5 -2 -1.5 \
        --out-dir "scratch/trex-noise-$seed"
done
```

At ramp entry the [matched starts](pipeline_noise.csv) included one stop
in the initial 15042–15045 scan (15043) and two in the 12042–12045
replication (12044 and 12045). Survival counts agreed at every setting.
The 16,384-step Hold parent's deterministic mean survived 8/8 but averaged
−0.017 m projected displacement. Its own σ 0.222–0.224 survived **0/8**
despite zero clipping, averaging 257.5 and 193 steps respectively. A
uniform log σ of −1.5, −2 and −2.5 survived 0, 0 and 4 starts of 8.
Extending the grid downward gave 8/8 at both −3.5 and −3, with zero
recorded lift-offs on those survivors. Repeated settings on identical
seeds reproduced each episode exactly.
These are survival counts at fixed noise on a short-trained parent. Low
noise can leave the policy stationary. Keep inherited noise pending a full
40 × 3 scan of a certified parent, a fresh-seed check and a matched training
comparison measuring initiation, cruise tracking, gait and stop quality.

The [six-heading handoff check](pipeline_selection.json) runs the actual
chooser in a temporary directory. Only the selection report size changes.
The minimum stays at 40, so a two-seed grid cannot pass. The training
process saw a concurrent source edit during post-training fingerprint
inspection and refused to rank the pairs. This separate run used a fresh
process and left the original artifacts intact.

The two distinct checkpoints shared a zero-action reference at each yaw
on seeds 2042 and 2043. The chooser recognized `best_model` as identical to
`robust_best_model` and ranked that pair first. It held cleanly on 2/2
seeds at all six headings, compared with 1/2 for `stage1_final`. Both
fell short of the 0.80 lower confidence bound (0.224 and 0.025).
All PPO children used the preselected final pair for a common starting
point. This check did not run certification.

```bash
python - "$M" <<'PY'
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
import json
import sys

from environments.shared.config import load_stage_config
from environments.shared.model_id import ModelId
from environments.shared.reporting.handoff_choice import choose_stance_heading_handoff

mid = ModelId("tyrannosaurus_rex", "anatomical")
cfg = load_stage_config(mid, "hold")
cfg["curriculum_kwargs"]["stance_report_episodes"] = 2
assert cfg["curriculum_kwargs"]["min_eval_episodes"] == 40
with TemporaryDirectory() as out:
    for stem in ("robust_best_model", "best_model", "stage1_final"):
        for suffix in (".zip", "_vecnorm.pkl"):
            copy2(Path(sys.argv[1]) / (stem + suffix), out)
    result = choose_stance_heading_handoff(
        mid, 1, stage_config=cfg, model_dir=out, final_stem=Path(out) / "stage1_final"
    )
    assert result and all("error" not in row for row in result["candidates"])
    print(json.dumps({
        "purpose": "Shortened diagnostic selection only, 2/40 seeds per heading",
        "choice": result,
    }, allow_nan=False, indent=2))
PY
```
