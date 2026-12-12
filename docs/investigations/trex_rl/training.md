# Local training and held-out evaluation

From the repository root with [the constrained environment](verification.md), choose a new directory.

```bash
export RUNS=$(mktemp -d)/trex-runs
bash docs/investigations/trex_rl/train.sh "$RUNS"
```

[train.sh](train.sh) runs the eight CPU jobs, saves final pairs, evaluates them
and writes a new inventory. All jobs use one environment, a periodic save every
8,192 steps and no publication evaluation. The Hold parent is fixed in advance.
Each child uses `initialize_next_stage`. This manual diagnostic path accepts an
uncertified parent. It does not authorize curriculum advancement.

Each final ZIP and statistics pickle is identified in [checkpoints.json](checkpoints.json).
[inventory.py](inventory.py) also checks the stored seed, training task, parent,
PPO settings, run length and handoff pair hashes. The repository's ZIP files
are test fixtures. No compatible T. rex pair with matching statistics was
available before these runs. Published summaries cannot supply an actor.
The local run directory contains the models and raw logs outside the source patch.
Archive hashes can differ on a rerun.

## What actually trained

| Job | Train seed | Steps | Additional work recorded by SB3 |
|---|---:|---:|---|
| Hold PPO | 42 | 16,384 | 8 rollouts, 80 PPO epochs, mirror KL |
| Hold SAC | 42 | 12,288 | 1,144 gradient updates |
| Recover PPO | 42 | 4,096 | 2 rollouts, 20 PPO epochs, mirror KL |
| Locomote SAC | 42 | 10,240 | 120 gradient updates after 10k warm start |
| Locomote PPO stock and trial | 42 and 44 per arm | 8,192 each | 2 rollouts, 20 PPO epochs each |

These budgets exercise optimizer updates and the transfer path on a local CPU.
They compress the PPO learning rate schedule. Neither PPO child reaches the
end of its warm-up or the collapse backstop. Only Hold PPO reached a periodic
evaluation, at 16,384 steps. Its 40 episodes averaged 4,257.41 and 982.15 steps.
The [heading probes](hold.md) and [exploration scan](pipeline.md) show why this
alone is inadequate evidence of a usable parent.

During Hold PPO selection, source edits overlapped the running process's
policy-interface inspection. It raised `PlantContractError` about an f-string and
declined to rank the candidates. Fresh loaders and both manifest checks succeeded
after the source stabilized. The [separate chooser replay](pipeline_selection.json)
used 2 of 40 starts per heading, two distinct pairs and the common zero control
(36 episodes instead of 720). The minimum remained 40. Robust best ranked
above final and neither passed. Training used final for every PPO child.
The SAC Hold chooser had one pair and selected it without a panel.
The SAC Hold handoff predates the stricter Hold gate. The original Hold
and Recover runs used zero commands. We retained them and repeated all
five Locomote jobs after integrating #737's [command fix](pipeline.md).
Their selection records and the common evaluation below use gate `8f2c056f`.
The [accounting replay](logging.md) verifies the current log fields and totals.

## Single-command Locomote

All four PPO jobs started from the exact same Hold pair, `4c3da8fc7bcd` and
`b5e1c6aa0d04`. The two trial jobs changed only `tracking_progress_fraction`
from zero to 0.25. Each seed's underlying training recipe matched. Along
the first live edge, PPO zeroed the actor and value command columns.
SAC zeroed the actor and both Q networks and their targets. Its parent
was the SAC Hold final and its replay buffer started empty. SAC tests a
separate training path and is excluded from the reward comparison.

All four PPO runs survived 20/20 selection cruises, passed 0/20 and
passed 4/5 stops. SAC lost all 25. [compare.py](compare.py) reloads each
pair, verifies its training task and plant, freezes its own statistics and
uses deterministic actions. It evaluates the stock reward and unchanged
final command range with the current episode classifier. The same 25 starts
were drawn from 73001 through 73030, including stops 73005, 73010, 73012,
73021 and 73030. These are [fresh diagnostic draws](learned.csv). None is
a selection or certification draw.

| Policy | Cruise pass | Cruise falls | Mean speed ratio | Cruise return | Stop pass | Stop return |
|---|---:|---:|---:|---:|---:|---:|
| Stock 42 | 0/20 | 0 | 0.00104 | 796.33 | 5/5 | 6725.55 |
| Trial 42 | 0/20 | 0 | 0.00107 | 796.34 | 5/5 | 6718.89 |
| Stock 44 | 0/20 | 0 | 0.00094 | 797.24 | 5/5 | 6731.70 |
| Trial 44 | 0/20 | 0 | 0.00098 | 796.99 | 5/5 | 6726.84 |
| SAC 42 | 0/20 | 20 | unavailable | −105.15 | 0/5 | −103.28 |

Every final-range PPO cruise had 100% bilateral support, zero touchdowns, zero
post-settle tracking and no timely acquisition. SAC fell before the
scored windows. Changes of less than 0.25 in mean cruise return under
these conditions give no evidence for adopting the trial.

### Why ramp-entry tracking can be misleading

In [the same panel at the start of the ramp](ramp.csv), the cruise requests
range from 0.13125 to 0.2625 m/s. The stop rows are identical and count
only once. Every PPO arm met the timing test on 6/20 cruises with **no
touchdowns**. The lowest speeds overlap the absolute tolerance of 0.2 m/s.
All 20 cruises per arm still failed the full test. SAC fell on all 20.

| Policy | Mean cruise return | Fraction in tolerance after settling | Mean speed ratio |
|---|---:|---:|---:|
| Stock 42 | 1310.94 | 28.37% | 0.00414 |
| Trial 42 | 1312.24 | 28.57% | 0.00430 |
| Stock 44 | 1306.35 | 26.86% | 0.00377 |
| Trial 44 | 1307.00 | 27.06% | 0.00390 |

The trial raised mean ramp-entry return slightly on both seeds. At final
speed the difference changed sign across seeds. Keep
the speed-ratio and contact checks alongside tracking and monitor
acquisition at the final range before crediting a policy for initiation.

## Recover remains a separate child

Recover extends the Hold stage, environment and PPO tables. It does not
inherit the Hold curriculum. Its 140-step width capture precedes the
first push at 200 ± 50 steps. It retains the inherited reward coefficients,
raw action costs, 1.4 BW impact setting and mirror KL. The 100-step
recovery window and 50-step dwell mean 1 s and 0.5 s at 100 Hz.
Only the clock comments changed. There is no registered Recover SAC recipe.

The [zero control](recover.json) and [reloaded PPO](recover_policy.json)
used the repository's fixed off-distribution harness on the training
schedule, 159.70 N for 0.2 s, at 2 ± 0.5 s intervals. This harness reuses
3042–3081. These are the prescribed panel draws, reserved here for
reporting, never used to choose settings. The provisional safe set
gave 0/40 full horizons and 0/40 successes for each. Mean lengths
were 500.25 and 458.95. Recovered shoves were 51/80 and 47/68.
Early falls shorten exposure, so those shove fractions cannot rank the pair.

The checked-in T. rex P3 bounds and fixed height were measured on the
retired r7 parent. There is no fresh r12 calibration or frozen gate
resolution in this checkout. Recover needs a certified Hold parent,
fresh paired nulls and calibration before a gate decision. The two
committed Compsognathus calibration profiles remain byte-identical.
