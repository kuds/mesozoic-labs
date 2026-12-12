# T. rex Hold and Locomote review

**Keep the stock rewards. Tighten two episode checks and fix the evidence used to judge training.**
All four short PPO Locomote runs stood through the fresh moving commands. None learned to walk.
No checkpoint in this investigation is certified.

The [three-species comparison](../../reviews/THEROPOD_HOLD_LOCOMOTE.md) summarizes the shared
pipeline and the different support, tracking and impact criteria.

## Findings in priority order

1. **The stop gate accepted repeated stepping.** On eight fresh starts, [creeping, marching and intermittent lifts](stands.md)
   passed 24/24 before and 0/24 after. Quiet stands and corrections passed 32/32 both times.
   T. rex now requires at most 0.10 m net displacement, at least 98% bilateral support
   and at most 0.125 touchdowns per foot per second after the first second. These are episode
   checks on the existing floor records. A slow supported shuffle that comes back can still pass.
2. **Hold admitted a hop with a hard landing.** The [two-knee pulse](hold.md) passed 24/24 before
   and 0/24 after requiring zero airborne physics substeps after step 200. Quiet stands and hip
   corrections stayed clean. Supported adjustments peaked at 1.61–1.66 body weights.
   Keep the 1.5 BW gate in settling only and the 1.4 BW reward threshold. Ordinary walking
   peaked near 1.90 BW. Do not transfer the Hold impact cost to cruise.
3. **The logs overstated reward and could conceal lost walking.** The component sum on a mixed
   Locomote rollout fell from 4.7363 to the true 4.5611 per step. [Accounting and warnings](logging.md)
   reuse the shared work in [#736](https://github.com/kuds/mesozoic-labs/pull/736)
   and [#737](https://github.com/kuds/mesozoic-labs/pull/737). This review adds absolute
   cruise tracking and survival warnings. These do not stop training or rank checkpoints.
   The inherited [noise scan](pipeline.md) starts at 12042, removing overlap with 40 Hold
   and 23 Locomote certification draws. The five Locomote runs include #737's fix to the
   live command seen by the learner.
4. **Moving can pay less than standing at initiation.** At 1.05 m/s straight, the stock gait
   earned 0.753 per step over the first 2 s against 0.795 standing. An optional
   [directional term](rewards.md) raised it to 0.771. The same trial paid more for skidding,
   hopping and a missed turn. It did not improve [paired PPO cruise success](training.md).
   Its fraction defaults to zero. The 2.5 tracking ceiling, stop score, 1.12 s window,
   5% flight cap, ramp, noise and all default training rewards are unchanged.

At 0.635 m/s the straight [reference walk](movement.md) reached a 0.999 speed ratio but took
2.50–2.53 s to acquire the command, later than the 2.12 s allowance. A separate
walk–brake–stand–restart script met the one-second stop dwell on 3/4 starts,
then 4/4 fresh starts with 0.20 s longer before restart. All four missed the
shared transition deadlines. The short PPO policy
never acquired either walk. These transitions are diagnostics outside the single-command gate.

## What to run next

First replicate the 11M Hold recipe on independent worker seed blocks. Require the
unchanged confidence and replication rules with the new contact check and the full six-heading
comparison. Use a certified parent's own normalization. Repeat the 40 × 3 exploration scan
on independent starts and test any noise change separately. Recalibrate Recover from a
certified current parent before freezing a new resolution. Its inherited task is unchanged.

For Locomote, run paired 8M trials through the entire 2M ramp, matching the Hold parent,
training seeds, update budgets and selection protocol. Reserve untouched certification
draws and a new diagnostic panel. Compare on the stock reward by speed and offset.
Adopt shaping only with a repeatable improvement in timely acquisition and cruise success
across seeds, full gate passes, and no loss in stand corrections, survival, slip,
contact quality or braking and restart. Otherwise leave it off. The paired 8,192-step
runs cover two PPO updates and never reach the first ramp increment.

## Review guide

- [Baseline, identities, verification and replay](verification.md)
- [Pipeline, effective settings and seed map](pipeline.md) and [reward scales and ceilings](rewards.md)
- [Training and Recover](training.md), [checkpoint hashes](checkpoints.json), [ramp entry](ramp.csv) and [final-speed scores](learned.csv)
- [Hold measurements](hold.md), [zero-command challenge](stands.md), [tracking and transitions](movement.md) and [logged totals](logging.md)

Each section links the underlying records and commands. Scripts, diagnostic policy
panels and historical replay serve different purposes. The archived evidence and
other animals' tasks and physics remain unchanged.
