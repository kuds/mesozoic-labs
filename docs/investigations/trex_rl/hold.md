# T. rex Hold on physics r12

## What changes

**Require continuous ground contact after settling.** The original Hold episode
screen admitted a brief two-foot hop. On a clean reset, driving both knees to −0.5
for just two control steps at 3 s gave 99.75% bilateral duty and 0.125 touchdowns
per foot per second, inside both limits. The animal spent 11 physics substeps
(22 ms) airborne and landed at 3.33 body weights (BW). It earned 4388.1 against
4420.5 for zero residuals. The T. rex now uses the existing
`max_window_airborne_substeps = 0` in the six-heading Hold gate. A step
correction may still lift a foot. It must keep the other foot on the ground.

Keep the reward and the 1.5 BW settling limit. Three independent, noisy one-foot
adjustments at the training heading peaked at 1.611–1.658 BW after settling.
All passed the original screen and the new one. Extending the 1.5 BW bar into
the last eight seconds would reject all three. Hard landings without flight
remain possible and incur a cost above 1.4 BW. No new peak limit was fitted.

The gate reads the summed normal forces on each leg from floor contacts. It
counts flight when both legs read at or below 0.1 N. A leg counts as down on
a step when loaded for at least 3 of its 5 substeps. The reward uses pad and digit touch,
penalizing each step by twice the peak excess over 1.4 BW and by the fraction
of airborne substeps. One BW here is 838.9512 N. During a fall, other bodies
can strike the floor and the two force measurements can diverge.

| Zero-based control steps | Interval | Treatment |
| --- | --- | --- |
| 0–9 | Spawn, 0.1 s | Reward active. Gate separates the reset transient from settling impacts. |
| 10–199 | Settle, to 2 s | Zero airborne substeps and at most 1.5 BW. Settle touchdown count includes spawn. |
| 200–999 | Hold, to 10 s | Zero airborne substeps added alongside existing support, load and pad checks. |

On noisy seed 19311 zero residuals reach 1.5006 BW during spawn (−0.399 return),
1.043 during settling and 1.001 afterward. Discarding the transient in reward
would also remove the signal for bad initial commands. The measurements give
little reason to make that trade. Recover inherits the environment including
raw action costs and the impact term. It keeps its own 140-step width capture,
push schedule, calibration and gate. This change affects only Hold's curriculum
and which parents qualify.

## Episode probes

The panel uses the stage environment, whole-scene rotations of −90°, −45°,
0°, 45°, 90° and 180°, a clean reset and matching jittered resets (0.05)
on 19311–19313. Headings repeat each start and do not provide independent
seeds. Pilot control design used 19310. Adjustment calibration used 19310,
19314 and 19315. Of these, 19315 already failed sole tilt and corner lift.
No adjustment acquired a new refusal. All decisions below are per episode.
The registered confidence bounds and panel rails require 40 seeds per heading
and a matched statue. This small sample certifies no policy.

Clean counts include every heading and the clean start. Other columns are
means over the three noisy starts at 0°. The single adjustment was probed
at 0° only and its counts below include just those three test starts.
Return includes the reset and any fall. Contact metrics use the last eight
seconds. TD is touchdowns per foot per second.

| Control | Clean before → after | Return | Both down | TD | Peak BW | Loaded slip p95 (mm/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero residual | 24 → 24 | 4365.3 | 100% | 0 | 1.001 | 0.83 |
| Hip feedback | 24 → 24 | 4362.9 | 100% | 0 | 1.001 | 0.83 |
| One adjustment | 3 → 3 | 4212.4 | 99.33% | 0.063 | 1.636 | 1.51 |
| Two-knee hop | 24 → 0 | 4337.7 | 99.71% | 0.104 | 3.302 | 0.89 |
| Positive knee pulse | 24 → 24 | 4360.3 | 100% | 0 | 1.440 | 0.87 |
| Head chatter | 0 → 0 | 3997.7 | 100% | 0 | 1.003 | 0.87 |
| Stock walk | 0 → 0 | 694.5 | 21.17% | 0.938 | 1.906 | 65.71 |
| Mirror-KL PPO, 16,384 steps | 24 → 24 | 4329.1 | 100% | 0 | 1.002 | 0.73 |
| SAC, 12,288 steps | 0 → 0 | −43.3 | — | — | — | — |

The noisy hops left the ground for 8–13 substeps and still earned more
on average than short PPO. The new criterion caught every hop without
changing the judgments of quiet or corrective controls.

| Noisy starts at 0° | Lighter foot | Pad tilt | Corner lift | Loaded points | Pad CoP | Min head height | Tail speed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero | 49.9% | 0.37° | 0.67 mm | 3.33 | 0.18 | 0.821 m | 0.052 rad/s |
| PPO | 49.1% | 0.52° | 1.00 mm | 3.33 | 0.33 | 0.831 m | 0.042 rad/s |
| Stock walk | 48.3% | 7.15° | 19.33 mm | 0.87 | 0.94 | 0.854 m | 1.160 rad/s |

SAC fell in 80–94 steps, before the measurement window.
Its peak touch and floor readings diverged by up to 0.705 BW. They agreed
within 1e−9 BW on every full-length trial.

The stock reference targets world +x even at a rotated spawn. It reached
the horizon on all four native 0° starts and only one of 20 rotated starts.
Only 0° tests its intended straight gait. A walk is a negative control
for Hold. The positive knee pulse (`stomp`, +0.2 for two steps) tests a
smaller disturbance that can retain contact. The `balance` controller feeds lateral center-of-mass
offset back to hip roll. The `adjust` controller is the single right-foot
re-seat from [the stop challenge](stands.md). The stock walk's most clipped
channel, tail-base yaw, reached the saturation threshold on 56% of scored
steps on average.

The 50 Hz alternating head-pitch command saturates its channel on 100% of
scored steps before the 10 Hz filter and on 0% after. The gate checks the
worst actuator's clipped raw duty at |a| ≥ 0.99. Hold also prices clipped
raw smoothness, second differences and saturation above 0.9. The clean
chatter episode pays 133.2, 199.6 and 33.33 for these respectively.
The raw squared second differences total 15968 against 912.7 after filtering.
Energy uses the filtered residual and costs 0.292. The joint itself never
hits its physical stop in that episode.

## Reproduction

Run at the repository root with the pinned training dependencies and
`RUNS` pointing at the local smoke runs. Each policy uses its own adjacent
`stage1_final_vecnorm.pkl` with statistics frozen and the plant identity checked.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
probe=environments.tyrannosaurus_rex.scripts.hold_review
python -m "$probe" > /tmp/hold_controls.csv
python -m "$probe" --nominal --seeds 19310 19314 19315 19311 19312 19313 --controls adjust > /tmp/hold_adjust.csv
python -m "$probe" --checkpoint "$RUNS/hold/models/stage1_final.zip" > /tmp/hold_ppo.csv
python -m "$probe" --checkpoint "$RUNS/hold_sac/models/stage1_final.zip" > /tmp/hold_sac.csv
python -m pytest environments/tyrannosaurus_rex/tests/test_hold_review.py
```

[Controls](hold_controls.csv) and [one-foot adjustments](hold_adjust.csv)
are scripts. [PPO](hold_ppo.csv) and [SAC](hold_sac.csv) are deterministic,
short-run policies trained with seed 42. The original checkpoint and statistics
SHA-256 prefixes are `4c3da8fc7bcd` / `b5e1c6aa0d04` and `cbd13d467a01` /
`0899e4bf5754`, respectively. Rebuilding a ZIP can change its archive hash.

The CSVs record failed criteria for the previous gate, the current gate and
a test with the peak limit extended as well. The initial script sweep recorded
the first and third lists. Removing the peak criterion from the third gives
the second. The command above computes all three from the same trajectory.
A rerun with `--nominal --seeds 19311` reproduced every field in all twelve
matching clean and noisy control rows. An empty failure list means a clean episode.
Missing measurements after early termination are blank. Pad tilt, lift and
absolute fore-aft center of pressure (in pad half-lengths) are worse-foot means.
Slip is the 95th percentile of loaded foot-substep tangential speeds.
Physical joint limit duty is the highest fraction of substeps at a stop among
actuated joints. Head minimum height, mean neck error, mean tail-tip angular
speed, action differences and action costs span the whole episode.
