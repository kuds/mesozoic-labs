# Hold and Locomote across three anatomical models

The three models use the same command and evaluation code. Their stride times, support
patterns and landing forces differ. Compare runs using the thresholds in each animal's
recipe and the task and gate identities saved with that run.

## Locomote

Each episode requests either a cruise or a stop. The final speed range ramps up from
one quarter of the values below over two million training steps. Cruise tracking uses a
trailing average. Stop tracking uses instantaneous speed and yaw rate.

| Anatomy and evidence | Cruise range (m/s) | Averaging window | Episode | Maximum net travel at rest | Minimum bilateral support | Maximum touchdowns per foot per second |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Velociraptor](../../environments/velociraptor_mongoliensis/README.md#testing-changes-to-hold-and-locomote) | 1.05–2.10 | 0.70 s | 10 s | 10 cm | 98% | 0.25 |
| [Allosaurus](ALLOSAURUS_HOLD_LOCOMOTE.md) | 0.175–0.35 | 1.31 s | 30 s | 8 cm | 97% | 0.07 |
| [T. rex](../investigations/trex_rl/README.md) | 0.525–1.05 | 1.12 s | 10 s | 10 cm | 98% | 0.125 |

> **Status note (2026-12-22):** the T. rex row describes physics r12. Physics r13 (decision D-D85) scales its speeds
> and lengths with the shorter legs: cruise 0.445–0.89 m/s, a 0.92 s window and at most 7 cm of net travel at rest.
> The other columns are unchanged.

> **Status note (2026-12-23):** the Velociraptor row describes physics r6. Physics r7 (decision D-D86) scales its
> speeds and lengths with the shorter legs: cruise 0.94–1.88 m/s, a 0.63 s window and at most 8 cm of net travel at
> rest. The other columns are unchanged.

The last three columns apply to each stop episode after its first second. A missing
measurement fails the corresponding check. Net travel catches creeping. Support and
touchdowns catch marching in place, where net travel can be small. Some shuffling can
still pass, as the Allosaurus four-step control shows.

The official walk panel uses at least 20 cruises and five stops. Judge moving requests
by acquisition time, survival, speed along the requested heading, tracking and gait.
At low speeds an unmoving policy can be inside the velocity tolerance. The separate
walk–stop–restart diagnostic checks whether the animal can change behavior within one
episode. Its results do not count toward certification.

## Hold and checkpoint compatibility

| Model | What changed | Consequence for existing runs |
| --- | --- | --- |
| Velociraptor | Hold and stopped Locomote charge impacts above 2 body weights on steps 10–99. The threshold stays at 3 outside that window. | Both task identities changed. Start fresh for the new tasks. Locomote also has a new stop gate. |
| Allosaurus | Hold requires distinct evaluation panels and consistent duty measurements. Its original criteria can still admit a walking controller. | Only the Locomote gate identity changed. Check physical stillness before using a Hold parent. |
| T. rex | Hold rejects any physics substep with both feet airborne after the 200-step settling period. | Hold and Locomote gate identities changed. The Recover task and gate are unchanged. |

Keep checkpoint pairs with their original normalization statistics. A passing result
under an earlier gate applies to that gate. Use fresh evaluations for new criteria.
The model physics and policy interfaces are unchanged for all three animals.

> **Status note (2026-12-24):** the last sentence is about the changes in the table above. Since then all three animals
> have new physics and a new policy interface: the Allosaurus is on physics r3 (`configs/plant_versions.toml` note 28),
> the T. rex on physics r13 (decision D-D85) and the Velociraptor on physics r7 (decision D-D86). A checkpoint trained
> on an earlier physics or policy interface is refused, so start each Hold fresh.

## Interpreting experiments

The default moving reward retains the full Gaussian tracking term. The optional
`tracking_progress_fraction` reallocates part of its 2.5-point budget. Velociraptor
and Allosaurus average signed velocity along the requested heading from the start of
each event, up to their tracking window. T. rex uses planar velocity error and yaw
error on its ordinary tracking window. All three preserve the stop reward.

The short pilots did not demonstrate a learned walking advantage. Compare one change
at a time with a certified Hold parent, matched training seeds, the same budget and a
common evaluation reward. Keep selection, exploration and certification draws separate.
Check the [per-family diagnostics](../TRAINING_ARTIFACT_PRESENTATION.md) before
interpreting pooled reward. The cruise warnings are advisory.

### Velociraptor check after command restoration

We repeated the [paired PPO experiment](../../environments/velociraptor_mongoliensis/README.md#testing-changes-to-hold-and-locomote)
on `1dc4d76` after integrating the command normalization changes. Seeds 61 and 62
each produced a 4,096-step Hold parent. Each pair of 16,384-step Locomote runs
shared its parent's weights and normalization statistics. Both variants were scored
on the baseline reward with the same requests starting at seed 18042.

| Score across both training seeds | Default | 10% directional progress |
| --- | ---: | ---: |
| Successful stops, repeated draws counted once per policy | 4/4 | 4/4 |
| Successful cruises at the start of the ramp | 0/8 | 0/8 |
| Successful cruises at the final speed range | 0/8 | 0/8 |
| Cruises reaching the horizon | 16/16 | 16/16 |

Every cruise finished with zero post-settling touchdowns. The policies stayed upright
without initiating a walk. These runs used uncertified parents and covered less than
1% of the speed ramp. The [Allosaurus trials](ALLOSAURUS_HOLD_LOCOMOTE.md#paired-reward-experiment)
and [T. rex trials](../investigations/trex_rl/training.md) used different budgets
and controls. Interpret each comparison within its own experiment.
