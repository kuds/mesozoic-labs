# Can the T. rex stand when commanded to stop?

On r12, the original Locomote classifier accepted all eight examples each of creep,
march and intermittent stepping in calibration. Every example survived 10 s,
settled at the start and stayed inside the stop tolerances for more than 76%
of the measured time. The original 60% tolerance requirement admits repeated
steps. The new gate rejects all 24 and accepts all 32 calibration controls
intended to stand.

## Paired challenge

Run from the checkout with the pinned dependencies. [Per-episode evidence](stands.csv)
includes both decisions and every failing reason key.

```bash
python -m environments.tyrannosaurus_rex.scripts.stand_challenge > /tmp/stands.csv
pytest environments/tyrannosaurus_rex/tests/test_stand_challenge.py
```

These are scripted challenges of the real `classify_stand_episode`, outside the
official command panel. `reduce_command_episode` and `episode_locomotion_metrics`
consume the environment's step outcomes and substep floor records. Both decisions
use the same trajectory. The original decision omits only the three optional
stand criteria. The first second is excluded from the hold fraction and gait
metrics. The stop must also settle and the animal must survive. A separate
run before configuring the criteria reproduced all 48 original calibration
rows exactly at CSV precision (all scripts except the paired adjustment).

Scripts were developed on 60002, with hip feedback checked on 60002, 60005 and
60025. Calibration and test each use the first eight natural stop draws from
60101 and 61101 respectively, at the stage's 0.05 reset noise. The same first
test start is also turned through the other five Hold headings. The requested
heading is masked throughout a stop. These rotations are repeat checks of a
single start, excluded from the independent test count. The clean check uses
the first natural stop from 62101 with no reset jitter.

- Positive controls are zero residuals, feedback that rolls both hips toward
  the measured lateral center of mass, one right-foot adjustment and a pair of
  right then left adjustments. The last two explicitly test room for a brief
  re-seat. The pair was added as a boundary check after choosing the limits.
- Negative controls alternate flexion of the hip, knee and ankle beginning
  at 3 s. Creep uses 16 short pulses 400 ms apart, march uses 12 lifts 500 ms
  apart and intermittent uses four lifts 1.8 s apart. The first adjustment
  and all march and intermittent lifts use the same 180 ms pulse. These are
  action requests. The measured number of touchdowns comes from floor contact.

## Calibration at the native heading

| Script | Net displacement (m) | Both feet down | Touchdowns per foot per s |
| --- | ---: | ---: | ---: |
| Zero | 0.001–0.024 | 1.000 | 0 |
| Hip feedback | 0.004–0.022 | 1.000 | 0 |
| One adjustment | 0.008–0.031 | 0.992–0.994 | 0.056 |
| Paired adjustment | 0.004–0.030 | 0.982–0.990 | 0.111 |
| Creep | 0.118–0.144 | 0.968–0.976 | 0–0.111 |
| March | 0.039–0.058 | 0.901–0.912 | 0.611–0.667 |
| Intermittent | 0.016–0.039 | 0.974–0.983 | 0.222 |

Use this animal's Hold displacement cap of **0.10 m** and bilateral floor of
**0.98**. The paired adjustment clears this floor by as little as two
control steps. Creep and marching miss it on every calibration seed.
Net displacement is the Euclidean root offset from 1 to 10 s, so a
march can almost return to the origin. Support allows 180 ms without both feet
down. A limb must carry more than 0.1 N for at least half the step's substeps.
The gait code debounces touchdowns for 20 ms, so a creep can have zero counted
landings. The three metrics expose different failures.

On seed 60160 four spaced lifts moved just 0.0255 m with 98.11% bilateral
support. Hold's 0.25 landings per foot per second would admit four landings in
the nine scored seconds. Use **0.125** here, between two and three events
over 18 foot-seconds. This allows a re-seat of both feet and rejects the
four-step control. Only the stop decision changes. The cruise criteria and family
counts stay fixed. With five stand episodes, three successes still suffice if
there are no falls.

## Results with limits fixed

| Starts | False passes before → after | False rejections before → after |
| --- | ---: | ---: |
| Calibration, 8 noisy seeds | 24/24 → 0/24 | 0/32 → 0/32 |
| Fresh test, 8 noisy seeds | 24/24 → 0/24 | 0/32 → 0/32 |
| Clean, seed 62107 | 3/3 → 0/3 | 0/4 → 0/4 |
| Five more rotations of test seed 61106 | 15/15 → 0/15 | 0/20 → 0/20 |

All 154 episodes reached the horizon. The six headings of 61106 gave the same
decisions and returns at CSV precision. On fresh starts creep displaced the
root 0.125–0.148 m, march kept both feet down for 90.0–91.4% of the window
and intermittent registered 0.167–0.222 landings per foot per second. Only
the touchdown rate rejected intermittent on 61113, 61127 and 61160. All
creeps missed **both** displacement and support, so the added value of those
two limits in isolation remains uncertain.

These counts describe seven scripts on a small number of paired starts.
A learned correction could take longer or need three steps. Inspect such
rejections on new seeds before generalizing to trained policies. A shuffle
that returns near the start without losing floor contact could still pass.
