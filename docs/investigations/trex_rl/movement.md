# T. rex Locomote reward and transitions

Run from the checkout with the pinned dependencies. Set `RUNS` to the
local smoke run directory for the checkpoint command.

```bash
python -m environments.tyrannosaurus_rex.scripts.movement_review > /tmp/movement.csv
python -m environments.tyrannosaurus_rex.scripts.movement_review --later-restart > /tmp/movement-late.csv
python -m environments.tyrannosaurus_rex.scripts.movement_review \
  --checkpoint "$RUNS/stock_42/models/stage2_final.zip" > /tmp/movement-ppo.csv
pytest environments/tyrannosaurus_rex/tests/test_movement_review.py
```

[Movement and transitions](movement.csv) use clean seed 91011 and noisy 91012–14.
[Later restarts](movement-late.csv) use clean 91021 and noisy 91022–24.
Clean starts repeat the same pose. The reset noise is 0.05 otherwise.
Development used 91001–08. These are physical action scripts on the 100 Hz
plant. The learned policy has its own panel below. All transitions are
diagnostics outside the registered single-command certification.

## Standing versus moving under a cruise request

`zero` sends zero residuals. `reference` is the stock world +x reference, 0.66 m
per 1.04 s stride. `scaled` changes just its stride to request × period,
retaining the original crouch, swing height and toe-off. It tests how
far a single gait can stretch. Rows sample both ends at 0, 1M and 2M ramp
steps, the final midpoint and the nominal reference speed.

Each entry is mean episode return divided by the full 1000-step budget,
including terminal charges. Arrows compare stock → 25% progress on the
same motion. Parentheses count falls among the four scaled starts.
Offsets pool ±0.26 rad on the same starts.
The straight script cannot steer.

| m/s | Zero | Walk | Scaled | Offset zero | Offset walk |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.13125 | 2.157 → 1.827 | 1.124 → 1.045 | 2.386 → 2.342 (0) | 0.838 → 0.832 | 0.745 → 0.749 |
| 0.2625 | 1.380 → 1.239 | 1.176 → 1.101 | 2.570 → 2.531 (1) | 0.816 → 0.814 | 0.748 → 0.758 |
| 0.328125 | 1.109 → 1.035 | 1.318 → 1.239 | 2.219 → 2.200 (4) | 0.808 → 0.807 | 0.753 → 0.768 |
| 0.525 | 0.819 → 0.816 | 2.188 → 2.209 | 2.165 → 2.174 (4) | 0.799 → 0.800 | 0.779 → 0.911 |
| 0.635 | 0.801 → 0.802 | 2.430 → 2.464 | 2.432 → 2.465 (0) | 0.798 → 0.799 | 0.788 → 0.949 |
| 0.65625 | 0.800 → 0.801 | 2.413 → 2.448 | 2.423 → 2.459 (0) | 0.798 → 0.799 | 0.788 → 0.952 |
| 0.7875 | 0.798 → 0.800 | 1.897 → 1.990 | 0.756 → 0.802 (4) | 0.798 → 0.799 | 0.775 → 0.919 |
| 1.05 | 0.798 → 0.799 | 0.845 → 1.105 | 0.239 → 0.284 (4) | 0.798 → 0.799 | 0.739 → 0.853 |

The two fixed controls are independent of the command. They run against
0.635 m/s through the normal step path. For other moving requests the
script recomputes the command at every pre-step heading, then the shared
112-sample tracking window using measured post-step velocities and yaw rates.
All other direction-dependent reward weights are zero. A regression repeats
the first 240 steps at +0.26 rad, 1.05 m/s directly for both rewards
and matches each step within 1e-12. The scaled and adverse controls run at their own commands.

**Initiation.** On noisy pilot 91001 at 1.05 m/s, the first
two seconds of the stock walk earned 0.755 per step versus 0.795
standing still. At +0.26 rad its whole-episode mean was 0.739
versus 0.798 standing. A fixed +x walk misses the turn as well as the speed. At the
0.3 rad/s yaw cap, zero realized yaw multiplies the Gaussian by exp(−4).

The trial devotes 25% of the same 2.5 budget to the fraction of planar
command error eliminated relative to rest, clipped below at zero and
discounted for yaw error with width 0.3 rad/s. It leaves stop reward
intact. This is an opt-in probe of the weak speed gradient.

- At 0.635 m/s straight the stock gait reaches 0.999 of commanded speed
  and spends 92.8% of the post-2 s window in tolerance. Acquisition
  at 2.50–2.53 s misses the 2.12 s straight settle allowance.
- At 1.05 m/s straight the first 2 s improve 0.753 → 0.771, still below
  zero at 0.795 → 0.796. The trial reverses the offset ordering at
  full speed, but the +x script still spends 0% in tolerance at
  0.635 m/s with offset. Paying more for an uncorrected heading is a real risk.
- At 0.13125 m/s the zero action lies inside the 0.2 m/s tolerance, while
  the stock walk overshoots by a factor of 4.83 and earns less under both
  rewards. The stride-scaled walk shows why the requested speed matters.
  Keep the gate at the final range. Simple stride scaling is unreliable
  at the top of that range.

## Physical failure probes

At 0.635 m/s, `reverse` uses a −0.30 m stride and no toe-off. Starting
at 3 s, `slide` scrubs the planted targets ±7 cm in the forward axis at
5 Hz, and `hop` adds synchronized 5 Hz pulses of amplitude 0.4 to the
two knee residuals, clipping to ±1. No friction or gravity change is involved.

The reverse script reaches a mean signed speed ratio of -0.44
with less than 0.001 tracking credit per step after 2 s.
The table averages each trajectory from the onset of the perturbation
to its end, including the tracking window's memory of the preceding walk.

| Control | Tracking | Slip (m/s) | Flight | Peak BW | Falls |
| --- | ---: | ---: | ---: | ---: | ---: |
| reference | 2.26 → 2.28 | 0.032 | 0.0% | 1.90 | 0/4 |
| slide | 1.65 → 1.75 | 0.098 | 1.0% | 3.51 | 4/4 |
| hop | 1.64 → 1.74 | 0.217 | 18.0% | 5.70 | 4/4 |

Both rewards pay for forward travel during serious contact faults.
Even counting all steps between 1 and 3 s as grounded, each hop exceeds
the 5% flight cap (at least 5.9–7.9% over the gait window). Survival
checks also matter. Tracking alone cannot distinguish a skid from a
good step. Applying Hold's 1.4 BW impact cost would charge a normal walk.

## One continuous walk, brake, stand and restart

All controls receive 0.635 m/s, then zero at 4.22 s after three strides,
then 0.635 m/s again at 6.40 s. `set_direction` changes the command without
resetting physics or tracking history. A stop reads instantaneous errors.
`brake` shortens the next landings over 0.85 stride, settles in double
support and restarts from the loaded crouch. `release` simply drops to
zero action. All timing is scripted.

On noisy 91012, speed settled but yaw still exceeded 0.15 rad/s
in magnitude at stop step 124. Only 94 consecutive samples then qualified.
A second test restarts 0.20 s later on fresh starts, keeping the same
1 s dwell requirement and 10 s horizon. The command window spans
events, so a brief restart reading in tolerance can precede actual motion.

On the **6.40 s** schedule the braked script held a full second
on 3/4 starts. Mean settled drift was 2.18 cm,
bilateral duty 99.4%, and mean restart ratio 0.989.

### Later restart and the shared deadlines

With a **6.60 s** restart the braked script survived all four starts and
eventually held each request in tolerance for a second. **0/4 sequences
met the shared response criteria.** The [deadline replay](movement-deadlines.json)
runs those same actions and starts through `walk_stop_walk.run`.

```bash
python -m environments.tyrannosaurus_rex.scripts.movement_review --deadlines > /tmp/movement-deadlines.json
```

| Phase | Time allowed (s) | First sustained dwell began (s) | Tracking after 1 s |
| --- | ---: | ---: | ---: |
| Walk | 2.12 | 2.50–2.52 | 52.8–53.4% |
| Stop | 1.00 | 1.10–1.18 | 91.3–94.2% |
| Restart | 1.008–1.016 | 2.24–2.25 | 47.9–48.3% |

All three responses were late. The shared diagnostic measures dwell from
the start of the first accepted step. The CSV records the end of that
step, 0.01 s later. The tracking window is already full at restart, so
the initial 1.12 s allowance for filling it applies only to the first walk.
Each stop also had one right touchdown in the 1.38 s after settling,
0.362 per foot per second against the 0.125 limit. Applying the same
rate cap to this short interval allows no landing.

Settled stop travel was 1.86–2.14 cm with bilateral support on 98.55–100%
of steps. The CSV's moving windows start after 2 s. Mean speed ratios
were 0.980 and 0.977, with zero measured flight. Continuous walking
moved 90.4 cm during the settled stop and never acquired it. Zero action
held the stop but missed both walks. Abrupt release caused head contact
in 4/4 after 1.03 s.

## Short learned PPO

[Policy transitions](movement-ppo.csv) repeat the 6.40 s schedule on
91011–14 with the 8,192-step Locomote `stock_42` final PPO checkpoint.
The loader checks plant and task identity and freezes its own adjacent
VecNormalize sidecar. SHA-256 prefixes of this run's model and statistics
were `3a7a20d46e7f` and `1d9df4f44bde`. The deterministic actor receives
the updated normalized observation at each switch.
It survived and held the stop in all four episodes, with mean settled
drift 2.78 mm. Both feet stayed down throughout the measured windows.
It never acquired either moving request. Mean start and restart ratios
were 0.0018 and -0.0002. The trial column revalues this same
trajectory. Only the stock model acted.

## Reading the CSVs

`return_*` sums an episode or event. `initial_*` averages the first
2 s moving or 1 s stopped. The remaining means and peaks start after
that delay, except `after_3s` which covers the whole perturbation from
3 s onward. `tracking` is the base tracking term (maximum 2.5).
`acquire_s` is the first sample of a continuous 1 s in tolerance,
relative to the event, blank if absent. `speed_ratio` uses mean velocity
along the requested heading. `displacement_m` is planar net root travel.
`bilateral` and `flight` use the floor recorder's down mask. `slip_mps`
averages loaded limb substeps, weighting contact velocities by normal
force within each limb. `peak_bw` is the largest total floor reaction
in body weights. Blank late metrics mean the event ended before the
measurement window, and a fall ends the episode.
