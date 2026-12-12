# Allosaurus fragilis · Hold and Locomote

**No learned checkpoint qualified.** A scripted walker passed one Hold panel while moving 2.89 m. A scripted walker matching its cruise command passed the speed, tracking and gait criteria on every trial, yet missed the initial acquisition deadline on every trial. These measure different failures. Neither warrants relaxing a bar.

## Priorities

1. **Verify that Hold means standing.** The active v1 rule can admit sustained walking and gives light touch credit. Keep reporting its result faithfully. For the next gate version, independently calibrate maximum excursion from spawn, per-foot load share over time and floor contact, including deliberate corrections. The experimental bilateral term below reduces the walking payoff. It cannot establish stillness.
2. **Prevent false passes in Locomote.** This patch enables three existing post-settle stand criteria for this animal. It also stops a course crossing from hiding a later fall in episode summaries. Four small steps still pass. The changes preserve the cruise gate, deadline, existing reward and course event.
3. **Make the learning signals observable.** Fix command values actually consumed during training, recover missing policy probes, reconcile raw rewards and count distinct Hold panels. Continue watching the separate cruise curves even when pooled returns look good.
4. **Test initiation and symmetry before paying for long runs.** Directional credit, conditioning the alive bonus on both feet and mirror PPO are optional experiments. The short pilots give no basis for a default reward or optimizer change. Prioritize a viable Hold parent before judging transfer.

## Provenance and scope

The workspace started empty. The clean public checkout of `kuds/mesozoic-labs` had main at `64e46dacae8177a3cf6a50976501a3d6cfef1b2b`. This patch starts at **`b8622e20ab5bb0f5b81fda48b3f415c2e9201140`**, the tip of `codex/velociraptor-hold-locomote-rl`, on the local branch `allosaurus-hold-locomote`. The four additional commits raise the Gymnasium floor, fix telemetry and seed separation, supply optional stand and progress criteria and provide matched diagnostics. The starting Allosaurus files agree with main. The older anatomical reviews also illustrate why recalibration follows changes in scale. No compatible Allosaurus checkpoint with a normalizer was in the checkout. Existing evidence and reference controllers were left intact.

The anatomical XML, physics, policy interface and visuals remain at revision 2. Python 3.12.14, MuJoCo 3.10.0, NumPy 2.3.5, Gymnasium 1.3.0, SB3 2.9.0 and CPU PyTorch 2.15.0 were used. The accompanying local evidence directory contains raw logs, scripts, checkpoint pairs and focused reproduction notes by topic. Paths below are relative to that directory.

| Identity | Before | Active default |
|---|---|---|
| Physics / policy interface SHA-256 prefixes | 215afef4 / 95071064 | unchanged |
| Hold / Locomote task | 443c96fb / 19eedad5 | unchanged |
| Hold / Locomote gate | 52585349 / 21c9a5fd | 52585349 / 5dad6f7b |

See `baseline.json`, `history/identity.tsv` and `checks/digest.diff`. The new stand bars change only the Locomote gate and the two algorithm-specific saved stage views in the generated snapshot. Judge existing evidence against its own gate. The live progress experiment has task prefix `e99c1756`. Optional rewards are omitted from the default task and included when enabled.

## Which biped features transfer?

Share the implementation of reflection checks, bilateral load diagnostics, actuator clipping and exploration probes, warm-start invariants, component sums, fall precedence, family scores and seed separation. Share the walk–stop–walk recorder and use a local controller for each animal. Run a strong stand, a walking Hold, a bad stand and a deliberately bad gait alongside learned evaluations. Report settling separately. Keep per-model controllers, sensor maps, support forces, deadlines, natural flight, speed ranges, stance limits and PPO settings local.

| Biped in this checkout | kg | motors | cruise m/s | window s | Hold gate | Mirror |
|---|---:|---:|---:|---:|---|---|
| Velociraptor | 15 | 17 | 2.10 | 0.70 | heading v1 | paired simulation passed |
| Tyrannosaurus | 85.52 | 15 | 1.05 | 1.12 | heading v1 | map and Hold PPO enabled |
| Allosaurus | 1,482.2 | 10 | 0.35 | 1.31 | v1 | new map, trial only |
| Compsognathus anatomical | 1 | 14 | 0.08 | 1.22 | heading v1 | paired simulation passed |
| Compsognathus robot | 1.5856 | 12 | 0.04 | 1.50 | v1 | refused by physical symmetry check |

These are simulated models. The heading gates can use richer load and geometry criteria. Log peak force in body weights, weaker-foot impulse share, drift relative to foot size, and changes in raw and applied commands across all bipeds. T. rex also prices action jerk and saturation. A torque residual and a filtered servo target can produce different forces at the same numeric jerk. Measure the motor response before setting a penalty. Velociraptor tolerates running flight and uses 0.10 m, 98% and 0.25 landings/foot/s for stands. Allosaurus has a walk flight cap and much slower steps. T. rex uses position servos, filtering, a different observation and a Hold mirror loss with coefficient 0.3 and sigma floor 0.01. An asymmetric robot ankle and hip chain invalidates the reflection assumption even with two legs.

The shared test now derives the map and compares 30 paired noisy Hold, stand and opposite-turn steps on each symmetric biped. The separate Locomote sweep in `checks/bipeds.log` saw identical float32 observations, reward errors under 4e−14 and swapped load errors below 2e−10 N. Maps bind to both plant hashes. Allosaurus swaps five motors per leg and negates hip rolls, both passive tail yaw states, lateral and yaw commands. Foot channels swap. Mirror raw observations before normalizing. For a different compatible plant derive and test its own map before enabling PPO. SAC has no mirror-KL implementation here.

## Control and reward audit

Reset uses the home keyframe, jitters hinge positions and velocities at scale 0.005 and settles root height against the floor. The root starts at the spawn orientation. A 41-value heading-free observation contains 12 positions, 12 velocities, gravity, gyro, heading-frame velocity and accelerometer triples, two last-substep touches and three command components. The 10 residuals clip at ±1. Each sign scales by the available torque span from home toward that bound. Zero requests home torque. No action low-pass or delay is enabled. Each action lasts five 2 ms substeps. Nonfinite state, pelvis height outside 1.25–2.35 m, tilt above 0.65 rad or a non-foot floor strike ends the episode. A timeout alone costs zero.

| Per-step coefficient or upper bound | Hold | Locomote stop | Cruise |
|---|---:|---:|---:|
| Alive, any supported foot | 1 | 1 | 1 |
| Posture, same support test | 1 | 1 | 1 |
| Forward velocity | 0 | 0 | 0 |
| Horizontal drift per m | −0.4 | −0.4 | 0 |
| Mean squared residual | −0.03 | −0.03 | −0.03 |
| Tracking | 0 | 2.5 | 2.5 |
| Failed termination | −50 | −50 | −50 |
| Upper bound / step | 2 | 4.5 | 4.5 |
| Steps / return upper bound | 1,000 / 2,000 | 3,000 / 13,500 | 3,000 / 13,500 |

Posture is exp of the negative sum of squared tilt/0.30 rad and squared relative height error/0.18 around 1.8995 m. Support requires either foot's minimum over five substeps to exceed 4% of 14,540 N. The zero-command block swaps in Hold drift at the event anchor. No gait or completion bonus applies. Tracking is 2.5 times exp of the negative sum of squared planar velocity error/0.08333 m/s and squared yaw-rate error/0.15 rad/s. Moving commands use a 131-sample trailing window. Stops use instantaneous tolerances. Commands are normalized by 0.5 m/s forward and lateral, 0.6 rad/s yaw. Heading feedback has gain 1.5, capped at 0.3 rad/s with turn slowdown.

### Reconciliation and monitoring

`accounting/{before,after}/steps.csv` agree byte for byte over 4,102 real steps on seed 42000. Gaps below are raw simulator return less the sum of recorded components, excluding the total itself. The fall term is the residual of a failed terminal step after counting all terms. It should be independently checked against −50. PPO's normalized return and timeout bootstrap are separate quantities.

| Rollout or aggregation | Raw return | Gap before | Gap after |
|---|---:|---:|---:|
| Scripted Hold timeout | 1,994.35 | 0 | 0 |
| Scripted stop timeout | 13,476.55 | 7,494.41 | 0 |
| Zero residual cruise, fall at 102 | 126.00 | −50.00 | <2e−14 |
| Equal-episode mean, stop and cruise | 6,801.28 | −25.00 | <2e−11 |
| Pooled three-episode step mean | 3.80227 | −0.58898 | <1e−12 |

Tracking and failed termination were missing from some summaries. Inactive terms now contribute zero to the appropriate denominator. The pooled Hold and live batch is a stress test. Training ordinarily uses a single stage. Maximum raw step error was 8.9e−16.

On a real 30-draw evaluation plan with **synthetic** performance, four stands at 13,477 kept the pooled score at 68% of peak (3,270 → 2,230) even as cruise return fell 1,700 → 500, tracking 0.8 → 0.1 and horizon fraction 1 → 0. The inherited separate warnings fired at 1.3M after five reference and eight degraded evaluations. They are advisory. A high mean can hide lost locomotion.

## Hold experiments

The reference reads privileged simulator state and applies inverse dynamics through the real motors. Each control used a deterministic clean reset and the same 40 noisy resets at 64000–64039. Learned rows use separately reloaded seed-42 finals with their own frozen normalizers. Raw panels and the independent production evaluator cross-check are in `hold/`.

| Control | Clean steps / return | Noisy mean steps / return | Full length |
|---|---:|---:|---:|
| Zero residual | 122 / 169.98 | 86.9 / 107.85 | 0/40 |
| Constant +1 | 14 / −41.25 | 14.0 / −41.25 | 0/40 |
| Scripted balance | 1,000 / 1,994.83 | 1,000 / 1,994.84 | 40/40 |
| Scripted walk | 1,000 / 1,511.59 | 1,000 / 1,510.65 | 40/40 |
| Scripted right-foot bias | 1,000 / 1,910.17 | 952.7 / 1,800.37 | 34/40 |
| Learned PPO, 4,096 steps | 193 / 242.06 | 197.8 / 232.86 | 0/40 |
| Learned SAC, 4,096 steps | 94 / 27.35 | 97.9 / 28.71 | 0/40 |

**Active hold_quality/v1.** Include all trials and all steps in mean return ≥1,200. At least 95% must reach step 1,000. The length rule includes a termination on the last step. At least 38 of 40 trials must have measurable full-length duty. Exclude the first 200 steps from duty. Both the mean and the one-sided 95% Student-t upper bound must be ≤2%. Duty is rederived at 0.1 N. Either foot suffices. The three surviving scripted groups each had zero mean and bound. A group with no survivors has no bound. The biased group fails the length and sample requirements.

The manager now counts fresh evaluations exactly once. Repeated queries previously converted one passing panel into three. Recorded v1 summaries previously passed with only 37 measured episodes. They now fail, missing counts are unknown and non-finite metrics cannot clear the gate. Training requires three consecutive passing evaluations of at least 40. Scripted balance exercised this with 120 disjoint starts and means 1,994.84 / 1,994.88 / 1,994.85. The manager returned false, false, true. The post-stage check separately judges one ordinary handoff panel. Yaws −90°, −45°, +45° and +90°, both animal-only and whole-scene, are diagnostic. None affects certification. Explicitly marked probes cannot substitute for the ordinary report. An ordinary v1 report still carries its own verdict, so provenance and bundle validation matter.

**Settling and asymmetry.** Balance scored 399.30 then 1,595.54, with 0.45% then 0% single-support steps at the reward threshold. Maximum floor force fell from 1.597 to 1.00002 body weights (BW). Steady drift was at most 17.05 mm. No residual exceeded the 0.99 saturation threshold. Walking scored 391.99 then 1,118.66, with steady single support 40.89%, peak 2.530 then 1.814 BW and worst motor saturation 2.5% then 0.125%. The clean biased stand paid both positive terms on 696 of 800 steady steps with only one foot above 4% BW. Biased survivors loaded right digit IV with 93.21% of steady impulse, spent 49.95% in single support and collected 1.999994 combined points on those steps. The lighter foot could still touch.

**Contact audit.** A single metatarsophalangeal hinge per foot moves digits II–IV together. One touch site spans those three pads and the cushion under the joints. On 92,895 substeps, summing direct MuJoCo floor contacts on those geoms matched both touch channels to 2.91e−11 N with zero threshold disagreements. Metatarsus strikes during falls are separate impacts. On the XML-home motion audit over seconds 2–10, the following shares sum the two sides.

| Script | Cushion | II | III | IV | Loaded slip m/s | Peak BW |
|---|---:|---:|---:|---:|---:|---:|
| Balance | 17.83% | 27.64% | 25.69% | 28.85% | 0.000013 | 1.000 |
| Walk | 21.98% | 25.42% | 15.25% | 37.35% | 0.00851 | 1.292 |

Walking pelvis height was 1.8993–1.9028 m, absolute pitch below 0.052°, roll below 0.198°. Passive tail yaw ranged from −1.67° to +1.70° proximally and −3.58° to +3.35° distally. The very level trunk and outer-digit loading limit realism. These data support measuring contact quality before changing geometry.

### Optional bilateral experiment

A balanced foot averaged about half of BW. Saturating the shared bilateral score at half of that load allows a 3:1 split at rest. On a supported step, multiply alive by `1 − f × (1 − min(1, weakerFoot / (0.25 BW)))`. Leave posture, the upper bound and the default `f = 0` unchanged. Set `support_conditioned_alive_fraction` in Hold, or in the stand block for a separate stop experiment. The constructor rejects charging a cruising leg in swing. Full conditioning uses task `5358b916`.

| Fresh Hold starts 74000–74039 | Survived | Default | Half | Full |
|---|---:|---:|---:|---:|
| Balance | 40 | 1,994.90 | 1,994.49 | 1,994.09 |
| Walk | 39 | 1,477.70 | 1,256.97 | 1,036.24 |
| Right bias | 36 | 1,831.32 | 1,534.76 | 1,238.20 |

`bilateral/ablation.csv` scores the same trajectory three ways. Full conditioning removes an average 0.81 points during balance settling and zero afterward. It moves walking below the return rail. Bias still clears the return rail and fails survival. Voluntary correction costs and freezing remain risks. A separate equal-budget PPO comparison on the ordinary Hold reward scored 230.87 → 270.80 and 163.52 → 67.34 for seeds 42 and 87. Every policy fell on all 40 starts.

## Locomote stand classification

The original rule requires the horizon, a continuous second in tolerance beginning by 1 s and ≥60% in tolerance after 1 s. Stop speed must be ≤0.03333 m/s and absolute yaw rate ≤0.15 rad/s. A passing panel needs ≥60% stand successes and no stand falls. The default change adds all three shared motion limits after the first second. **0.08 m** net rounds down the rear pad's 0.082 m radius. **97%** bilateral floor contact allows 0.87 s of corrections. **0.07 landings per foot per second** allows four over 29 s, twice a single pair of corrections. Contact uses 0.1 N on at least half the substeps with 20 ms touchdown debounce.

After a pilot on 50001 and calibration on three natural stands from 51000, the active classifier judged the same full records as the original on ten fresh natural stand starts from 61000 per case. No falls. The push was 5% BW for 120 ms. See `stand/paired.csv` for the single-criterion replays.

| Challenge | Net mm | Both down | Landings/foot/s | Pass before → after |
|---|---:|---:|---:|---:|
| Push | 3.7 | 100% | 0 | 10 → 10 |
| Two corrective lifts | 4.5 | 99.06% | 0.0345 | 10 → 10 |
| Creep | 124.5 | 98.19% | 0.0690 | 10 → 0 |
| Intermittent | 4.7 | 97.18% | 0.1034 | 10 → 0 |
| March | 8.9 | 95.32% | 0.1724 | 10 → 0 |
| Four smaller steps | 64.4 | 98.12% | 0.0690 | 10 → 10 |

False passes fell from **40/40 to 10/40** counting deliberate small steps as adverse. Both versions rejected 0/20 legitimate corrections. Each challenge has ten independent starts paired across controls. Even 0/10 errors permits 30.85% at the upper end of an exact two-sided 95% interval. Real marching tripped two bars. Isolating bilateral duty alone required a controlled replay. Four small steps and out-and-back motion remain risks. Do not fit another threshold to these test seeds.

## Walk gate and transients

The unmodified `command_tracking/v1` panel draws 20 cruises and five stands. The privileged reference switches between balance and a fixed straight gait at reset. It cannot steer. The matched stream pins 0.345 m/s and zero offset, changing random-number consumption. All comparisons of gate versions use the same saved episodes within each stream. See `walk/{configured,matched,zero}.json`. The stand tightening left these counts unchanged.

| Script and requests | Survive (95% LCB) | Pass (LCB) | Stands | Tracking | Speed ratio | Crossings |
|---|---:|---:|---:|---:|---:|---:|
| Reference, configured | 19/20 (0.7839) | 0 (0) | 5/5 | 0.2130 | 1.3750 | 19 |
| Reference, matched | 20/20 (0.8609) | 0 (0) | 5/5 | 0.9582 | 1.0017 | 20 |
| Zero, configured | 0/20 (0) | 0 (0) | 0/5 | unavailable | unavailable | 0 |

Survival and success require one-sided exact binomial lower bounds ≥0.80 and ≥0.60, respectively. At 20 cruises this requires all 20 to survive and at least 17 successes. Each success needs acquisition, ≥60% tracking after settling, speed ratio ≥0.50 and a walking gait. Only four configured cruises cleared tracking. Nineteen supplied post-settle means. Seed 3063 fell at 1.56 s after saturation began at 0.11 s. Straight matching produced the same noisy trajectory through the fall, while removing noise survived a five-second probe. Zero residuals lost all 25 episodes, ten to falls and fifteen to body contact.

| Cruise means | Alternation | Lead swaps/stride | Simultaneous | Hop flight | Flight | Foot collision | Phantom |
|---|---:|---:|---:|---:|---:|---:|---:|
| Required | ≥0.75 | ≥1 | ≤0.15 | ≤0.15 | ≤0.05 | ≤0.02 | ≤0.05 |
| Configured, all 20 | 0.9308 | 1.8018 | 0.0125 | 0.00536 | 0.00625 | 0 | 0 |
| Configured, 19 survivors | 0.9798 | 1.8920 | 0 | 0 | 0 | 0 | 0 |
| Matched, all 20 | 0.9783 | 1.8893 | 0 | 0 | 0 | 0 | 0 |

**Why heading_settle failed 20/20.** See `walk/startup.png` and its CSV. A continuous second satisfying the entire command must begin by 1 + |initial offset|/0.3 + 1.31 s. Matched heading stayed within 0.02234 rad and mean yaw-rate error within 0.01896 rad/s. At the 2.31 s deadline the velocity vector was still 0.192–0.206 m/s off, against 0.06667 allowed.

- The script previews weight transfer for 1.20 s and accelerates over a 0.8-cycle time constant. Even a centered 1 s stride mean entered the forward band only at 2.645–2.735 s.
- On 3042 the centered 131-sample mean entered at 2.72 s. Causality shifts this by 0.65 s to 3.37 s. Lateral velocity of −0.0506 m/s delayed the vector until 3.46 s. The qualifying dwell began at 3.45–3.48 s across starts.
- In 20 independent paired five-second probes from 850000, advancing only the clock by 1.20 s moved on-time acquisitions from 0 to 16. Fall counts changed from four to two, but the two were new failures. Try an earlier gradual transfer under full horizons. Preserve the deadline and the reference.

**Course.** The supported event at 8 − 0.35 = 7.65 m along the original heading fired exactly once per surviving cruise and kept running. Matched crossings were at 23.62 s. The regression crosses without support, then with support and finally falls. Episode success changes from 1 to 0 while the crossing count stays 1. An ideal 0.175 m/s covers 5.25 m. Finishing takes ≥0.255 m/s on average. Completion remains independent of tracking and cannot replace it.

### Does standing pay?

A stop has probability 15% and lasts the entire 30 s. Otherwise a uniform speed and heading offset up to ±0.26 rad are drawn at reset. The next scheduled switch at 600 s cannot occur. Training scales both speed endpoints from 25% to 100% over 2M steps in 10k updates. In the first band a stationary pelvis at the spawn heading can satisfy instantaneous tracking on about **20.15%** of cruise draws. Speed ≤0.06667 and offset ≤0.10 suffice. The lowest speed clears this tolerance at 350k. Speed ratio and gait still reject standing.

`incentives/overview.md` gives all 108 complete MuJoCo trials, two starts per condition, and both rewards on the same motion. The scaled privileged gait varies stride length. Neither walker steers. Entries are points per step, straight requests, default → experimental.

| Steps | m/s | Balance | Fixed walk | Scaled walk |
|---|---:|---:|---:|---:|
| 0 | 0.04375 | 3.910 → 3.628 | 2.096 → 2.091 | 4.134 → 4.171 |
| 0 | 0.0875 | 2.842 → 2.718 | 2.117 → 2.117 | 4.098 → 4.136 |
| 1M | 0.109375 | 2.455 → 2.388 | 2.117 → 2.118 | 4.066 → 4.105 |
| 1M | 0.21875 | 2.003 → 2.003 | 2.260 → 2.379 | 3.929 → 3.984 |
| 2M | 0.175 | 2.031 → 2.028 | 2.121 → 2.132 | 3.970 → 4.020 |
| 2M | 0.35 | 2.000 → 2.001 | 3.861 → 3.925 | 3.861 → 3.925 |

The weak incentive at 0.04375 and nearly flat Gaussian near zero at 0.35 justified testing the Velociraptor progress term. The optional `tracking_progress_fraction = 0.15` reserves 0.375 of the 2.5 budget on moving requests. Use the mean signed velocity along the requested world heading over up to 131 samples since the latest event. Its quality is `max(0, 1 − abs(mean − target)/target)`. Both stops and the 2.5 ceiling are preserved. At ±0.26 and 0.35 m/s, unsteered walking gained 2.032 → 2.361 despite ignoring yaw.

Fixed-state counterexamples in `incentives/ramp/frozen.json` isolate the reward. At 0.35, initiating at 0.01 m/s raises tracking from near zero to 0.0107 under the trial. Backward and double speed still receive nearly zero. A slide matching the request and a 50% flight hop both retain 2.5 tracking, though flight loses support rewards. An equal lateral slide component gains 0.375 in the trial. Keep gait and slip monitoring separate and keep this reward experimental.

### Walk, brake, stand, restart

The separate diagnostic forces 0.345, zero and 0.345 m/s at 0, 6.15 and 10.15 s without a reset. Five fresh starts at 57241–57245 followed a pilot timing scan. Numbers are first one-second dwell onsets, even if late. Settled stop metrics exclude the first second.

| Control | Walk / stop acquisition | Drift, bilateral, touchdowns | Restart | Falls |
|---|---|---|---|---:|
| Zero | none | never reached | none | 5 before brake |
| Walk through stop | 3.45–3.46 s / never | 1.05 m, 64%, 6 | 1.10 s, 0.350 m/s | 0 |
| Switch script | 3.46 s / 1.29 s on two | 11 mm, 100%, 0 on two complete stops | no acquisition, −0.076 and −0.081 m/s before fall | 3 braking, 2 restarting |
| PPO42 baseline | none | never reached | none | 5 before brake |

The switch script restarts the inverse-dynamics plan at each transition. The ordinary tracking window carries earlier requests, so even continuous walking needs time to reacquire. This diagnostic reveals an untrained capability and remains separate from certification.

## Learning, selection and transfer

Both stages request PPO LR 0.0001, rollout 2,048, batch 128. Defaults are separate 64×64 tanh networks, ten epochs, discount 0.99, GAE 0.95, clip 0.2, entropy coefficient 0, Gaussian log std 0. Execution clips sampled actions. Locomote inherits log std and uses clip and entropy coefficient 0.02 for the first 100k. SAC uses LR 0.0003, batch 256, a squashed actor, twin critics and targets, 256×256 ReLU, tau 0.005, discount 0.99, auto temperature and target entropy −10. A fresh replay buffer starts with 100 random actions. Entry uses LR 0.00003 and temperature 0.02. Both normalize observations with clip 10. Only PPO trains on normalized reward, gamma 0.99, clip 50. Evaluations use raw reward.

- **Boundary.** The three command columns are present but zero in Hold. On entry, clear their input weights and optimizer moments. Sixty-four synthetic comparisons saw maximum action and value deltas zero, including SAC critics. Preserve non-command observation moments and count 4,097.0001, reset returns to count 0.0001 and keep command mean 0, variance 1. After training the command columns became nonzero. Require each checkpoint's own sidecar. The normalization callback used to correct statistics after SB3 had built the next input. At fresh reset 0.562934 became 0.004905. Maximum errors at counts 4,097 and 11M were 9.05e−5 and 5.96e−8. Restoring the actual pending observation reduced all tested errors to zero. Terminal commands still follow the separate replay and timeout path.
- **Monitoring.** Zero residuals failed before either old probe at steps 199 and 599. The Allosaurus bank now takes steps 9 and 39 on 22042 and 22050. They describe transient poses. Repeating PPO42 with this bank preserved 13/13 policy tensors, normalizer moments, episode files and handoff. It measured 31.42% clipping. The frozen noise scan on eight starts from 12042 lasted 202 steps deterministically versus 51 with learned exploration and 198 at log std −3. All fell.
- **Selection.** Training seeds 42 and 87 use eval seed +1000. Hold advancement and in-training ranking share a stream of fresh panels. Treat those as dependent. Locomote reuses a fixed 30-draw plan. Ordinary best maximizes mean. Robust best combines per-family mean minus population SD at 85/15. Selection uses a separate 20+5 panel from 2042 through 2069. Rank pass, cruise success lower bound, stand fraction and survival bound, then robust best, best and final. Publication draws from 3042 through 3112 were used here for scripted reproduction only. The synthetic transfer RNG also uses 3042 without drawing an environment. Actual test draws 18042–18067 are disjoint. Per-run scripts checked the sets, task lineage, sidecar hashes, candidate selection and reload. All four seed-42 selections took robust best on ties. All four seed-87 selections used the only available final. No learned policy reached a publication check.
- **Budget.** One local CPU worker per training job. Each parent and child received 4,096 steps. The configured budgets are 11M and 6M. SAC used one update per four steps and a 10k buffer instead of one per step and 1M, to save CPU and memory. For the main comparison seed 42 evaluated at 2,048 and 4,096, seed 87 used final-only Locomote. PPO evaluates before updating the corresponding batch. Only fixed finals are compared. The pilots finished before the first ramp update. Single-stage initialization from an uncertified parent exercised the bridge without advancing the curriculum.

### Paired reward experiment

Each pair reuses one Hold final and its statistics per algorithm and seed. The sole intervention is the progress fraction. Use the **ordinary** reward and original gate for both, 20+5 at each speed band. All 400 scored episodes fell, with repeated starts and identical stop commands across bands. Post-settle tracking was zero where measurable. A speed ratio of 0.933 on the PPO42 trial came from tumbling trajectories. Never interpret it as walking. See `training/matched/summary.csv` for denominators.

| Mean raw return, two seeds | Initial cruise | Full cruise | Stop |
|---|---:|---:|---:|
| PPO default → trial | 347.74 → 344.75 | 327.31 → 317.00 | 394.87 → 362.93 |
| SAC default → trial | −36.98 → −34.67 | −36.85 → −35.90 | −37.49 → −37.62 |

Both full-speed effects reverse by seed. PPO42 improved 403.68 → 449.31, PPO87 declined 250.95 → 184.69. SAC42 declined −34.46 → −39.98, SAC87 improved −39.25 → −31.83. These are integration checks.

### Mirror experiment

The median absolute home torque divided by the symmetric motor limit is 0.08165. Use log std −2.5 as a lower-noise trial. For 10 Gaussian outputs with RMS disagreement 5% of sigma, the approximate mean-shift KL is 0.0125. A trial coefficient 0.16 prices this at 0.002. Floor sigma at 0.008 and use the mirrored critic. These are trial scales. Evaluate each fresh PPO final on the same 40 starts at 71000 with its own frozen statistics. Compare along one axis at a time.

| Hold start | Mean return 42 / 87 | Mean max reset action disagreement 42 / 87 |
|---|---:|---:|
| Stock | 230.87 / 163.52 | 0.0637 / 0.0434 |
| Mirror | 45.28 / 183.06 | 0.0780 / 0.0440 |
| Lower noise | 90.37 / 56.29 | 0.0185 / 0.0159 |
| Lower noise + mirror | 103.04 / 121.84 | 0.0120 / 0.0126 |

Mirror training tied paired log standard deviations exactly. Lower-noise policies became more symmetric on reset. Every trial fell. Each lower-noise mirrored parent also initialized two equal-budget Locomote children. Continuing the mirror loss versus switching it off changed cruise return 125.30 → 114.71 and 109.04 → 105.91 on paired tests from 73000. No child acquired the command. See `mirror/hold.csv` and `mirror/transfer.csv`. A child enabling mirror PPO requires an eligible parent. Use long, independent runs before changing a recipe.

## Reproduce and decide

From a checkout with the train, test and visualization extras installed under `constraints.txt`, use fresh destinations. The evidence README gives additional commands for paired training, the historical export and the exact checks.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
out=$(mktemp -d)
python -m environments.allosaurus_fragilis.scripts.audit_hold --controller balance --panels 3 > "$out/balance.json"
python -m environments.allosaurus_fragilis.scripts.review_stand > "$out/stands.jsonl"
python -m environments.allosaurus_fragilis.scripts.review_walk --output "$out" --compare-original-stand
python -m environments.allosaurus_fragilis.scripts.review_incentives --seeds 57141 57142 --output "$out/ramp"
python -m environments.allosaurus_fragilis.scripts.walk_stop_walk --mode switch --seeds 57241 57242 57243 57244 57245 > "$out/switch.json"
python -m environments.allosaurus_fragilis.scripts.compare_hold --output "$out/screen"
python -m pytest -o addopts= -q environments/allosaurus_fragilis/tests
python -m environments.shared.plant_contract --check
python -m environments.shared.symmetry --check
python -m environments.shared.species_catalog --check
python -m environments.shared.harnesses.digest_snapshot --block-optional-backends --check
```

Three overlapping suites passed 418, 838 and 388 tests. Six default-setting cases were inapplicable and 20 exact-numerics fixtures skipped on this platform. The 842-line snapshot, catalog, mirror maps and plant manifest pass. CI lint and formatting pass. Mypy with isolated NumPy 2.5.5 types passes. NumPy 2.3.5 reproduces ten existing typing errors on both trees.

The six frozen Hold replays and two historical direction pilots match on this machine, including step records. The production numeric-identity skip rules remain in force. This review exercised focused suites, without running the entire repository. For a promotion decision, train multiple full 11M Hold seeds, evaluate motion as well as v1 and require the three real training panels plus independent post-stage evidence. Freeze the selected qualified parents, compare one change per 6M Locomote run through the full ramp, reserve untouched tests and evaluate the actual selected handoffs. Recheck stopping, contact loading and steering. The new stand limits are provisional. Keep independent tests for slow stepping, asymmetric balance and different contact patterns in any future review.
