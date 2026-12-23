# Tyrannosaurus rex at adult proportions

**December 22, 2026 · MuJoCo 3.10.0 · physics r13 · visual r7 · policy interface r19**

The anatomical T. rex is now an adult the size of FMNH PR 2081 ("Sue") at 21% scale: 85.57 kg, 2.56 m long and 0.625 m high at the hips. The previous body stood on legs about a third too long. The new one stands on its zero action from all 40 certification starts at every heading, and a scripted controller walks it at the speed estimated for a slow-walking adult. No policy has trained on it yet. Decision D-D85 in the [recipes plan](../BEHAVIOR_RECIPES_PLAN.md) and note 30 in [`configs/plant_versions.toml`](../../configs/plant_versions.toml) record the change.

![Previous and revised T. rex in profile at the same camera scale, with a three-quarter view and both feet](tyrannosaurus_rex_2026_12/anatomy.png)

## What was wrong

The hips of physics r12 stood at 0.30 of its snout-to-tail length. Those of the reconstructed adult stand at 0.25. Enlarged to the adult's 12.14 m, the old body would have had its hips 3.7 m up instead of 2.98 m, on a thigh of 1.55 m instead of 1.12 m between joint centers.

The [November review](TREX_ANATOMICAL_REVIEW_2026_11.md) compared the leg segments with each other and with whole bones. It noted a thigh of 13% of body length against roughly 11% in adults, and kept the old hip height. Two things were missing: the leg measured against the whole animal, and distances between joint centers. Joint centers lie inside the bones, so they are closer together than the bones are long.

## Evidence

Every measurement, with its source, range and confidence, is in [`adult.json`](https://github.com/mesozoic-labs/mesozoic-skins/blob/main/tyrannosaurus_rex/sculpt/adult.json). "Measured" means that the paper or its data was opened and gives the number. The confidence is the one recorded there.

| Feature of the life-size adult | Value | Basis | Confidence |
| --- | --- | --- | --- |
| Length along the spine | 12.29 m, tail 6.29 m | Measured, Sue: Hutchinson et al. 2011 | High to tail vertebra 27, reconstructed beyond |
| Hip to knee, knee to ankle, ankle to toe base | 1.12, 1.13, 0.63 m | Measured on the laser-scanned "Stan" (BHI 3033): data of Sellers et al. 2017, scaled to Sue by thigh bone length | High |
| Leg angles | Thigh 70° above horizontal, knee 139°, ankle 146° | Estimated from the close relative *Daspletosaurus*. Bishop et al. 2018 found 70°, 140° and 146° to fit best among five poses that span 65–75, 125–145 and 107.5–151° | Medium. McCrea et al. 2014 use a more bent leg for a tyrannosaurid trackmaker (knee 110°, ankle 140°), which would put these hips at about 2.7 m. Bishop's pose is used because it was tested against the structure of the bone |
| Hip height | 2.98 m | Estimated from the lengths and angles above. A separate study predicts 2.99 m standing for a 3.1 m leg (Bishop et al. 2018, on birds) | Medium, 2.9–3.1 m with this pose |
| Distance between the hips | 0.71 m | Measured on one mounted skeleton (Stan) | Medium |
| Head | 1.33 m, front teeth to jaw joint | Measured, Sue: Gignac and Erickson 2017 | High for length |
| Trunk outline | 1.45 m wide, 1.94 m deep at the chest | Estimated from Bates et al. 2009, Snively et al. 2019 and Hutchinson et al. 2011 | Medium |
| Foot | 0.80 m long | Estimated from tracks of smaller tyrannosaurs (McCrea et al. 2014) and Stan | Medium, 0.72–0.90 m |
| Body mass | 9240 kg | The volume of the finished skin times a density for each region | Medium. Estimates for Sue: 8302–9713 kg depending on how broad the body is drawn, 9131 kg with the breadth of the mounted ribcage (Snively et al. 2019), 8462 kg (Mallon and Hone 2024) and about 9500 kg (Hutchinson et al. 2011) |
| Center of mass | 0.39 m ahead of the hips | Calculated from the same skin and densities | At the rear edge: published estimates are 0.57–0.80 m for Sue and from 0.38 m for other adults |

The densities are 990 kg/m³ for the head, 930 for the neck, 740 for the trunk and 1060 for the tail and limbs. Some choices rest on judgement: how the measured parts fit together, the height of the toe base, the square stance, the standing pose and the position of the shoulder. The sources disagree on the shoulder by up to half a meter. Four papers could not be opened: Cullen 2023, Bell 2017, Persons and Currie 2011 and Brochu 2003, the main description of Sue. Points that rest on them come from abstracts and later papers. The table above does not cite them. The model's mass lies inside the range of published estimates.

## Scale

Lengths are the adult's times 0.21, masses times 0.21³ and moments of inertia times 0.21⁵. At that scale the adult weighs what the previous model weighed, so forces and rewards in body weights keep their meaning. Speeds and times scale by √0.21, which keeps the Froude number.

[`test_adult_proportions.py`](../../environments/tyrannosaurus_rex/tests/test_adult_proportions.py) compares the model's joint centers, total mass and center of mass with the life-size values. A later change to the legs, trunk or tail starts from new evidence in `adult.json`.

## What changed

| Model at the home pose | Physics r12 | Physics r13 |
| --- | ---: | ---: |
| Mass | 85.52 kg | 85.57 kg |
| Hip height | 0.877 m | 0.625 m |
| Hip height / snout-to-tail length | 0.30 | 0.25 |
| Hip to knee / knee to ankle | 0.368 / 0.335 m | 0.236 / 0.237 m |
| Ankle height | 0.228 m | 0.183 m |
| Knee angle | 135° | 139° |
| Plantar pad | 0.14 × 0.09 m | 0.084 × 0.084 m |
| Distance between the pads' centers | 0.280 m | 0.183 m |
| Weight on the pads / toes, standing | 71 / 29% | 69 / 31% |
| Settled center of mass, ahead of the rear / behind the front of the support | 0.058 / 0.142 m | 0.053 / 0.079 m |
| Settled trunk | 0.7° nose-down | Level |
| Visible length × width × height | 2.88 × 0.47 × 1.34 m | 2.56 × 0.33 × 0.80 m |

The joints, actuators, sensors, 59 observations and 15 actions are the same in number, order and meaning. The visible skin is a lighter copy of the sculpted adult, about 37,000 triangles in three meshes. It has no mass and touches nothing.

Lengths in the stage settings scale by 0.7125, the ratio of the hip heights, and speeds by its square root. The fastest commanded walk goes from 1.05 to 0.89 m/s. Reward weights and the limits on angles, loads and counts are unchanged.

Hold charges a foot whose center of pressure leaves a set band along its length. The zero action's pressure moved forward, from 0.17 half-lengths behind the middle of the foot to 0.27 ahead of it, which left it about 5 mm from the band's old front edge. The band keeps its width and moves with it, from [−0.6, +0.4] to [−0.2, +0.8] half-lengths. Without that change a policy would have been paid to lean back on its heels.

## Servo gains and stance width

| Position gain (N·m/rad) | Hip pitch | Hip roll | Knee | Ankle | Neck / head pitch |
| --- | ---: | ---: | ---: | ---: | ---: |
| Physics r12 | 1200 | 600 | 1500 | 900 | 200 / 80 |
| Physics r13 | 700 | 400 | 1800 | 1000 | 140 / 55 |

A shorter pad leaves less room to lean. From its settled stance the body passes the front of the pad at 3.1° of forward lean, against 5.4° on r12. A small automated search over the gains therefore looked for the zero action that falls least often. On a stance 24 mm narrower than the final one, r12's gains scaled to the lower body fell on 10 of 240 noisy starts and the chosen gains on 2. The hips' roll stiffness, 880 N·m/rad with both feet down, is 1.84 times the toppling moment of 477 (r12 1.76). The leg servos, neck and head carry the settled gravity load in their set points and springs. The sagittal leg joints then settle within 0.012° of the home pose, against 2.5° on r12.

In the adult's narrow walking track, the inner toes of the two feet touched on 38 of 280 noisy starts after the animal had settled for 3 s. Each foot therefore stands 12 mm further out, by an extra sideways slope of 1.1° from the hip down, and the settled toes touched on none of 280. The random noise of a start could still push one foot into the other before the first step, on 9 of the 280. Such a start now draws its noise again. On 3 of the 280 the toes still brush in the first 1.4 s, at no more than an eighth of the body weight.

## Standing on the zero action

| Zero action, 40 starts (seeds 3042–3081, reset noise 0.05) | Physics r12 | Physics r13 |
| --- | ---: | ---: |
| Hold reward | 4312.24 ± 39.04 | 4341.64 ± 33.24 |
| Starts that pass every Hold criterion at all six headings | 40 of 40 | 40 of 40 |
| Locomote reward | 1248.71 ± 1575.65 | 1253.99 ± 1594.00 |
| Recover reward, with pushes | 1730.6 ± 666.9 | 1833.6 ± 893.0 |
| Largest slow push survived: forward / backward / sideways | 3.9 / 2.8 / 6.0% | 3.0 / 4.5 / 7.6% |

- On 240 further starts, 238 pass every criterion. Seeds 3138 and 3192 tilt a pad 2.04 and 2.16°, where 2.0° is allowed.
- Across the 40 starts the lighter foot carries at least 0.479 of the load, no pad tilts more than 1.76° and the settling peak is at most 1.072 body weights.
- The slow push is a force on the pelvis, in body weights, ramped over 0.5 s and held for 2.5 s (the method of note 13, one noise-free start). The new body resists it less forward and more backward and sideways.
- Recover derives a shove of 143.7 N for 0.2 s (r12 159.7 N). The zero action falls under them on 38 of 40 starts, so recovering takes a policy.

## Reference walk

![Top-down touchdown positions and synchronized foot loads from one reference walk](tyrannosaurus_rex_2026_12/footfalls.png)

The scripted walk plans its footfalls, moves the trunk as a linear inverted pendulum over them and drives the joints through the model's own servos. It tests the body. It is not a trained policy.

| Reference walk | r11 body (November) | r13 body | Evidence |
| --- | ---: | ---: | --- |
| Speed | 0.636 m/s | 0.586 m/s | 1.28 m/s in life, van Bijlert et al. 2021, is 0.587 at this scale |
| Stride / step length | 0.66 / 0.33 m | 0.48 / 0.24 m | 3.88 / 1.94 m in life (same study) is 0.81 / 0.41 m at this scale |
| Stride time | 1.04 s | 0.82 s | 3.0 s in life (same study) is 1.39 s at this scale |
| Sideways distance between the feet | 0.27 m | 0.17 m | 0.04 m, from feet 0.09–0.11 m off the midline in life |
| Pace angle | about 101° | 110° | Near 180° in a tyrannosaurid trackway (McCrea et al. 2014) |
| Pelvis roll, each way | about 15° | 7° | |
| Both feet down | about 22% | 28% | |
| Peak floor force | 1.93–1.96 body weights | 1.5 body weights | |
| Swing foot clearance | 66–68 mm | 26–27 mm | |

These come from 20 s with reset noise 0.05 (seed 0) and 30 s without noise. In both, one foot is always down and the feet alternate. Without noise, no actuator reaches its limit. The pads carry 55% of the vertical impulse. Over the last fifth of each step the toes carry about 97% of the load (17–21% on r11). Over the whole step the outer toe carries about twice the middle one's share.

Its limits:

- **Starts.** It walks the full 20 s from 39 of 40 noisy starts (seeds 0–39, reset noise 0.05). Seed 4 falls after 2 s, during the first weight shift.
- **Track and steps.** The feet land wider apart, and in shorter and quicker steps, than the evidence suggests. The stride is about 60% of the estimate above and the cadence about 1.7 times it.
- **Claws.** The collision toes end 12–19 mm short of the visible claw tips, so the claws of the inner and middle toes dip up to 8 mm into the floor at push-off.
- **Sway.** The roll of the pelvis and the motion of the neck and tail follow from balance and the servos. No fossil constrains them.
- **No jaw or toe motors.** The jaw is fixed. The toes are passive springs, so the foot rolls over them but cannot push off with them.
- **The command test.** Followed at its own speed, the walk passes every Locomote criterion except the settling time, which it fails on 20 of 20 episodes because its scripted start is slow. With a quicker start it passes 10 of 10.

## What has not been trained

Every checkpoint from physics r12 or earlier is refused on this body, and nothing has trained on it. Hold comes first, then Recover and Locomote ([session plan](../NEXT_STEPS.md#3-recommended-training-sessions)). The Hold recipe was chosen on the r12 body and carries over unchanged. Whether a policy learns to stand, recover or walk here is untested. The servo strengths are engineering choices, so the model does not estimate the muscle force or top speed of the animal.

## Reproduction

Run these from the repository root.

```bash
python -m pytest environments/tyrannosaurus_rex/tests/test_adult_proportions.py
python -m environments.shared.scripts.stance_gate_report --species tyrannosaurus_rex --embodiment anatomical --zero-action
python -m environments.shared.scripts.zero_action_baseline --model-id tyrannosaurus_rex anatomical --noise 0.05 --episodes 40
python -m environments.tyrannosaurus_rex.scripts.audit_motion --mode stand --seconds 20 --warmup 9
python -m environments.tyrannosaurus_rex.scripts.audit_motion --mode walk --seconds 20 --warmup 4 --noise 0.05 --seeds 0
python -m environments.tyrannosaurus_rex.scripts.audit_motion --mode walk --seconds 30 --warmup 4 --noise 0 --seeds 0 --actuators
```

The [guide of the skins repository](https://github.com/mesozoic-labs/mesozoic-skins/blob/main/README.md) rebuilds the life-size adult, and [`export_training_skin.py`](https://github.com/mesozoic-labs/mesozoic-skins/blob/main/tools/export_training_skin.py) makes the model's skin from it. `python -m environments.tyrannosaurus_rex.scripts.render_review` draws both figures. The gain search and the 280-start contact counts used scratch scripts that are not in the repository.

## Sources

Hutchinson et al. 2011 ([PMC3192160](https://pmc.ncbi.nlm.nih.gov/articles/PMC3192160/)) · Sellers et al. 2017 ([PMC5518979](https://pmc.ncbi.nlm.nih.gov/articles/PMC5518979/)) · Bishop et al. 2018 ([PMC6215443](https://pmc.ncbi.nlm.nih.gov/articles/PMC6215443/)) · Snively et al. 2019 ([PMC6387760](https://pmc.ncbi.nlm.nih.gov/articles/PMC6387760/)) · van Bijlert et al. 2021 ([PMC8059583](https://pmc.ncbi.nlm.nih.gov/articles/PMC8059583/)) · Gignac and Erickson 2017 ([PMC5435714](https://pmc.ncbi.nlm.nih.gov/articles/PMC5435714/)) · Bates et al. 2009 ([PMC2639725](https://pmc.ncbi.nlm.nih.gov/articles/PMC2639725/)) · McCrea et al. 2014 ([PMC4108409](https://pmc.ncbi.nlm.nih.gov/articles/PMC4108409/)) · Bishop et al. 2018 on birds, for the hip height of a standing leg ([PMC5821450](https://pmc.ncbi.nlm.nih.gov/articles/PMC5821450/)) · Mallon and Hone 2024, for a second mass estimate of 8462 kg ([PMC11267449](https://pmc.ncbi.nlm.nih.gov/articles/PMC11267449/))
