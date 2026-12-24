# Velociraptor mongoliensis at adult proportions

**December 23, 2026 · MuJoCo 3.10.0 · physics r7 · visual r8 · policy interface r17**

The anatomical Velociraptor is now a life-size adult, the size of the specimen IGM 100/986. Its leg bones and most of its foot and tail bones are those of that specimen, and its skull is that of MPC-D 100/25. What neither preserves is estimated from other specimens and close relatives. The animal weighs 15.0 kg, measures 1.51 m from snout to tail tip and stands 0.442 m high at the hips. The hips of the previous body stood 24% higher, above a head and feet of nearly the same size. The new body stands on its zero action from all 40 certification starts at every heading, and a scripted controller walks it at 0.23 m/s. No policy has trained on it yet. Decision D-D86 in the [recipes plan](../BEHAVIOR_RECIPES_PLAN.md) and note 31 in [`configs/plant_versions.toml`](../../configs/plant_versions.toml) record the change.

![Previous and revised Velociraptor in profile at the same camera scale, with a three-quarter view and both feet](velociraptor_mongoliensis_2026_12/anatomy.png)

## What was wrong

The hips of physics r6 stood at 0.32 of the distance from snout to tail tip. Those of the reconstructed adult stand at 0.29. Three mistakes added up.

**The leg followed a printed table that the photographs beside it contradict.** Norell and Makovicky (1999) describe IGM 100/986. Their Table 2 gives 238 mm for its femur and 255 mm for its tibiotarsus. The paper also shows both bones from four sides with scale bars, and there they measure 189 mm and 227.5 mm. The new model follows the photographs, because the other evidence agrees with them:

- The widths of the same bones in the same table fit the same scale bars within 3%.
- Other measured femora of this species are 157, 187 and 190 mm long. The longest belongs to MPC-D 100/25, the Velociraptor of the "Fighting Dinosaurs", whose skull is 230 mm long.
- The third metatarsal of IGM 100/986 is 99.1 mm long. That is 0.52 of a 189 mm femur and 0.42 of a 238 mm one. The close relatives *Shri devi* and *Linheraptor* have 0.57 and 0.54.
- A digitized mounted skeleton has 163 mm between the hip and knee joints, which corresponds to a femur of about 184 mm. Its shank fits less well: it is 206 mm between the joints, about 212 mm at this size, where the model has 228 mm.

Later papers repeat the printed 238 mm, and we found no published correction. Only a new measurement of the bones can settle it.

**Whole bones served as distances between joints.** A joint's center lies inside the bones that meet there. The hip and knee joints are therefore 168 mm apart on the 189 mm femur. The knee turns inside the lower end of the femur and the ankle inside the lower end of the tibiotarsus. These two shifts cancel, so the knee and ankle joints are 228 mm apart with a 227.5 mm tibiotarsus. From the ankle joint to the base of the middle toe it is 103 mm, with a third metatarsal of 99.1 mm.

**The wrong femur also sized the trunk, neck and arms.** They were taken from *Linheraptor* and enlarged by 238/230, the ratio of the two femora. The photographed femur gives 189/230.

The [November review](VELOCIRAPTOR_ANATOMICAL_REFERENCE.md) kept the leg lengths because they matched the printed table.

## Evidence

"Measured" means that the paper or its data was opened and gives the number, or shows the bone with a scale bar on which we measured it. "Estimated" means that the number was scaled or computed from other measurements, and "chosen" that nothing settles it. The complete list of measurements, with the source, range and confidence of each, will be kept with the life-size sculpture of this animal in the [skins repository](https://github.com/mesozoic-labs/mesozoic-skins).

| Feature of the adult | Value | Basis | Confidence |
| --- | --- | --- | --- |
| Femur, tibiotarsus, third metatarsal | 189, 227.5, 99.1 mm | Measured, IGM 100/986: four scale-barred photographs of each of the first two (185–193 and 223–232 mm), and Table 3 for the third, all in Norell and Makovicky 1999 | High. The same paper prints 238 and 255 mm |
| Hip to knee | 168 mm (163–172) | Measured with circles fitted to the joint surfaces on the photographs | High |
| Knee to ankle, ankle to the base of the middle toe | 228 mm (224–232), 103 mm (100–106) | Estimated from circles at both ends of the bones | High |
| Leg angles | Femur 47° below horizontal, knee 111°, ankle 136° | Chosen between two published postures at mid-stance: a model of a troodontid (femur 55° below horizontal, knee 125°) and a chicken (35° and 92°; Bishop et al. 2018). The evidence accepts 45–60°, 105–130° and 130–152° | Medium |
| Hip height | 0.441 m (0.41–0.47) | Estimated from the lengths and angles above. Rules from living ground birds give 0.433 and 0.442 m (Bishop et al. 2018) and 0.412 m (Dececchi et al. 2020) | Medium |
| Distance between the hips | 58 mm (52–70) | Estimated from the digitized skeleton (data of Macaulay et al. 2023) | Medium |
| Hips to the first back vertebra | 303 mm (285–320) | Estimated. Nine of the 13 back vertebrae are measured in IGM 100/986 and 976 | Medium |
| Neck along its curve | 250 mm (210–290) | Estimated from *Linheraptor*, *Shri devi* and the digitized skeleton. Its curve is chosen | Low |
| Skull | 230 mm (213–235) | Measured, MPC-D 100/25: Barsbold and Osmólska 1999. It is carried 7° nose-down, chosen between 0 and 15° | High for the length, low for the carriage |
| Tail | 766 mm (680–840) | The first 25 vertebrae, 600 mm, are measured (Norell and Makovicky 1999), the rest estimated | Medium |
| Snout to tail tip in this pose | 1.514 m (1.43–1.60) | Estimated from the parts above | Medium |
| Shoulder | 290 mm ahead of the hips, 40 mm below them, 56 mm from the midline | Estimated from the digitized skeleton, the breastbone and the wishbone | Medium |
| Humerus, radius | 135 mm (127–140), 95 mm (88–105) | Estimated from IGM 100/982, which may belong to another species (see below), MPC-D 100/25 and close relatives. No complete arm of an adult is published | Medium |
| Folded arm | Elbow 46°, wrist 80° | Chosen. The elbow is the mean of articulated theropods (Senter and Robins 2015). Their mean wrist is at 99° (90–108°). This one is folded further, near the 77.5° of one *Microraptor* (Grosmougin et al. 2025), so that the wing clears the ground | Medium |
| Spread of the two walking toes | 12° | Chosen between the 0–5° of an articulated foot and the 5–27° of tracks | Medium |
| Raised second toe | Second bone folded back over the first by 136° | Chosen between the 150° of the articulated foot of IGM 100/985 (Norell and Makovicky 1997) and the 102° that a model of *Deinonychus* allows (Bishop 2019) | Medium |
| Body mass | 13.9 kg without feathers (12.3–15.7) | Estimated: the 15.5 liters (14.5–16.5) of the reconstructed outline at 0.90 kg per liter (0.85–0.95) | Medium. The published estimates are listed [below](#scale-and-pose) |
| Center of mass | 0.121 m ahead of the hips (0.080–0.135), 0.015 m below | Estimated from the same outline | Medium. Macaulay et al. 2023 give 0.086–0.109 m ahead and 0.065–0.078 m below in four versions, scaled to 15 kg, with straight upright legs, a level neck and hanging arms. In that posture the model has 0.096 and 0.046 m |
| Trunk outline | 0.176 m wide, 0.206 m deep | Estimated from the bones with muscle and skin on them. No close relative preserves the outline of its flesh | Medium |
| Longest wing quill | 285 mm (220–340) | Estimated from *Zhenyuanlong* (Lü and Brusatte 2015) and *Microraptor* (Grosmougin et al. 2025) | Medium |
| Depth of the coat of body feathers | 1–18 mm, by region | Chosen. No feather of the species is preserved | Low |

No feather, skin, scale or color of Velociraptor is preserved. A forearm from the same rocks has knobs where large wing feathers were anchored. It was published as Velociraptor (Turner et al. 2007) and is now reported to belong to a close relative. The wings of this model are therefore inferred from relatives. The colors and the shape of the body feathers are choices.

Several works could not be opened. Among them are Allen et al. 2013, where the digitized skeleton comes from, Persons and Currie 2014, the source of one mass estimate, Carpenter 1998 and Barsbold 2016 on the Fighting Dinosaurs, Hone et al. 2012 on another specimen, Ostrom 1969, whose sentence about the stiff tail the model file repeats from its earlier version, and Napoli et al. 2026.

Napoli et al. 2026 are reported to divide these Mongolian specimens among several species. IGM 100/982, from which the arm and part of the hand are scaled, and IGM 100/976, which gives some of the back vertebrae, would then belong to two other species of *Velociraptor*, and the forearm with the quill knobs to a different genus. IGM 100/986, IGM 100/985 and MPC-D 100/25 are reported to stay in this species.

## Scale and pose

The model is life size. Its mass stays 15.0 kg, so forces and rewards in body weights keep their meaning. That lies a little above the outline's 13.9 kg without feathers and inside its range of 12.3 to 15.7 kg. Published estimates for adults of about this size run from 13.5 to 19.6 kg:

- 15 kg for IGM 100/986 from a volume model by Persons and Currie 2014, as Dececchi et al. 2020 list it.
- 16.9 kg for IGM 100/986 from the girth of its femur (Dececchi and Larsson 2011). The 23.4 kg that they compute from the printed length of 238 mm are left out here.
- 14.4 kg for the digitized skeleton (Macaulay et al. 2023), which is 15.8 kg at this size.
- 18.8 kg for MPC-D 100/25 and 15.1 kg for IGM 100/976, from the girth of the femur (Benson et al. 2014).
- 13.5 to 19.6 kg for an animal with a femur of 187 mm, also from the girth (Dececchi et al. 2020).
- 15 kg for the animal with the quill knobs (Turner et al. 2007).

The shares of the outline divide the mass among the parts, which is a choice. They give the trunk more, and the head, the tail and the arms less, than all four versions of the digitized skeleton in Macaulay et al. 2023:

| Share of the body's mass | Trunk | Neck | Head | Tail | Both legs | Both arms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| This model | 61.7% | 5.7% | 4.1% | 5.5% | 21.2% | 1.8% |
| Macaulay et al. 2023, final version | 45.5% | 9.7% | 5.2% | 10.2% | 24.1% | 5.3% |
| Their four versions | 40–58% | 4.3–10.4% | 4.9–5.2% | 7.5–10.2% | 20–29% | 3.5–7.9% |

At the home pose the hips are 107 mm lower than on r6. Between 71 and 79 mm of that come from the shorter segments and the rest from the more bent leg. The split depends on which of the two is changed first.

These things depart from the evidence on purpose:

- **Feet.** The bases of the middle toes stand 120 mm apart, against 80 mm in the evidence's standing pose and about 30 mm between the feet in its walk. The knees and ankles are turned out with them. The body also stands on its zero action at 100 mm. The scripted walk, whose constants were set for this stance, needs 120 mm ([below](#servo-gains-and-stance)).
- **Toe pads.** The pads of the two walking toes are 1.6 mm thicker than the evidence's, so the bases of the toes stand that much higher.
- **Hands.** Each arm is one welded piece, for standing and for walking. The fingertips are held 110 mm from the midline, 51 mm further out than in the evidence's standing pose, so that the hands clear the swinging legs.
- **Mass and center of mass.** The mass is the 15.0 kg explained above. The center of mass lies 0.100 m ahead of the hips. That is inside the estimated range, 21 mm behind the best estimate. At 0.105 m the scripted walk fell at the stop from all 8 starts. At 0.110 m it fell while walking from 15 of 16 ([below](#servo-gains-and-stance)).
- **Coat of feathers.** The coat has the height that the evidence chose for each region, from 1 mm on the face to 18 mm over the hips, with two exceptions. Under the folded wing it is pressed flat, so that the leg has room to swing. On the upper arm it is 1.5 mm high, against 7 mm. The body feathers are larger than the evidence's, and so fewer: up to 40% wider on the neck and trunk, and up to about twice as large on the chin and the ankles. Each is a small sheet with a firm edge, where the evidence describes loose, hairy edges. The shortest feathers, around the eye and along the lips, are only painted. Feathers cover 91% of the skin behind the bare snout. In the gaps between them a layer of down shows, or the skin where the coat is thin, both in the colors of the plumage.

[`test_adult_proportions.py`](../../environments/velociraptor_mongoliensis/tests/test_adult_proportions.py) holds the joint centers, the leg angles, the visible outline and the depth of the coat to the evidence, and the masses, the center of mass and the distance between the feet to the choices above. A later change to them starts from new evidence.

## What changed

| Model at the home pose | Physics r6 | Physics r7 |
| --- | ---: | ---: |
| Mass | 15.0 kg | 15.0 kg |
| Hip height | 0.549 m | 0.442 m |
| Hip height / snout-to-tail length | 0.32 | 0.29 |
| Snout to tail tip | 1.737 m | 1.514 m |
| Hip to knee / knee to ankle | 0.238 / 0.255 m | 0.168 / 0.228 m |
| Ankle to the base of the middle toe | 0.099 m | 0.103 m |
| Femur / shank / metatarsus from vertical, side view | 35 / 20 / 8.5° | 43 / 25 / 19° |
| Knee / ankle angle, side view | 125 / 151° | 112 / 136° |
| Hips apart / middle toes apart | 85 / 159 mm | 58 / 120 mm |
| Spread of the two walking toes | 24° | 12° |
| Neck / skull joint to snout / tail | 0.307 / 0.230 / 0.820 m | 0.243 / 0.219 / 0.766 m |
| Mass of trunk / neck / head / tail | 7.10 / 0.90 / 0.75 / 2.05 kg | 9.25 / 0.86 / 0.61 / 0.83 kg |
| Mass of each leg / each arm | 1.80 / 0.30 kg | 1.59 / 0.135 kg |
| Center of mass ahead of / below the hips | 0.113 / 0.032 m | 0.100 / 0.026 m |
| Weight on the pads / toes, standing | 30 / 70% | 33 / 67% |
| Settled center of mass inside the support | 60 mm | 52 mm |
| Visible length × width × height, with feathers | 1.79 × 0.27 × 0.79 m | 1.70 × 0.24 × 0.73 m |

The joints, actuators, sensors, 67 observations and 17 actions are the same in number, order and meaning. The joint ranges keep their widths, except for the raised second toe, which has a narrower one. Those of the neck, tail, hips, knees and ankles are centered on the new stance.

The visible skin is built in this repository by [`build_integument.py`](../../environments/velociraptor_mongoliensis/scripts/build_integument.py), and it follows the evidence's outline: 28 skins with 70,155 triangles. (The T. rex wears a skin that was sculpted in Blender, from the skins repository.) The skin has no mass and touches nothing.

![The revised Velociraptor from the left, the front and above at one scale, with its tail feathers, head, folded wing and right foot](../../environments/velociraptor_mongoliensis/data/anatomical_review.jpg)

Lengths in the stage settings scale by 0.805, the ratio of the settled hip heights, and speeds and the tracking window by its square root, 0.897. The other times stay, among them the episodes, the settling, the command switches and the pushes, and so do the yaw and touchdown rates. In the terrain recipes the smallest feature radius is 0.38 m instead of 0.36, because the terrain needs three grid cells of 0.125 m per radius. The half-width of the field (55 to 50 m) and the course distance (10 to 9 m) follow the speed, because an episode still lasts 25 s. The flat start area, its blend and the height cap stay. The fastest commanded walk goes from 2.1 to 1.88 m/s. Hold's reward floor rises from 1950 to 2240, which is 0.6 of the zero action's reward (it was 0.52 of it). Reward weights and the limits on angles, loads and counts are unchanged.

## Servo gains and stance

No gain, spring, damping or force limit changed. The position gains are 180 N·m/rad for hip pitch, 120 for hip roll, 216 for the knee and 120 for the ankle. The body is lower, so the same gains hold it more stiffly. The roll stiffness of the two hips with their springs, 288 N·m/rad, is 4.70 times the toppling moment of 61.2 N·m/rad (r6 3.79 times 76.1). The set points of the servos and the springs of the toes and tail carry gravity. [`solve_preloads.py`](../../environments/velociraptor_mongoliensis/scripts/solve_preloads.py), which is new, computes them. Standing still, the leg servos use at most 3.4% of their limits and the neck and head servos at most 7.5%.

These variants of the new body show what the stance rests on. Each was balanced again before its trials. The walk kept the settings of the committed body.

| Variant | Zero action, 40 starts | Walk, 16 starts | Walk, stop, walk on, 8 starts | Stop at ten moments of the stride, 20 trials |
| --- | ---: | ---: | ---: | ---: |
| As committed | 40 | 16 | 8 | 12 |
| Middle toes 100 mm apart | 40 | 0 | | |
| Middle toes 80 mm apart | 37 | 0 | | |
| Center of mass 0.105 m ahead of the hips | 40 | 16 | 0 | 3 |
| Center of mass 0.110 m ahead of the hips | 40 | 1 | 0 | 0 |
| Gains, springs and damping times 0.805 | 40 | 16 | 8 | 6 |

The scripted walk therefore works close to two limits: the width of the feet and the place of the center of mass. The gains stayed as they were because weaker ones passed fewer of the stops.

## Standing on the zero action

| Zero action, 40 starts (seeds 3042–3081, reset noise 0.05) | Physics r6 | Physics r7 |
| --- | ---: | ---: |
| Hold reward | 3728.36 ± 14.29 | 3732.82 ± 9.50 |
| Starts that pass every Hold criterion at all six headings | 40 of 40 | 40 of 40 |
| Locomote reward | 927.24 ± 1501.33 | 928.32 ± 1504.51 |
| Recover reward, with pushes | 3008.0 ± 855.4 | 3677.1 ± 14.1 |
| Stands left with action noise of 0.10 / 0.12 / 0.15 | 38 / 33 / 8 | 40 / 31 / 7 |
| Largest slow push survived: forward / backward / sideways | 4.7 / 5.2 / 7.9% | 7.9 / 6.8 / 7.1% |

- On 240 further starts (seeds 3082–3321) both bodies stand to the end every time.
- Without noise the joints of the new body settle within 0.0005° of the home pose (r6 0.0032°), and the body rests 0.13° nose-down, as r6 did.
- With reset noise the loaded feet creep back toward the home stance. In the start with the largest offset at the end, a hip roll joint is 1.9° off after 2 s and 0.66° after 10 s (r6 2.1° and 1.09°).
- The slow push is a force on the pelvis, in body weights, ramped over 0.5 s and held for 2.5 s (the method of note 13 in [`configs/plant_versions.toml`](../../configs/plant_versions.toml), one noise-free start).
- Recover derives a shove of 22.5 N for 0.2 s (r6 23.1 N). Under these pushes the zero action stays up from all 40 starts (r6 20). They may be [too weak for the stage](#what-has-not-been-trained) now.

Some measurements got worse:

- A push from the side topples it sooner, because the feet stand closer together.
- The tail is long for the lower hips. A stiff body that leans back about the hips touches the floor with its tail at 31.5° (r6 39.1°). Training ends an episode there.
- Under action noise it falls to the side. R6 fell forward.
- The landing at a start is harder and shifts the feet by a larger part of the limit. The worst settling peak is 1.283 body weights (r6 1.163, limit 2.0). The worst change of the stance width is 0.033 m of the 0.04 m allowed (r6 0.036 of 0.05). In one of the 40 starts the feet land twice while the body settles, which is the most allowed (r6 once).

## Reference walk

![Top-down touchdown positions and synchronized foot loads from one reference walk](velociraptor_mongoliensis_2026_12/footfalls.png)

The scripted walk reads the motion of the pelvis, plans alternate footfalls and drives the joints through the model's own servos. It tests the body. It is not a trained policy.

| Reference walk | r6 body | r7 body | Evidence |
| --- | ---: | ---: | --- |
| Speed | 0.258 m/s | 0.231 m/s | 0.93 m/s for a calm walk and 0.62 m/s for a very slow one, estimated from living ground birds (own fit to the data of Bishop et al. 2018) |
| Stride / step length | 0.18 / 0.09 m | 0.15 / 0.07 m | 0.67 / 0.34 m at the calm speed (same fit) |
| Stride time | 0.70 s | 0.63 s | 0.71 s (same fit) |
| Share of the stride that a foot is down | 59% | 59–62% | 69% (same fit) |
| Sideways distance between the feet | 0.153 m | 0.117 m | About 0.03 m, estimated from tracks |
| Pace angle | 61° | 64° | 175° in a Korean trackway of a related animal (Kim et al. 2018) |
| Both feet down | 19% | 24% | |
| Peak floor force | 2.24 body weights | 1.83 body weights | |
| Pelvis roll, each way | 2.5° | 3.8° | |
| Swing foot clearance | 25–26 mm | 20–22 mm | |
| Lowest point of the sickle claw's horn | 18 mm | 32 mm | Tracks show that it was held clear of the ground |

These come from one walk of 35 s without reset noise, measured over the last 33 s. One foot is always down and the feet alternate. With reset noise 0.05 the new body walks 20 s from 16 of 16 starts (r6 15 of 16). No servo reaches its limit: the largest load is 69% of it, at the ankle.

Its limits:

- **Speed.** The walk keeps the Froude number of the old one, which makes it about a quarter as fast as the estimated calm walk, in strides about a fifth as long. Locomote commands 0.94 to 1.88 m/s. Nothing has shown that this body reaches such speeds.
- **Track.** The feet land about four times as far apart as the evidence suggests.
- **Stops.** In this trial the body walks, stops for 3 s and walks on. When the stop comes at one favorable moment of the stride, it does so from 111 of 120 starts (r6 21 of 80). That moment was chosen on 8 other starts, which are left out here. All 8 complete the trial (r6 2). At other moments the body often falls. Over ten moments spread evenly over the stride, it stays upright through the stop in 33 of 60 trials (r6 5) and walks on in 24 (r6 none).
- **Feet and floor.** The toes and their claws sink up to 4.8 mm into the soft contact. The claw of the small first toe passes 3.6 mm above the floor.
- **Fixed parts.** The arms are welded, the last three quarters of the tail are one rigid rod, the ankles bend only fore and aft, and the toes are passive springs. The foot rolls over its toes and cannot push off with them.
- **Contact shapes.** The trunk's collision shapes are 136 mm wide, narrower than the visible trunk. The arms touch nothing.
- **The command test.** Under a command that matches its own speed, the walk passes every Locomote criterion on all 20 episodes. On r6 one of the 20 fell. That command is about a quarter of the slowest one in training after the first 2 million steps. Before that the commanded speeds grow from a quarter of their final values.

## What has not been trained

Every checkpoint from physics r6 or earlier is refused on this body, the certified Hold of run `20261215_160857` among them, and nothing has trained on it. Hold comes first, then Recover and Locomote ([session plan](../NEXT_STEPS.md#3-recommended-training-sessions)). The Hold recipe was chosen on the r6 body. Its training method and its reward weights carry over. Whether a policy learns to stand, recover or walk here is untested. The servo strengths are engineering choices, so the model does not estimate the muscle force or top speed of the animal.

The pushes of Recover have to be checked before that stage trains. Its gate can pass a policy only if the zero action fails on at least 14 of the 40 test episodes. What counts as recovered follows from posture limits that the first certified Hold on this body will set. With the limits recorded for the Compsognathus, the zero action recovers from every push in all 40 episodes (r6 in 9), so no policy could pass. With pushes a quarter stronger, 28.1 N, it recovers in 6. The setting is unchanged so far ([known issues](../KNOWN_ISSUES.md)).

## Reproduction

Run these from the repository root.

```bash
python -m pytest environments/velociraptor_mongoliensis/tests/test_adult_proportions.py
python -m environments.velociraptor_mongoliensis.scripts.solve_preloads
python -m environments.shared.scripts.stance_gate_report --species velociraptor_mongoliensis --embodiment anatomical --zero-action
python -m environments.shared.scripts.zero_action_baseline --model-id velociraptor_mongoliensis anatomical --noise 0.05 --episodes 40
python -m environments.shared.scripts.zero_action_baseline --model-id velociraptor_mongoliensis anatomical --noise 0.05 --episodes 40 --stage 2
python -m environments.velociraptor_mongoliensis.scripts.audit_motion --mode stand
python -m environments.velociraptor_mongoliensis.scripts.audit_motion --mode walk --seconds 35 --skin-clearance
python -m environments.velociraptor_mongoliensis.scripts.walk_stop_walk --mode switch --speed 0.235 --seeds 16042 16043 16044
```

`python -m environments.velociraptor_mongoliensis.scripts.build_integument` rebuilds the skin, and `python -m environments.velociraptor_mongoliensis.scripts.render_review anatomy details footfalls` draws the figures. The trials of the current body are in [`reference_validation.json`](../../environments/velociraptor_mongoliensis/data/reference_validation.json). The 111 of 120 starts of the last command are the seeds 16047–16086, 17042–17081 and 18042–18081. The slow pushes, the leaning tail, the variants, the stops at ten moments and the pushed zero action used scratch scripts that are not in the repository. The numbers of the r6 body come from the same scripts on commit `5394b859`.

## Sources

Norell and Makovicky 1999, the bones and photographs of IGM 100/986 ([American Museum Novitates 3282](https://archive.org/details/importantfeatur3282nore)) · Norell and Makovicky 1997, the foot of IGM 100/985 ([American Museum Novitates 3215](https://archive.org/details/importantfeatur3215nore)) · Barsbold and Osmólska 1999, the skull ([PDF](https://app.pan.pl/archive/published/app44/app44-189.pdf)) · Benson et al. 2014, other femora of the species ([PMC4011683](https://pmc.ncbi.nlm.nih.gov/articles/PMC4011683/)) · Persons and Currie 2016 ([PMC4728391](https://pmc.ncbi.nlm.nih.gov/articles/PMC4728391/)), Dececchi et al. 2020 ([PMC7220109](https://pmc.ncbi.nlm.nih.gov/articles/PMC7220109/)) and Turner et al. 2021, which also describes *Shri devi* ([doi:10.1206/3965.1](https://doi.org/10.1206/3965.1)), all with the printed 238 mm · Xu et al. 2010, *Linheraptor* ([doi:10.11646/zootaxa.2403.1.1](https://doi.org/10.11646/zootaxa.2403.1.1)) · Turner et al. 2012, photographs of the skull of MPC-D 100/25 ([doi:10.1206/748.1](https://doi.org/10.1206/748.1)) · Turner et al. 2007, the quill knobs ([doi:10.1126/science.1145076](https://doi.org/10.1126/science.1145076)) · Macaulay et al. 2023, volume, mass and center of mass ([PMC10033513](https://pmc.ncbi.nlm.nih.gov/articles/PMC10033513/)) · Dececchi and Larsson 2011, mass ([PMC3153453](https://pmc.ncbi.nlm.nih.gov/articles/PMC3153453/)) · Bishop et al. 2018 on posture ([PMC6215443](https://pmc.ncbi.nlm.nih.gov/articles/PMC6215443/)) and on walking birds ([PMC5821450](https://pmc.ncbi.nlm.nih.gov/articles/PMC5821450/)) · Bishop 2019, the raised toe ([PMC6717499](https://pmc.ncbi.nlm.nih.gov/articles/PMC6717499/)) · Senter and Robins 2015, folded arms ([PMC4684415](https://pmc.ncbi.nlm.nih.gov/articles/PMC4684415/)) · Senter et al. 2012, the tail ([PMC3352940](https://pmc.ncbi.nlm.nih.gov/articles/PMC3352940/)) · Wang et al. 2017, the outline of the flesh in a small relative ([PMC5339877](https://pmc.ncbi.nlm.nih.gov/articles/PMC5339877/)) · Grosmougin et al. 2025 ([doi:10.1186/s12862-025-02397-5](https://doi.org/10.1186/s12862-025-02397-5)), Lü and Brusatte 2015 ([doi:10.1038/srep11775](https://doi.org/10.1038/srep11775)) and Kiat and O'Connor 2024 ([PMC10895369](https://pmc.ncbi.nlm.nih.gov/articles/PMC10895369/)), the wing and tail feathers · Kim et al. 2018 ([PMC6237872](https://pmc.ncbi.nlm.nih.gov/articles/PMC6237872/)), Xing et al. 2024 ([PMC11123545](https://pmc.ncbi.nlm.nih.gov/articles/PMC11123545/)) and Mudroch et al. 2011 ([PMC3038851](https://pmc.ncbi.nlm.nih.gov/articles/PMC3038851/)), tracks
