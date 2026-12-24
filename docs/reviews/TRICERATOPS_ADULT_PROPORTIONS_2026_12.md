# Triceratops horridus at adult proportions

**December 24, 2026 · MuJoCo 3.10.0 · physics r2 · visual r2 · policy interface r3**

The anatomical Triceratops is now an adult the size of the Smithsonian mount USNM 4842, which is a composite of about ten animals. It weighs 5,936 kg as before, measures 6.80 m from beak to tail tip, and stands 2.06 m high at the hips and 1.27 m at the shoulders. The previous body, called physics r1 or r1 below, held its shoulders 1.61 m high on forelegs a fifth longer, and its skull measured 24% more from the beak to the far edge of the frill. The new body stands at zero torque from all 40 starts of the project's standing test, at each of its six headings. A scripted controller walks it over level ground at 0.24 m/s and through turns. Knowing the shape of the ground in advance, it also crosses slopes of up to 8° and mounds up to 6 cm high. No policy has trained on it, and nobody has shown that one can be trained. Decision D-D87 in the [recipes plan](../BEHAVIOR_RECIPES_PLAN.md) and note 32 in [`configs/plant_versions.toml`](../../configs/plant_versions.toml) record the change.

![Previous and revised adult Triceratops at the same scale from the side, front and three-quarter, with dots at the centers of the joints. The revised body has a lower shoulder, a smaller head that points down and a tail that hangs](triceratops_horridus_2026_12/anatomy.png)

## What was wrong

**Whole bones served as distances between joints.** A joint's center lies inside the bones that meet there, so most joint centers are closer together than the bones are long. Three of the four distances in the legs of physics r1 were longer than the bones of its reference skeleton RGM.1332500. The fourth, from knee to ankle, was 8 mm shorter than the shin bone.

| Part | Bone of RGM.1332500 | Between joints, physics r1 | Bone of the scanned mount | Between joints, physics r2 |
| --- | ---: | ---: | ---: | ---: |
| Thigh | 1.038 m | 1.045 m | 1.162 m | 0.936 m |
| Shin | 0.720 m | 0.712 m | 0.762 m, with the ankle bones | 0.788 m |
| Upper arm | 0.708 m | 0.740 m | 0.785 m | 0.591 m |
| Forearm (ulna) | 0.628 m | 0.670 m | 0.651 m | 0.573 m |

On the new body the shin is the exception. The knee turns inside the lower end of the thigh bone, 12 cm from the top of the shin bone along the leg and 10 cm above it. The knee and ankle joints are therefore a little further apart than the shin bone is long.

Other parts did not fit the evidence either:

- **Shoulders.** They stood 1.61 m high. The mount is a larger animal than RGM.1332500, with a thigh bone 12% longer, and its forelimb bones reach 1.50 m with a dead straight arm.
- **Head.** It measured 2.39 m from the beak to the far edge of the frill, where the bones give 1.89 m (range 1.65–1.98). It pointed only 6° down, which put the top of the frill 2.96 m above the ground. With the jaw it weighed 696 kg (now 459 kg).
- **Trunk.** Hip and shoulder were 2.26 m apart (now 1.99 m), the two hips 0.96 m (0.74 m), and the two shoulders 1.12 m (0.80 m). The rib cage was 1.58 m wide (1.42 m).
- **Tail.** It ran back almost level, 6° below the horizontal. The last hip vertebrae of the scanned skeleton point its root 17–26° downward, and those of the *T. prorsus* SMA 0401 about 45° (Maganuco et al. 2026).

The [December 10 review](TRICERATOPS_HORRIDUS_ANATOMICAL_REFERENCE.md) had seen part of this. It noted that the upper arm spanned 104.5% of the bone of RGM.1332500 and the thigh 100.7%, that the forearm might be too long, and that the skull was about 19% longer than the one reported for the skeleton "Kelsey". It kept the distances. The height of the hips, the depth of the trunk, the length of the body and the mass already agreed with the evidence.

## Evidence

"Measured" means that a paper, its data or a scan was opened and gives the number, "estimated" that it was scaled, computed or read off a drawing, and "chosen" that no fossil decides it. The range is our own judgment of what the sources allow. For the four distances between the joints of a leg it is the value less 5% and plus 6%. The complete list of measurements is kept with the life-size sculpture of this animal in the [skins repository](https://github.com/mesozoic-labs/mesozoic-skins). It gives the source and range of each measurement and a confidence for each part of the body. It is added there separately.

**The reference animal** is the mounted skeleton in the Smithsonian called "Hatcher", USNM 4842, with its public three-dimensional scan (USNM PAL 500000). It was chosen because it is the only Triceratops whose whole skeleton could be measured in three dimensions. Its thigh bone is 1.162 m long on the scan and 1.15 m in print (Hatcher et al. 1907). Those of one herd of the same species measure 1.00–1.13 m (de Rooij 2024), and that of a very large *T. prorsus* 1.32 m (Maganuco et al. 2026). The mount is a composite of about ten animals. The museum enlarged its skull by 15%, which is undone here.

Several parts of the mount are not bones of this skeleton. The tip of the beak, the front of the snout and the nose horn are plaster, and the end of the tail is restored. The wrist bones are missing. Eleven of the 14 back vertebrae are casts of a single one. Both hands and the fibula were plaster in the mount of 1905. The museum has since replaced plaster parts with casts of real Triceratops bones and does not say from which animal the hands came. The hind feet are casts of another animal's foot. Of the limb bones the right side or the better one is used on both sides.

| Feature of the adult | Value (range) | Basis | Confidence |
| --- | --- | --- | --- |
| Hip to knee, knee to ankle | 0.936 m (0.889–0.992), 0.788 m (0.749–0.835) | Estimated from the scanned bones | High |
| Shoulder to elbow, elbow to wrist | 0.591 m (0.561–0.626), 0.573 m (0.544–0.607) | Estimated from the scanned bones, with a gap of 35 mm for the missing wrist bones | High |
| Hip to shoulder | 1.994 m, 1.830 m ahead and 0.792 m below | Estimated from 14 back vertebrae set 0.1205 m apart, the spacing at which they just clear each other. Together they measure 1.69 m, and those of three mounts 1.68–1.74 m | Medium for the lengths, because 11 of the 14 are copies of one, low for the height of the shoulder |
| Between the two hips, between the two shoulders | 0.74 m, 0.80 m | Estimated from the scan | Not rated |
| Hind leg | Knee 146° (140–155), thigh 11° forward and 9.5° outward, shin 17° back | Chosen near the 151°, 11° and 18° of the computer model of *T. prorsus* SMA 0401 (Maganuco et al. 2026). Those authors turn the thigh about 20° outward, and trackways ask for less | Medium |
| Hip height | 2.06 m (2.00–2.18) | Estimated from the lengths and angles above | Medium |
| Foreleg | Elbow 112° (95–125), upper arm 43° below horizontal and 24° outward | Chosen. The arm of *Chasmosaurus*, laid on a trackway, is bent to 92° in its neutral position and stays within 87–114° over the whole step (Thompson and Holmes 2007). 112° is close to the straightest position of that step, because other authors draw the foreleg nearly upright (see below) | Low |
| Shoulder height | 1.27 m (0.99–1.35) | Chosen: it follows from the pose of the foreleg. It is 0.62 of the hip height. Published models have 0.50, 0.52 and 0.605, read off their figures | Low |
| Skull, beak to the far edge of the frill | 1.89 m (1.65–1.98) | The scan without its enlargement. The same skull is printed with 1.88 m (measured, Hatcher et al. 1907) | High |
| Width of the frill | 1.36 m (1.31–1.50) | The scan without its enlargement. Printed: 1.31 m (measured, same source) | High |
| Tilt of the head | Upper tooth row 30° beak-down (10–45) | Chosen. Hatcher et al. 1907 print that the joint between skull and neck is in its middle position when the muzzle is 0.51 m lower than on the mount of 1905. From this we compute 29–35°. The inner ear points to 35–45° (Sakagami and Kawabe 2020), which is a weak guide. The drawing of SMA 0401 shows about 50° (Maganuco et al. 2026), which is outside our range. The lower end of the range has no source of its own | Low |
| Top of the frill above the ground | 2.24 m (2.12–2.27) | Estimated from the skull and the tilt | Low, like the tilt |
| Brow horns | 0.91 m long (0.805–1.05), tips 0.756 m apart (0.50–0.85) | Chosen: a bony core of 0.70 m (measured, Hatcher et al. 1907) with a horn sheath 1.3 times as long. The direction is the middle of six skulls | High for the core, medium for the direction, low for the sheath |
| Nose horn | 0.165 m (0.11–0.19) | Estimated from cores of 0.11–0.14 m and a sheath | Medium |
| Beak to tail tip, straight | 6.79 m (6.6–7.4) | Estimated from the parts, with the head at 30° | Not rated |
| Tail along its curve | 2.59 m (2.2–2.8), 24° down at the root, then 41° | Estimated with the 46 vertebrae of a complete *Centrosaurus* (Brown 1917). The droop is chosen. At the root it follows the last hip vertebrae of the scanned skeleton (17–26°), because the hips of the model are those of this skeleton. SMA 0401 has about 45° at the root in the text and 38° further back in the drawing (Maganuco et al. 2026) | Medium for the length, low for the droop |
| Back and belly above the ground | 2.63 m (2.50–2.75), 0.79 m (0.75–0.92) | The back is estimated from spines at 2.58 m and 5 cm of skin. The belly is chosen between two published outlines | High for the back, low for the belly |
| Width of the rib cage | 1.43 m (1.27–1.69) | Chosen: 1.22 m over the ribs of the scan (1.15–1.45) and flesh | Medium |
| Hind foot, length × width | 0.548 × 0.488 m (0.48–0.65 × 0.45–0.60) | Estimated from the scan and from tracks (Bell et al. 2025). The scanned foot is a cast from another animal | Medium for the bones, low for the pad |
| Hand, length × width | 0.384 × 0.462 m (0.27–0.48 × 0.36–0.49) | Chosen around the scanned fingers, which are casts from an animal that is not named. No description of a hand print could be opened | Medium for the bones, low for the pad |
| Body mass | 5.6–6.0 t | Estimated: 5.9–6.0 m³ at 950–1,000 kg/m³. The densities of Dempsey et al. 2025 give 5.4 t, and 1,050 kg/m³ gives 6.3 t. Published models of this skeleton give 5.3–10.0 t, with 6.6 and 8.3 t preferred, and the girth of its leg bones 11.6 t (Dempsey et al. 2025) | Not rated. The outline is lean |
| Center of mass | 0.83 m ahead of the hips (0.75–1.05), 0.55 m below (0.40–0.65) | Estimated from the same outline. Dempsey et al. 2025 give 0.91 and 0.55 m, or 1.07 m ahead, outside this range, with their isometric scaling | Not rated |

The pose of the foreleg is the least certain choice. Paul and Christiansen (2000), of which only the abstract could be read, argue for a nearly upright foreleg, Thompson and Holmes (2007) for a half-bent one and Maganuco et al. (2026) for a partly sprawling one. The pose used here lies between them. With the upper arm 25–30° below the horizontal the shoulders would stand 1.13–1.18 m high.

Many works could not be opened for this review. Two of them bear on the foreleg, the least certain choice: Johnson and Ostrom 1995 on the arm of *Torosaurus*, and Fujiwara and Hutchinson 2012 on the leverage of the elbow. Among the others are Lockley and Hunt 1995 on trackways, Ostrom and Wellnhofer 1986 and Forster 1996 on the skull, Christiansen and Paul 2001 on the strength of the leg bones and Happ 2010 on the horns. Eight works were read as abstracts only, among them Fujiwara 2009 on the hand, Paul and Christiansen 2000, and Horner and Goodwin 2006 and Scannella et al. 2014 on the growth of the skull. No source was found for the joint ranges of the neck, jaw, knee, ankle and tail, so the model's ranges there are chosen. Nothing is known about the colors.

## Scale and pose

The model is life size. Its mass stays at 5,936 kg, so forces and rewards in body weights keep their meaning. The volumes of the evidence's outline divide it among the parts. The densities are our own choice: 1,050 kg/m³ for flesh with its bones and 2,000 kg/m³ for the bony frill and the horns. The trunk with its lungs gets what is left, 945 kg/m³.

In the home pose the shoulders are 343 mm lower than on r1. Counted first, the shorter foreleg accounts for 213 mm of this, and its more bent pose then for 130 mm. In the other order they account for 178 mm and 165 mm.

Four things depart from the evidence on purpose:

- **Edges of the soles.** They are lifted, most at the outer side of the hand, because a foot rolls over its pads in the walk and no joint turns it sideways. At a height of 8 mm the hand is 0.24 m wide, where the evidence has 0.46 m, and the hind foot 0.28 m instead of 0.49 m. At 15 mm they are 0.38 and 0.44 m wide. The pads that carry the weight are 0.37 and 0.42 m wide.
- **Belly line at the root of the tail.** It hangs up to 86 mm lower than in the evidence. The evidence rises steeply there, and an existing test limits how sharply the hide may bend.
- **Bony points.** The hip bone, shoulder blade, elbow and knee stand out more than in the evidence's outline, because its own bones would otherwise lie outside the skin. The face covers the scanned skull for the same reason. Only the scanned frill lies partly outside the model, its rear side by up to 4 cm. The cast is thicker there than the bone of another frill, YPM 1823, for which about 10 mm in the hollows and about 30 mm at the rear collar are printed (Longrich and Field 2012). The model follows these.
- **Joint ranges.** Some go beyond the ranges chosen in the evidence. The neck turns up by 24° (evidence 10°) and to each side by 28° (25°). The knee bends to an inner angle of 80° (120°), and the ankle opens to 164° (150°). The tail as a whole swings 54° to each side (30°) and 45° up and down (10°). These ranges were kept from r1 or are close to those of r1. They leave a policy room to recover from a push.

[`test_adult_proportions.py`](../../environments/triceratops_horridus/tests/test_adult_proportions.py) holds the model's joint centers, leg angles, soles and visible outline to the evidence. A later change to them starts from new evidence. It holds the total mass, the densities and the center of mass to the model's own choices, and checks that the mass and the center of mass lie inside the evidence's ranges. It also checks that the skin covers the bones, that every hoof stands out of its foot, and that the shapes that touch the ground agree with the visible animal.

## What changed

| Model in the home pose | Physics r1 | Physics r2 |
| --- | ---: | ---: |
| Mass | 5,936 kg | 5,936 kg |
| Hip / shoulder height | 2.026 / 1.610 m | 2.059 / 1.267 m |
| Beak to tail tip / with the horns | 7.129 / 7.186 m | 6.798 / 7.139 m |
| Hip to shoulder | 2.260 m | 1.994 m |
| Between the hips / between the shoulders | 0.960 / 1.120 m | 0.740 / 0.800 m |
| Knee / elbow angle | 139 / 131° | 146 / 112° |
| Axis of the head below horizontal | 6° | 30° |
| Beak to the far edge of the frill | 2.391 m | 1.930 m |
| Frill width / top above the ground | 1.562 / 2.955 m | 1.381 / 2.255 m |
| Tips of the brow horns apart / ahead of the beak | 0.993 / 0.057 m | 0.757 / 0.341 m |
| Neck joint to skull joint | 0.660 m | 0.921 m |
| Back above the shoulders / above the hips | 2.580 / 2.797 m | 2.169 / 2.593 m |
| Rib cage width / trunk depth between the girdles | 1.580 / 1.693 m | 1.422 / 1.744 m |
| Tail from its first joint, horizontal | 2.664 m | 2.291 m |
| Pads of a forefoot / hind foot, length × width | 0.445 × 0.357 / 0.529 × 0.400 m | 0.389 × 0.370 / 0.533 × 0.423 m |
| Forefoot / hind foot turned outward | 22 / 5° | 24 / 15° |
| Middle of a fore / hind sole from the midline | 0.613 / 0.553 m | 0.490 / 0.412 m |
| Mass of trunk / neck / head with jaw / tail | 3,310 / 251 / 696 / 359 kg | 3,482 / 441 / 459 / 272 kg |
| Mass of each foreleg / hind leg | 279 / 381 kg | 157 / 484 kg |
| Center of mass ahead of the hips / above the ground | 1.217 / 1.749 m | 0.830 / 1.530 m |
| Beak / tail above the ground, lowest point in the home pose | 1.60 / 1.34 m | 0.66 / 0.85 m |
| The same at rest without torque | 1.31 / 1.36 m | 0.50 / 0.77 m |

Both columns were measured with the same scripts. The December 10 review has 2.37 m from the beak to the far edge of the frill of r1. Its script started at the point of the beak that lay furthest forward in the room, and the present one starts at the point furthest forward along the head. The visible skull is 4 cm longer and 2 cm wider than the evidence's, because the evidence measures bone and the model adds the horn of the beak and the skin of the frill. The pads of a forefoot are narrower than the evidence's hand, because fingers IV and V carry no weight.

The joints, motors, sensors, 71 observations and 26 actions are the same in number, order and meaning. The policy interface moves to r3 because the contact volumes under the feet changed. The joint ranges follow the new home pose. Elbow and knee still reach inner angles of 77–150° and 80–156° (r1 78–148° and 81–163°).

The visible skin is built in this repository by [`build_surface.py`](../../examples/triceratops_horridus/build_surface.py) from the evidence's outline, with 34,718 triangles (r1 32,660). (The T. rex wears a skin that was sculpted in Blender, from the skins repository.) The outlines of model and evidence share 97.9% of the area that they cover together in side view and 96.9% from above. The skin has no mass. The skin of the neck ends inside the frill and moves with it, so the neck does not come through when the head is raised. Both bodies are shown side by side [standing](triceratops_horridus_2026_12/matched_standing.webp), [in mid-stride](triceratops_horridus_2026_12/matched_mid-stride.webp) and [from close by](triceratops_horridus_2026_12/matched_details.webp).

The contact shapes follow the visible animal. Three pads carry each foot. Every part above the feet, from the beak and the horns to the tip of the tail, has the smallest convex shape that encloses it, because on level ground such a shape touches down exactly when the part does. The ellipsoids and capsules that carry the mass touch nothing, except those inside the feet. In 80 poses, each lowered to the ground in 1,500 directions, the visible animal without its feet was at most 25 mm in the ground when the first shape touched it. The toes and the skin around the wrist and the ankle have no contact shape. Counted with them, the animal was up to 188 mm in the ground (92 mm in the home pose). On r1 the shapes of the mass served as contact shapes too. The logs name the part that ended an episode on the ground: `head_contact`, `tail_contact`, or `body_contact` for any other.

Training has four stages: Hold (stand for ten seconds), Recover (stay up after pushes), Locomote (walk at a commanded speed in a commanded direction) and Follow (keep up with changing commands). These settings changed:

- **Height range.** An episode ends when the trunk frame leaves 0.83–2.43 m (r1 1.0–2.6 m), because the frame stands 1.66 m high (1.83 m).
- **Tracking window.** Speed is averaged over 2.46 s (2.4 s), one stride of the scripted walk.
- **Settling limit of Hold.** The largest force on the ground from 0.1 to 0.75 s after a start may reach 1.54 body weights (1.4). The feet of the new body land slightly later, so the end of the first landing falls into that interval. The limit is 1.15 times the largest value of the 40 starts of the standing test, rounded up, the rule already used for Brachiosaurus and Dibothrosuchus. With the old limit one of 80 further starts would fail.

The commands (0.13–0.26 m/s), the reward weights, the 0.18 m width of the height reward, the reward floor of Hold and its other limits, and the terrain recipes are unchanged. At zero torque in Hold the trunk stays within 11 mm of its home height, so a width scaled with the height of the trunk (0.163 m) would change that reward by less than 0.1%.

## Springs and motors

| | Physics r1 | Physics r2 | Reason |
| --- | ---: | ---: | --- |
| Elbow motors | 21,000 N·m | 32,000 N·m | The scripted walk asks this of the bent arm |
| Wrist motors | 12,000 N·m | 18,000 N·m | The same |
| Neck pitch motor | 18,500 N·m | 29,000 N·m | The skull joint lies 0.92 m from the neck joint (0.66 m) |
| Neck pitch spring / damping | 53,000 N·m/rad / 3,900 N·m·s/rad | 84,000 / 5,200 | The same |
| Shoulder abduction springs / damping | 115,000 / 5,900 | 71,000 / 3,650 | The shoulders stand at 0.79 of their old height |

All other motors, springs and dampings are unchanged. All of them are engineering choices. No measurement of a living or fossil animal stands behind them, so the model does not estimate the muscle force or top speed of the animal.

Two contact settings changed as well. The contact shapes have a margin of 0.001 mm, so that all twelve pads count as touching the ground in the home pose. Without it Recover could not compute the area of support. The tolerance of MuJoCo's collision solver goes from 1e-6 to 1e-8, because the normal between a pad and a mound came out reversed in 33 of 1,843,115 sampled contacts at 1e-6 and in none at 1e-8.

## Standing at zero torque

The motors give no torque in these trials. Springs in the joints hold the animal.

| Zero torque | Physics r1 | Physics r2 |
| --- | ---: | ---: |
| Starts that pass every Hold criterion at all six headings, seeds 3042–3081 | 40 of 40 | 40 of 40 |
| The same, 80 further starts (seeds 3082–3161) | 80 of 80 | 80 of 80 |
| Least load on a foot (limit 16% of the weight) | 22.1 / 21.7% | 24.0 / 23.7% |
| Least share of a foot's pads that carry load (limit 40%) | 48 / 43% | 66 / 65% |
| Greatest drift (limit 25 mm) | 10.4 / 10.3 mm | 9.8 / 14.1 mm |
| Greatest force while settling, body weights | 1.12 / 1.15 (limit 1.4) | 1.33 / 1.40 (limit 1.54) |
| Greatest change of heading (limit 25°) | 0.9 / 1.5° | 1.3 / 1.9° |
| Hold reward | 1499.09 ± 0.06 | 1498.54 ± 0.05 |
| Locomote reward | 1681.27 ± 631.57 | 1680.28 ± 629.03 |
| Recover reward, with pushes | 1241.3 ± 298.3 | 1102.4 ± 330.4 |
| Starts left standing under these pushes | 20 of 40 | 14 of 40 |
| Weight on the forefeet | 54.8% | 49.5% |
| Undisturbed for 60 s: drift / greatest tilt | 6.4 mm / 0.03° | 11.3 mm / 0.34° |

In the rows with two values the first is the worst of seeds 3042–3081 and the second the worst of seeds 3082–3161. All starts have a reset noise of 0.02.

- From 12 starts with the joints, the trunk and all speeds disturbed, both bodies come to rest and stay up. The new one takes 1.88–3.33 s (r1 2.11–3.26 s) and drifts at most 127 mm (155 mm).
- Recover derives pushes of 42,995 N for 0.2 s (r1 50,493 N) from the area of support, which is smaller now. The new body falls under them on 26 of 40 starts (r1 20). It tilts too far 22 times, and four times a part other than a foot touches the ground. Recovering therefore takes a policy.

Several things got worse, among them:

- The force while settling and the drift on the further starts are larger, as the table shows. In 60 s without a disturbance the animal drifts 11.3 mm and tilts by 0.34° (r1 6.4 mm and 0.03°).
- Under the pushes of Recover 14 of 40 starts stay up (r1 20).
- In the level walk the center of mass goes further outside the support, and the heading and the tilt of the trunk vary more ([below](#reference-walk)).
- The beak and the tail are nearer to the ground. At rest the neck and the tail sink, until the beak is 0.50 m and the tail 0.77 m above it. The head then points 36° down instead of 30°, which is still inside its range of 10–45°. On r1 the beak came to rest at 1.31 m and the tail at 1.36 m. An episode ends when either touches the ground. With every motor held near 90% of its limit in a random direction for 2 s, after 3 s of mild noise, it still stands in 12 of 40 trials (r1 38). In 15 the head touches the ground, in 10 the tail, and in 3 the trunk tilts too far. Independent random commands on every motor do less. At a standard deviation of 0.2, where PPO starts, and at 0.5 all 40 Hold episodes last to the end on both bodies, and at 1.0 38 of them do (r1 40).

## Reference walk

![Touchdowns of the forefeet and hind feet in twelve strides of the level walk, seen from above, and the share of the body weight on each foot over three strides](triceratops_horridus_2026_12/footfalls.png)

The scripted walk plans where each foot lands, divides the weight among the loaded feet and sends torques to the 16 leg motors every 10 ms. It tests the body. It is not a trained policy.

| Level walk, 12 strides | r1 body | r2 body | Evidence |
| --- | ---: | ---: | --- |
| Speed (must exceed 0.23 m/s) | 0.259 m/s | 0.243 m/s | About 0.6 m/s (0.35–1.0), chosen |
| Stride | 0.62 m | 0.60 m | 1.65 m (1.4–2.4), chosen |
| Stride time | 2.40 s | 2.46 s | 2.8 s (2.4–4), chosen |
| Share of the stride that a foot is down | 80% | 83% | 78% (74–82), chosen |
| Between the tracks of the forefeet / hind feet | 1.21 / 1.10 m | 0.88 / 0.70 m | 0.76–0.90 / 0.60–0.70 m, chosen |
| Weight on the forefeet | 50% | 47% | 42–58% standing, estimated |
| Center of mass inside the support | 97.9% of the time | 95.9% | |
| Furthest outside it (limit 60 mm) | 13 mm | 24 mm | |
| Mean sliding speed of the loaded pads (limit 30 mm/s) | 14 mm/s | 14 mm/s | |
| Leg motors at their limit, share of the time (limit 7%) | 3.1% | 4.5% | |
| Busiest motor, a wrist (limit 25%) | 12% | 16% | |
| Lowest peak height of a swing (limit 18 mm) | 33 mm | 32 mm | |
| Greatest change of heading / tilt of the trunk | 1.5 / 0.2° | 4.6 / 0.7° | |

On both bodies three or four feet carry weight all the time. The feet land in the order left hind, left fore, right hind, right fore, as in walking elephants (Hutchinson et al. 2006). Over 40 strides the new body walks 23.96 m at the same speed and drifts 6 cm to the side.

The main changes to the constants of the walk:

| Constant | r1 body | r2 body |
| --- | ---: | ---: |
| Planned stride / time | 0.65 m / 2.40 s | 0.63 m / 2.46 s |
| Planned share of the stride that a foot is down | 0.76 | 0.79 |
| Touchdown of the left / right forefoot within the stride | 0.25 / 0.75 | 0.24 / 0.74 |
| Shift of the trunk to each side | 0.145 m | 0.09 m |
| Extra shift in a turn of 5 m radius | 0.015 m | None |
| Start of the shift, share of the stride after the touchdown of the right hind foot | 0.045 | 0 |
| Movement of the trunk back and forth, twice per stride | None | 0.035 m |
| First step: forefeet / hind feet inward, hind feet back | None | 0.045 / 0.060 m, 0.035 m |
| Point where the weight is taken to act on a sole | Its center | 0.1 m behind it |
| Damping gain of the joint control | 1,000 N·m·s/rad | 2,000 N·m·s/rad |

The planned foot height, 0.045 m, and the stiffness gain stay. On slopes and mounds the feet follow the height of the ground by 0.9 instead of 0.8 of its differences. The feet move forward on steep descents three times as far as before, and no longer back on climbs. On a bank they move downhill under the weight, the animal crouches a little and the hind feet step uphill. All constants are in [`reference_walk.py`](../../examples/triceratops_horridus/reference_walk.py) and [`terrain_walk.py`](../../examples/triceratops_horridus/terrain_walk.py).

Three faults that dropped a foot or folded a leg on the mounds were found and removed. The planned share of the weight jumped at each touchdown and now passes through a filter with a time constant of 0.05 s. The contact normals described [above](#springs-and-motors) came out reversed. The leg angles could leave the joint ranges, which bent a nearly straight knee backward.

Its limits:

- **Speed and stride.** The walk is less than half as fast as the 0.6 m/s that the evidence assumes for a natural walk, in strides a little more than a third as long. Such a walk has not been tried on this body.
- **Forefeet.** They roll outward by up to 7° under load (r1 6°), because no joint turns the hand sideways. On the cross slopes of 5° it is up to 15° (r1 9°), and the visible foot reaches up to 10 mm into the ground there. On r1 it was up to 14 mm during the first steps and up to 2 mm after them.
- **Motors.** On the level the leg motors are at their limits for 4.5% of the time (r1 3.1%). The share is higher than on r1 in the turns, on the 5° descent, on the 3° cross slope with its left side high and on both mound courses, and lower on the other six courses. The wrists come first on both bodies, with 16 and 11% on the level (r1 11 and 12%). The hip pitch and knee motors of the hind legs never reached their limits on r1 and now do so for 7–11% of the time.
- **Commands.** The walk has one pace and does not follow the commands of Locomote. The fastest of these, 0.26 m/s, is 7% faster than the walk.

## Turns, slopes and mounds

| Turn of 5 m radius | r1, left / right | r2, left / right |
| --- | ---: | ---: |
| Change of heading (80–105° allowed) | 91.1 / 90.1° | 88.5 / 88.8° |
| Greatest distance from the path (limit 0.40 m) | 0.31 / 0.30 m | 0.17 / 0.16 m |
| Furthest that the center of mass leaves the support (limit 90 mm) | 35 / 35 mm | 31 / 31 mm |
| Least distance of a sole from the midline of the trunk (limit 0.25 m) | 0.362 / 0.358 m | 0.268 / 0.256 m |
| Leg motors at their limit (limit 7.5%) | 4.1 / 4.0% | 5.8 / 5.7% |
| Lowest peak height of a swing (limit 18 mm) | 29 / 29 mm | 30 / 31 mm |

On slopes and mounds the walk knows the shape of the ground in advance. All ten courses pass their limits on both bodies.

| Course, r1 → r2 | Speed, m/s | Drift to the side, m (limit 0.45) | Center of mass furthest outside the support, mm (limit 120) | Motors at their limit (limit 10%) | Lowest peak height of a swing, mm (limit 10) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uphill 5° | 0.244 → 0.231 | 0.28 → 0.20 | 47 → 70 | 5.1 → 4.7% | 44 → 33 |
| Downhill 5° | 0.268 → 0.253 | 0.21 → 0.23 | 69 → 81 | 3.9 → 4.3% | 43 → 36 |
| Cross slope 3°, left side high | 0.258 → 0.240 | 0.26 → 0.24 | 84 → 31 | 4.4 → 5.1% | 42 → 29 |
| Cross slope 3°, right side high | 0.258 → 0.238 | 0.26 → 0.19 | 83 → 74 | 4.4 → 4.4% | 42 → 32 |
| Seven mounds | 0.261 → 0.240 | 0.31 → 0.27 | 53 → 80 | 5.2 → 6.4% | 31 → 21 |
| Seven mounds, mirrored | 0.257 → 0.239 | 0.34 → 0.23 | 76 → 55 | 5.2 → 6.0% | 32 → 15 |
| Uphill 8° | 0.235 → 0.224 | 0.28 → 0.16 | 92 → always inside | 7.5 → 4.9% | 42 → 31 |
| Downhill 8° | 0.275 → 0.262 | 0.27 → 0.23 | 118 → 110 | 4.0 → 3.9% | 40 → 33 |
| Cross slope 5°, left side high | 0.246 → 0.235 | 0.33 → 0.26 | 92 → 81 | 8.8 → 6.8% | 31 → 32 |
| Cross slope 5°, right side high | 0.246 → 0.238 | 0.25 → 0.23 | 85 → 83 | 9.4 → 6.7% | 34 → 32 |

- The mounds are 3.5–6.0 cm high. On the first mound course a foot of the new body loses its load and takes it up again without a full step once, on the mirrored one three times (r1 four and five times). Five times per foot are allowed.
- The walk for level ground, which does not know the slope, still passes the four gentler slopes. It fails both mound courses.
- With a floor friction of 0.65 and 1.05 (0.90 is standard) the new body walks at 0.247 and 0.239 m/s, with three or four feet loaded all the time.
- With every mass raised to a total of 6,586 or 8,344 kg, the two masses preferred by Dempsey et al. 2025, it walks at 0.244 and 0.245 m/s. The leg motors are at their limit for 4.6 and 4.9% of the time.
- The walk bears small changes better than before. Its constants and the elbow and wrist motors were changed at random by small amounts, for example 4 mm of stride, 2 mm of foot height and 0.02 s of stride time (standard deviations). Of 30 such versions, 26 pass the level walk, both turns and all ten courses. The old walk on the old body managed 3 of 30. The four that fail keep walking. Two of them miss the smallest allowed distance of 25 cm between a sole and the midline of the trunk in the right turn by less than 2 mm. In one the center of mass passes 24 cm outside the contact points on the mounds, where 12 cm are allowed. In one a foot gives up and takes up its load seven times without a step on a cross slope of 5°, where five are allowed. The shift of the trunk and the wrist motors had been chosen with the help of 15 other versions, which are not counted here. Of those, 14 pass on the new body and 2 on the old one.

Pictures of the turns and mounds are in the [example's guide](../../examples/triceratops_horridus/README.md).

## Limits and open points

- **Pose of the foreleg.** The sources disagree on how far the elbows stood out and how much they were bent. The height of the shoulders depends on it.
- **Tilt of the head.** It is chosen between 10° and 45°. With the evidence's skull, 10° would put the top of the frill at 2.12 m and the lower jaw at 0.90 m, and 45° at 2.27 m and 0.52 m.
- **Mass.** The outline is that of a lean animal, near the lower end of the published range. A mass of 6.6 or 8.3 t would change the feet, the springs and the motors.
- **Natural walk.** The evidence assumes strides of 1.65 m at about 0.6 m/s. They were not tried.
- **Smallest reserves of the scripted walk.** In the right turn a sole comes within 0.256 m of the trunk's midline, where 0.25 m is the limit. The level walk must be faster than 0.23 m/s. It reaches 0.243 m/s, and 0.239 m/s at a floor friction of 1.05. On the 8° descent the center of mass leaves the support by 110 mm of the 120 mm allowed.
- **Joint ranges.** Those of the neck, jaw, knee, ankle and tail are chosen, because no source was found. Some are wider than the evidence's own choice ([above](#scale-and-pose)).
- **Skin.** The skin of the face and that of the lower jaw are two surfaces. When the mouth opens by about 5° or more, the rim of the jaw stands out from the cheek, by up to 17 mm at the corner of the mouth and up to 37 mm at its front end. A dark line then shows behind the cheek horn. With the mouth closed neither can be seen.
- **Simplified bones.** The rods and ellipsoids that stand for the bones inside the body (viewer group 4, hidden unless switched on) are a rough guide and were not narrowed with the body. The ellipsoid of the skull stands up to 16 cm out of the head, the shoulder blades up to 9 cm and the hip bones up to 7 cm out of the trunk. They have no mass and touch nothing.

## What has not been trained

Every checkpoint from physics r1 is refused on this body, and nothing has trained on it. On r1 only two short trials of the training notebook were recorded (PPO for 4,096 steps and SAC for 11,024), and no checkpoint of the animal was certified. Hold comes first, then Recover and Locomote ([session plan](../NEXT_STEPS.md#3-recommended-training-sessions)). The settings for PPO and SAC are unchanged. Whether a policy learns to stand, recover or walk here is untested.

## Reproduction

Run these from the repository root.

```bash
python -m pytest environments/triceratops_horridus/tests/test_adult_proportions.py environments/shared/tests/test_triceratops_reference.py
python -m examples.triceratops_horridus.measure_proportions
python -m environments.shared.scripts.stance_gate_report --species triceratops_horridus --embodiment anatomical --zero-action
python -m environments.shared.scripts.stance_gate_report --species triceratops_horridus --embodiment anatomical --zero-action --seed 3082 --episodes 80
python -m environments.shared.scripts.zero_action_baseline --model-id triceratops_horridus anatomical --episodes 40
python -m environments.shared.scripts.zero_action_baseline --model-id triceratops_horridus anatomical --episodes 40 --stage 2
python -m examples.triceratops_horridus.check_recovery
python -m examples.triceratops_horridus.check_anatomy
python -m examples.triceratops_horridus.check_anatomy --cycles 40
python -m examples.triceratops_horridus.check_turns
python -m examples.triceratops_horridus.check_terrain
python -m examples.triceratops_horridus.check_terrain --course uphill_8deg --course downhill_8deg --course cross_left_5deg --course cross_right_5deg
```

`check_anatomy` also takes `--friction` and `--total-mass-kg`, and `check_terrain --baseline` runs the walk for level ground. The results of the current body are in [`validation.json`](../../examples/triceratops_horridus/validation.json), [`course_validation.json`](../../examples/triceratops_horridus/course_validation.json) and [`review_trials.json`](../../examples/triceratops_horridus/review_trials.json). `python -m examples.triceratops_horridus.build_surface` rebuilds the skin, and [`render_review.py`](../../examples/triceratops_horridus/render_review.py) draws the figures. The pushed zero torque, the noise and motor trials, the heights at rest, the contact shapes in the 80 poses, the widths of the soles, the shares of the outline, the visible feet on the cross slopes, the roll of the forefeet, the count of reversed normals and the changed versions of the walk used scratch scripts that are not in the repository. The numbers of the r1 body come from the same trials on commit `5394b859`. Its dimensions were measured with the present `measure_proportions` on the model file of that commit.

## Sources

Hatcher, Marsh and Lull 1907, bones, skulls and the mount of 1905 ([USGS Monograph 49](https://archive.org/details/ceratopsia00hatc)) · Smithsonian scan of the mount, USNM PAL 500000 ([3d.si.edu](https://3d.si.edu/object/3d/triceratops-horridus-marsh-1889%3Ad8c623be-4ebc-11ea-b77f-2e728ce88125)) · Gilmore 1905, the mount ([archive.org](https://archive.org/details/biostor-79027)) · de Rooij 2024, RGM.1332500 and its herd ([thesis](http://hdl.handle.net/1874/437182)) · Dempsey et al. 2025, volumes, masses and center of mass ([PMC12407065](https://pmc.ncbi.nlm.nih.gov/articles/PMC12407065/)) · Maganuco et al. 2026, *T. prorsus* SMA 0401 ([doi:10.3897/sjp.145.209325](https://doi.org/10.3897/sjp.145.209325)) · Thompson and Holmes 2007, the foreleg of *Chasmosaurus* ([Palaeontologia Electronica](https://palaeo-electronica.org/2007_1/step/)) · Paul and Christiansen 2000, the foreleg, abstract only (Paleobiology 26:450–465) · Senter and Robins 2015, the shoulder blade ([doi:10.1371/journal.pone.0144036](https://doi.org/10.1371/journal.pone.0144036)) · Brown 1917, a complete *Centrosaurus* (Bulletin of the American Museum of Natural History 37:281–306) · Osborn 1933, another mount ([archive.org](https://archive.org/details/mountedskeletonno65osbo)) · Brown 2017, horn sheaths ([doi:10.7717/peerj.4066](https://doi.org/10.7717/peerj.4066)) · Longrich and Field 2012, the thickness of the frill ([doi:10.1371/journal.pone.0032623](https://doi.org/10.1371/journal.pone.0032623)) · Sakagami and Kawabe 2020, the inner ear ([doi:10.7717/peerj.9888](https://doi.org/10.7717/peerj.9888)) · Theurer et al. 2026, the foot ([doi:10.1371/journal.pone.0353362](https://doi.org/10.1371/journal.pone.0353362)) · Bell et al. 2025, tracks ([doi:10.1371/journal.pone.0324913](https://doi.org/10.1371/journal.pone.0324913)) · Bell et al. 2022, the skin ([doi:10.1038/s42003-022-03749-3](https://doi.org/10.1038/s42003-022-03749-3)) · Hutchinson et al. 2006, walking elephants ([doi:10.1242/jeb.02443](https://doi.org/10.1242/jeb.02443)) · Fujiwara 2009, the hand ([doi:10.1671/039.029.0406](https://doi.org/10.1671/039.029.0406))
