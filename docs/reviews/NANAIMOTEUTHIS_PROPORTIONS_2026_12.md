# Nanaimoteuthis haggarti at the proportions of living finned octopuses

**December 23, 2026 · MuJoCo 3.10.0 · experimental swimmer without a plant revision**

The 8 m swimmer has a new body. Only lower jaws of this animal have been found, so its shape now follows the living finned octopuses it is grouped with. The mantle runs into the head without a waist, eight arms trail together in four mirrored pairs, and the web reaches almost to the arm tips. The simulated animal weighs 3,162 kg (2,842 kg before), swims 2.54 m in its 12 s straight trial (2.12 m) and turns 11.0° (9.9°). The scripted steering controller still holds all 60 of its test goals. No policy has trained on this body yet. Decision D-D88 in the [recipes plan](../BEHAVIOR_RECIPES_PLAN.md) records the change.

![Previous and revised body at one scale, from the side and from above, under the outline estimated from living finned octopuses](nanaimoteuthis_haggarti_2026_12/anatomy.png)

## What is known and what is not

*N. haggarti* lived about 86 to 72 million years ago. It and its relative *N. jeletzkyi* are known from 27 lower jaws from Japan and Vancouver Island (Ikegami et al. 2026). The largest, KMNH IvP 902,001 from Hokkaido, is 90 mm long along its crest and about 87 mm wide (Tanabe et al. 2015). No arm, fin, web, sucker, eye, skin or upper jaw has been described. Every body measurement below comes from living finned octopuses 0.1 to 1.7 m long and was scaled up, so none can be better than an estimate for this animal. Nobody knows how it held its arms, how it swam or what it weighed.

Three things are choices.

- **Size.** The model is 8.0 m long from the mantle tip to the longest arm tip, as before. The paper gives 6.6 to 18.6 m. Its authors read one jaw against 12 living species, and each species gives a different length.
- **Build.** The paper places the animal in the long-bodied group of finned octopuses. Four living families belong to this group, and they differ in build. Two of these builds were compared for the model. It follows *Cirrothauma magna*, called build A here: a web almost to the arm tips, long thread-like cirri and small suckers. Build B is the muscular *Cirroctopus*, with a web about half as deep, short cirri and larger suckers. The fossils do not decide between them. Build A needs less enlargement. The largest measured *C. magna* was 1.70 m long, so 8 m is 4.7 times its length. The largest *Cirroctopus* with a published total length was 0.49 m long, which makes it 16 times. The authors of the paper conclude from the heavy wear of the jaws that the animal often crushed hard shells and bones. In our view that suits the muscular build better, so build B is as defensible.
- **Pose.** Living animals glide with the arms together and the web shut around them. They also open the crown into an umbrella. The model keeps the closed pose and cannot open.

## What was wrong

Eight features of the earlier body (commit `5394b859`) disagree with living finned octopuses.

- **Waist.** Behind a mantle 1.15 m wide the body narrowed to 0.78 m and widened again to 1.06 m at the head. No long-bodied finned octopus traced has a neck. The descriptions report none or only a weak constriction (O'Shea 1999).
- **Mouth.** It lay 2.62 m behind the mantle tip. An animal of this length would have it at about 2.19 m (1.9 to 2.5 m).
- **Eyes.** Their openings were 0.24 m long and sat 0.13 m above the middle of the head. The estimate is an upright oval of 0.125 × 0.165 m, 0.03 m above the middle (−0.05 to 0.10 m).
- **Arms on the midlines.** The arms stood every 45° from the top, one on the upper midline and one on the lower. In living finned octopuses a sector of the web lies there, and the arms form four mirrored pairs.
- **Open crown.** Long and curled arms alternated in a crown 2.78 m wide and 2.76 m high while the animal swam forward.
- **Short web.** In the middle of each sector the web ended 1.2 m from the mouth. *C. magna* enlarged to 8 m has 4.1 to 5.2 m.
- **Suckers and cirri.** Each arm carried 27 suckers up to 235 mm across and 27 pairs of cirri. The estimate is 73 suckers up to 70 mm and 59 pairs.
- **Weight in the wrong place.** The simulated mantle and head held 1.62 m³ and the eight arms 0.99 m³. The estimates are 1.28 and 1.66 m³.

The arm lengths, the width and height of the mantle and the width of the fins were inside their ranges. They moved to the best estimate along with the rest. The fins were slightly too short, 0.93 m clear of the body. The simulated fins did not lean toward the arms, and the drawn ones leaned by 6°.

## Evidence

"Estimated" means scaled from a living relative, read off a picture or computed. "Chosen" means that nothing settles the value. No value of the body is measured, because no body is preserved. The full list, with the source and the check of each entry, will be kept with the sculpted animal in the [skins repository](https://github.com/mesozoic-labs/mesozoic-skins).

| Feature of the 8 m animal | Value | Range | Basis |
| --- | --- | --- | --- |
| Total length | 8.0 m | 6.6–18.6 m | Chosen. The range is the paper's, from one jaw and 12 living species (Ikegami et al. 2026) |
| Mantle tip to eyes | 1.905 m | 1.6–2.3 m | Estimated. Total length divided by 4.2, the ratio of the same paper |
| Mantle tip to mouth | 2.19 m | 1.9–2.5 m | Estimated. 1.15 mantle lengths, between 0.98 in a fresh and 1.29 to 1.51 in preserved *C. magna* (Guerra et al. 1998, Ziegler and Sagorny 2023) |
| Mantle, width × height | 1.05 × 0.92 m | 0.78–1.22 × 0.78–1.05 m | Estimated. Width from film of living *Cirroteuthis muelleri* and museum *C. magna*, height from a photograph of a living animal believed to be *C. magna* (NOAA) |
| Head, width × height | 1.05 × 0.88 m | 0.91–1.15 × 0.80–0.95 m | Estimated from the same film and photograph and a fresh *C. magna* |
| Neck | None | | Estimated. None in any long-bodied finned octopus traced. Described as absent (Ziegler and Sagorny 2021, Voss and Pearcy 1990) or weak (O'Shea 1999) |
| Arm places from the top | 22.5, 67.5, 112.5, 157.5° | ±5° | Estimated. A web sector lies on each midline of living species, so no arm does (O'Shea 1999) |
| Arm lengths, pairs I to IV | 5.81, 5.52, 5.48, 5.75 m | 4.7–6.6 m | Estimated. Total length less the distance to the mouth, and the ratios of the pairs in two *C. magna* |
| Arm, width × height | 0.29 × 0.32 m at the base, 0.12 × 0.15 m at four fifths | Base width 0.24–0.36 m | Estimated. Taper from the drawing of a whole *C. magna* arm (Guerra et al. 1998). The drawing gives 0.32 m at the base, reduced here to 0.29 m. Height 1.10 to 1.20 times the width, from arm sections of other species |
| Web, mouth to edge, top sector to bottom sector | 5.23, 5.11, 4.94, 4.82, 4.13 m | 0.5–0.92 of the arm | Estimated from the drawing of a whole *C. magna*. *Grimpoteuthis* and *Cirroctopus* would give 0.25–0.54 of the arm |
| Folds of the shut web | 20–22, 140 mm apart, 50–80 mm deep | | Number and spacing estimated from the NOAA photograph, depth chosen |
| Suckers | 73 on each arm, up to 70 mm | 36–99, 60–110 mm | Estimated. Number, places and relative sizes from the same drawing. The largest diameter lies between the results of three ways of scaling, 61 to 78 mm |
| Cirri | 59 pairs on each arm, up to 0.6 m | Longest 0.06–1.16 m | Estimated. A third of the mantle length in a fresh *C. magna* |
| Fins, length × width | 1.14 × 0.73 m | 0.95–1.40 × 0.62–0.95 m | Estimated. 0.60 of the mantle length, from living *C. muelleri* and fresh *C. magna* |
| Fins, sweep toward the arms | 12° | 5–20° | Estimated from living *C. muelleri* and a drawing of *Cirrothauma murrayi* (Aldred et al. 1983) |
| Fin root | 1.18 m behind the tip, 0.10 m above the axis | 0.95–1.35 m, 0–0.25 m | Estimated from living *C. muelleri* and *C. magna* |
| Eyeball | 0.24 m | 0.15–0.29 m | Estimated. 52 mm in a fresh *C. magna*, enlarged by the growth rule of squid eyes (Schmitz et al. 2013) |
| Volume and weight | 4.1 m³, 4.2 t | 3.6–4.6 m³, 3.7–4.7 t | Estimated from this table at the density of seawater. The web is 1.0 m³ of it. None of the sources read gives the weight of a large finned octopus. Seven weighed *Stauroteuthis gilchristi*, 0.34 to 0.60 m long, would give 1.5 to 3.2 t at 8 m, but that species has a much smaller mantle (Collins and Henriques 2000) |
| Period of a cruising fin stroke | 12 s | 7–25 s | Chosen. Small living animals take 3 to 9 s for a stroke when they cruise |

Where sources disagree, living and fresh animals count for more than museum ones, because a soft mantle shrinks in a jar and then makes the fins look long. The painting by the paper's authors narrows behind the head. No living animal traced does, and the constrictions in the descriptions are weak, so the model has no waist. Not every source could be opened in full. The [list of sources](#sources) says which.

## What changed

| Model at rest | Earlier body | Present body |
| --- | ---: | ---: |
| Mass | 2,842 kg | 3,162 kg |
| Mantle tip to farthest arm tip | 8.00 m | 7.98 m |
| Mantle tip to eyes / mouth | 2.19 / 2.62 m | 1.91 / 2.19 m |
| Mantle and head, widest × highest | 1.15 × 1.03 m | 1.06 × 0.90 m |
| Narrowest place between fins and eyes | 0.78 m wide | None, 1.04 m or more |
| Eyes above the middle of the head | 0.13 m | 0.03 m |
| Arm places from the top | 0, 45, 90, 135, 180° | 27.0, 71.5, 108.5, 153.0° on both sides |
| Arm lengths from the root | 5.81 m, all eight | 5.81, 5.52, 5.48, 5.75 m in pairs |
| Crown of arms, width × height | 2.78 × 2.76 m | 1.18 × 1.09 m |
| Web, mouth to edge in the middle of a sector | 1.2 m | 4.25 to 5.28 m |
| Suckers / cirri | 216 / 432 | 584 / 944 |
| Fins, tip to tip | 3.00 m | 3.28 m |
| Simulated fin, length × width, sweep | 1.24 × 0.92 m, 0° | 1.33 × 0.73 m, 12° |
| Simulated volume of mantle and head / arms / fins | 1.62 / 0.99 / 0.16 m³ | 1.28 / 1.65 / 0.15 m³ |
| Center of mass behind the mantle tip | 2.21 m | 2.73 m |

With its arms laid straight the animal is 8.00 m long. The slight flare of the arm tips costs 18 mm in the resting pose. The arm bases are spaced evenly around an oval that is wider than it is high, as the evidence gives them. Seen from the axis of the body, they therefore stand 4.0 to 4.5° nearer to the sides than the 22.5, 67.5, 112.5 and 157.5° of the evidence table. That is inside its range of ±5°.

The mantle, the two fins, their four servos, the sensors and the four fin amplitudes that a policy sets keep their names, number and order. The arms have new names, `left_arm_1` to `right_arm_4` with pair 1 on top, because "long" and "curled" no longer describe them. Each arm still has four sections and three bends with two axes each. The simulated body is still made of 36 ellipsoids. Two of them stand for the mantle and head. They hold the estimated 1.28 m³ and stay within 0.125 m of the drawn skin. The swimmer has no plant revision. Its record is [`validation.json`](../../examples/nanaimoteuthis_haggarti/validation.json), measured again for this body.

Arms, fins, mantle and head carry the mass and feel the water. The web, the suckers, the cirri, the eyes and the funnel are drawn and nothing more. The drawing comes from [`build_surfaces.py`](../../examples/nanaimoteuthis_haggarti/build_surfaces.py), a script in this repository. This model does not wear a skin made in Blender. The script reads the mantle tip, the fin hinges and the center lines of the arms from `model.xml`. All other dimensions stand in tables of the evidence inside the script. [`test_nanaimoteuthis_proportions.py`](../../environments/shared/tests/test_nanaimoteuthis_proportions.py) holds the drawing and the simulated body to the ranges above. It also keeps the simulated mantle, head and arms within 0.125 m of the drawn skin.

![View from behind into the previous and the revised arm crown, and a closer view of the suckers and cirri of the revised one](nanaimoteuthis_haggarti_2026_12/crown.png)

The drawing leaves the evidence in five places.

- **Outer part of the crown.** The tube of arms and web is 1.10 m wide 7.0 m behind the mantle tip, where the estimate has tapered to 0.68 m. From 6.5 m on, the simulated arms stand 0.11 to 0.26 m farther from the axis than the estimate puts them, and the skin follows them.
- **Volume.** The drawn flesh fills 3.6 m³, at the low end of the range, because the small inner folds of a shut web are not drawn.
- **Fin roots.** They flare into the body within 70 mm of the skin.
- **Bend of the fins.** Each simulated fin is one rigid blade, so the drawn fin bends at its root. In living finned octopuses the inner half is stiff and the outer half bends (Vecchione and Young 1997).
- **Cirri near the suckers.** Two film frames of living *Grimpoteuthis* show the cirri about 1.45 sucker diameters from the middle of the row. The inner face of an arm in the closed bundle is too narrow for that. Over the first 0.7 of the arm the drawn cirri stand at 0.6 to 1.4 diameters along the skin, half of them nearer than 0.9.

Between relaxed arms the evidence expects the mouth as a dark pit without a visible beak, and it is drawn that way. The colors, the depth of the folds, the thickness of the web and the height of the funnel are chosen.

## Swimming pose

Gliding finned octopuses hold the fins out, the arms together and the web shut in long folds around them, with the arm tips turned outward (Roper and Brundage 1972 and the NOAA photograph). The arms now trail like that, with a gentle flare at the tips. A web that joins neighboring arms over nine tenths of their length leaves no room for neighbors with different curls, so the earlier alternation of long and curled arms is gone. Springs at the bends hold this pose, and the arms swing only a little around it.

## Servos, arm springs and net weight

**Fin servos.** The fins should answer a command as they did before. Each gain, each joint damping and each force limit was therefore multiplied by the inertia about the hinge in water, present over earlier. That is 1.134 for the flap (121.6 to 137.9 kg·m²) and 0.913 for the pitch of the blade (14.53 to 13.27 kg·m²).

| Fin servo | Earlier body | Present body |
| --- | ---: | ---: |
| Flap, stiffness / damping | 26,800 / 1,133 | 30,400 / 1,285 |
| Pitch, stiffness / damping | 5,560 / 262 | 5,080 / 239 |
| Joint damping, flap / pitch | 22 / 12 | 25 / 11 |
| Force limit, flap / pitch | 1,800 / 1,800 N·m | 2,040 / 1,640 N·m |
| Natural frequency in water, flap / pitch | 2.36 / 3.11 Hz | 2.36 / 3.11 Hz |

Stiffness is in N·m/rad and damping in N·m·s/rad.

**Arm springs.** The arms carry 1.8 to 1.9 times the inertia in water of the earlier ones. The stiffness and damping of the three bends were multiplied by 1.83, 1.82 and 1.87, so the stiffness went from 250, 95 and 15 to 458, 173 and 28 N·m/rad. In the scripted turn the arm tips now move at most 0.43 m from their resting place (0.45 m on the earlier body). With the earlier springs they moved 0.60 m.

**Net weight.** The animal stays 0.05% heavier than the water it displaces, which is now 15.5 N (13.9 N). The [training plan](../MARINE_TRAINING_PLAN_2026_12.md) allows half of the largest deficit that a controller holds. The archived controller for 0.1% held all 14 starts on both bodies at 4 ms steps. At 1 ms it held all 14 on the earlier body and 12 on the present one, where one start drifted 5.23 m and one tilted 15.9°, just past the limits. The present body also drifts farther. It held and stayed within 2 m of its start on 10 starts at 4 ms and on 5 at 1 ms, the earlier body on 13 and 13. The exact limit of the present body was not searched for. With the mantle held still, a full flap around a middle raised by 17° lifts 53 N, 3.4 times the net weight (39 N and 2.8 times before). The best of the fin patterns tried lifts 90 N, 5.8 times (47 N, 3.4 times). No published density of a finned octopus was found. One caught animal was neutrally buoyant (Villanueva et al. 1997), and the [literature note](../investigations/swimmer_hold_2026_12/LITERATURE.md) of the hold study estimates 0 to 1%. The 0.05% was chosen for the lift of the fins.

## Swimming results

Every row was measured on both bodies with the same script.

| Scripted trial, 12 s from rest, 4 ms steps | Earlier body | Present body |
| --- | ---: | ---: |
| Straight stroke, forward | 2.117 m | 2.542 m |
| Straight stroke, mean speed | 0.176 m/s | 0.212 m/s |
| Straight stroke, largest height change | 0.095 m | 0.130 m |
| Turns, change of heading | ±9.90° | ±11.03° |
| Turns, sideways / forward | 0.323 / 1.790 m | 0.405 / 2.141 m |
| Fins held still, sinks | 0.166 m | 0.166 m |
| Straight stroke without water, center of mass moves | 0.54 mm | 0.62 mm |

At 1 ms steps the present body swims 2.538 m and turns ±11.05°. The equal sinking is a coincidence. The present body is heavier and also moves more water. The accepted windows in `validate.py` moved with the values and kept their relative width: 2.28 to 2.76 m straight (1.9 to 2.3) and 8.9 to 13.4° in a turn (8 to 12).

| One stroke repeated for 40 s without feedback | Earlier body | Present body |
| --- | ---: | ---: |
| Fins still | Leaves the limits after 22.0 s | After 22.1 s |
| Half amplitude | 0.137 m/s, inside | 0.162 m/s, leaves after 38.2 s |
| 80% amplitude | 0.233 m/s, inside | 0.277 m/s, leaves after 24.8 s |
| Full amplitude | 0.289 m/s, leaves after 34.6 s | 0.343 m/s, leaves after 20.6 s |
| Full reverse | −0.302 m/s, inside | −0.349 m/s, inside |
| Fins against each other | 5.05°/s, inside | 5.07°/s, inside |

The limits are ±0.5 m of depth and 15° of tilt. The present body leaves them sooner, because it noses down while it swims forward and so loses depth. At full amplitude it tilts by up to 11.6° within 40 s, 5.1° before. The reason is the height of its fins, 0.10 m above the axis of the body. With the hinges moved onto the axis the full stroke stays inside the limits for all 40 s. The earlier body with its hinges raised to 0.10 m leaves them after 20.7 s. The height is an estimate with a range of 0 to 0.25 m, so it was kept. A controller has to correct the pitch.

| Scripted steering pilot, 60 goals of 12 s | Earlier body | Present body |
| --- | ---: | ---: |
| Goals held | 60 | 60 |
| Limits of start and goal heading in the task / hidden push | ±4.0° / ±200 N·m | ±4.3° / ±250 N·m |
| Largest final error (0.5° allowed) | 0.053° | 0.033° |
| Largest final turn rate (0.3°/s allowed) | 0.069°/s | 0.133°/s |
| Shortest forward travel (1.0 m required, now 1.2 m) | 1.83 m | 2.19 m |

The 60 goals reach nine tenths of these limits. In steps of 0.1°, 4.3° is the largest limit at which the scripted controller ends the longest turn below 0.25°/s against the strongest push, the margin that its test asks for. At 4.4° it still succeeds, at up to 0.299 of the 0.3°/s allowed. The push grew until it shifts a straight course about as much as before, by 1.26° (1.20°).

## Hold and cruise panels

The [December study](../investigations/swimmer_hydrodynamics_2026_12/README.md) keeps controllers that see the full state of the simulation. They were tuned for the earlier body. Its script ran them on both bodies, on the same 14 starts.

| Starts passed out of 14, at 4 ms / 1 ms steps | Earlier body | Present body |
| --- | ---: | ---: |
| Hold for 120 s | 13 / 13 | 13 / 14 |
| Cruise at 0.27 m/s for 40 s | 10 / 13 | 0 / 0 |
| Cruise at 0.32 m/s, the same controller | | 1 / 1 |
| Cruise at 0.32 m/s, its eight constant terms tuned again | | 5 / 2 |
| Hold at twice the net weight (0.1%), with the controller for that weight | 14 / 14 | 14 / 12 |

- **Hold still works, with less room in tilt.** The one miss on the present body is start 8002 at 4 ms, which tilts by 21.9°. It is an accident of the arithmetic. With the inertia of the water changed in the last digits only, all five repeats of that run pass and tilt by at most 10.6°. The 27 runs that pass tilt by up to 14.99°, where 15° is allowed, and by 11.3° on average. On the earlier body these were 12.3° and 9.2°. The largest drift is 2.65 m (8.00 m on the earlier body), where 5 m is allowed.
- **Cruise does not.** The present body is faster. With the old controller it swims too fast on 13 of the 14 starts at 4 ms and on 12 at 1 ms, at up to 0.36 m/s where 0.27 m/s ± 5% is asked for. It also leaves the limits of depth or tilt on 12 starts at 4 ms and on all 14 at 1 ms.
- **The new cruise command is 0.32 m/s,** 93% of the speed at full amplitude, as before. Slower commands go down to half of it. No controller has held it on most starts. A complete new tuning of the controller, with all 70 of its terms, was not tried.
- **One start more or less means little.** The study found that differences in the last digits of the arithmetic decide some starts. It recorded 12 of 14 for cruise at 1 ms on the earlier body, where the same code gave 13 today.

## Limits

- **The web has no mass and no water force.** With its web the animal would weigh about 4.2 t instead of the simulated 3.2 t. The drag and the inertia of 1.0 m³ of web are missing, and so is the water it would enclose and carry along. We expect that with them the animal would start and turn more slowly. No web model was invented to fill the gap.
- **The stroke is probably far too fast for this size.** It takes 2 s, as before. The small finned octopuses filmed so far take 3 to 9 s when they cruise and reach 2 s only in short bursts. The value chosen for an animal of 8 m is 12 s, and 7 to 25 s would be defensible. The speeds in this review belong to the simulated stroke. They do not estimate how fast the animal swam. A slower stroke needs new controllers and is left open.
- **The build and the size are choices.** A jaw alone cannot settle them.
- **The fins do not bend.** Each is one rigid blade on a hinge at the body. A second joint at about half its length, where the stiff part of a living fin ends, would change the forces and need new controllers. It is left open.
- **The arms pass through each other.** Contacts are switched off for every part of the model, so the zero contacts in its record prove nothing. The hulls of neighboring arms overlap at their bases by up to 0.12 m. With the fins working against each other for 40 s, the outer sections of neighboring arms run up to 0.07 m into each other. The arms of the earlier body stayed apart.
- **The fins are poor wings.** In MuJoCo's water model a fin gives at best about as much lift as drag. The [December physics review](CEPHALOPOD_PHYSICS_REVIEW_2026_12.md) measured a ratio of 0.99 on the earlier body (item S6). It was not measured again.
- **Nothing rights the body.** Buoyancy acts at the center of mass of each part, as before, because no living finned octopus gives a value for a righting moment.

## What this breaks

- **Checkpoints of the earlier body are refused,** because the plant fingerprint changed. `--allow-plant-change` would load one, but it could not work as before. The 96 arm angles and rates among its 124 inputs now belong to other arms in another order.
- **The archived cruise controller no longer cruises,** as the table above shows.
- **The archived studies describe the earlier body.** They are the [hold study](../investigations/swimmer_hold_2026_12/README.md) and the [hydrodynamics study](../investigations/swimmer_hydrodynamics_2026_12/README.md). Check out `5394b859` to repeat their numbers. The hold study keeps a test file of its own, which CI does not run. Three of its five tests fail now. All three compare the live model with values of the earlier body. In addition the study's lagged solver (`added_mass_lagged.py`) takes wrong axes for the water forces on the new fins. It gives 1,074 kg of added mass in surge where the exact solver gives 535 kg, so do not use it with the present body.

## What has not been trained

No policy has trained on this body, and nobody has shown that one can learn to hold, cruise, steer or recover with it.

## Reproduction

Run these from the repository root. A checkout of `5394b859` runs the same commands for the earlier body, except the first and the last.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
D=docs/investigations/swimmer_hydrodynamics_2026_12
python -m pytest environments/shared/tests/test_nanaimoteuthis_proportions.py
python -m examples.nanaimoteuthis_haggarti.validate --output /tmp/swim-4ms.json
python -m examples.nanaimoteuthis_haggarti.validate --timestep-factor 0.25 --output /tmp/swim-1ms.json
python "$D/strokes.py" > /tmp/strokes.jsonl
python "$D/recheck.py" --workers 3 > /tmp/panel.jsonl
python "$D/roundoff_ensemble.py" --seed 8002 --timestep 0.004
python -m examples.nanaimoteuthis_haggarti.render_review anatomy crown
```

The last command draws both figures. The lift, the inertias, the arm motion, the height of the fins, the steering panel, the hold at 0.1% and the cruise at 0.32 m/s were measured with scratch scripts that are not in the repository.

## Sources

Opened in full: Ikegami et al. 2026, whose supplement could not be reached ([doi](https://doi.org/10.1126/science.aea6285)) · Tanabe et al. 2015 ([doi](https://doi.org/10.4202/app.00057.2013)) · Ziegler and Sagorny 2021 ([doi](https://doi.org/10.1186/s12915-021-01000-9)) · Ziegler and Sagorny 2023 ([doi](https://doi.org/10.1007/s00227-023-04276-3)) · Voss and Pearcy 1990 ([PDF](https://archive.org/download/biostor-15/biostor-15.pdf)) · O'Shea 1999 ([PDF](https://webstatic.niwa.co.nz/library/Memoir%20112_The%20Marine%20Fauna%20of%20New%20Zealand_Octopoda%20-%201999.pdf)) · Roper and Brundage 1972 ([doi](https://doi.org/10.5479/si.00810282.121)) · Vecchione and Young 1997, for a stroke of 3 s ([HAL](https://hal.sorbonne-universite.fr/hal-03103514)) · Golikov et al. 2023, for strokes of 3.75 to 8.6 s and bursts of 1.8 to 2.5 s ([doi](https://doi.org/10.1098/rspb.2023.0640)) · Schmitz et al. 2013 ([doi](https://doi.org/10.1186/1471-2148-13-45))

Photographs and films of living animals: NOAA Ocean Exploration, [EX2104 dive 7](https://oceanexplorer.noaa.gov/multimedia/okeanos-explorations-ex2104-dives-dive07-media-octopod/), an octopod believed to be *C. magna*, a [film](https://archive.oceanexplorer.noaa.gov/video_playlist/arctic-dumbo.html) of *Cirroteuthis muelleri* at 900 m from July 2016 (The Hidden Ocean 2016: Chukchi Borderlands, strokes of about 9 s) and the film of *Grimpoteuthis* from [dive 14 of EX1703](https://www.ncei.noaa.gov/waf/okeanos-rov-cruises/ex1703#tab-14) near Winslow Reef on March 22, 2017 (strokes of 4.7 to 6.7 s)

Not opened: Guerra et al. 1998, Aldred et al. 1983 and Collins and Henriques 2000. Their tables and drawings were read on the [Tree of Life pages](http://tolweb.org/Cirrata), which copy them. The paper of 2026 calls *C. magna* *Inopinoteuthis magna*. Only the abstracts were read of Collins et al. 2001, the source of the 1.70 m animal ([doi](https://doi.org/10.1017/S0025315401003915)), and of Villanueva et al. 1997 ([doi](https://doi.org/10.1007/s002270050152))
