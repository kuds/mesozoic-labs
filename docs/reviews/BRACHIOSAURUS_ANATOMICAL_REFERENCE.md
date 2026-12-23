# Brachiosaurus altithorax anatomy and reference walk

**December 9, 2026 · MuJoCo 3.10.0 · physics r7 · visual r6**

The standing model spans **5.359 m from snout to tail in horizontal projection, 0.830 m across and 3.102 m vertically**. The near-equal upper-arm and thigh lengths match the North American type specimen. The raised shoulders agree with Taylor’s reconstruction using additional brachiosaurid material. The four-beat reference walk is repeatable on level ground. Resting neck angle, soft tissues, pigmentation and adult gait remain reconstructions.

## Size and scale

| What was measured | MuJoCo model at the home keyframe | Fossil or published comparison |
| --- | ---: | --- |
| Shoulder to elbow | 0.540 m | The right humerus of the holotype, FMNH P 25107, measures 2.04 m as preserved. Taylor estimates 2.16 m with the damaged end restored. |
| Hip to knee | 0.535 m | The right femur of the same individual measures about 2.03 m. |
| Shoulder / hip pivot height above the floor | 1.123 / 1.005 m | Limb proportions help constrain the shoulder-high silhouette. Joint cartilage, the foot pads and the angles of the planted limbs affect these heights. |
| Whole-animal span | 5.359 m long × 0.830 m wide × 3.102 m tall | Taylor’s composite skeletal reconstruction in figure 7 spans roughly 20 m horizontally and 12 m vertically, read from its 2 m scale bar. Both dimensions depend on pose. |
| Simulated mass | 175.3 kg | Taylor’s volumetric reconstruction gives 28.7 tonnes at an assumed mean density of 0.8 kg/L (table 4). Outline and density both affect this estimate. |

Riggs recorded both limb-bone lengths in the original description (p. 241). The preserved humerus and femur independently put the model near **1:3.8 linear scale**. Taylor’s restored humerus gives 1:4. Using the femur as the scale bar places the model’s pose at about 20.3 m long and 11.8 m high. These are projections of a posed reconstruction. The holotype preserves posterior trunk vertebrae, the sacrum, two proximal tail vertebrae, ribs and parts of the girdles and limbs. Taylor considered this individual probably immature. Its incomplete skeleton constrains neither maximum adult size nor a unique standing height. [Riggs (1904), p. 241](https://archive.org/details/riggs1904-brachiosaurus-altithorax-good-scan) · [Taylor (2009), figs. 1, 4 and 7, table 4](https://doi.org/10.1671/039.029.0309)

Body mass uses an independent simulation parameter. Scaling 175.3 kg by the cube of the femur length ratio would give about 9.6 tonnes, well below Taylor’s 28.7-tonne estimate. The simulation therefore supports comparisons of limb proportions and contact sequence. Inferring adult foot forces, joint torques, walking speed or muscle power would require a model calibrated for adult mass, inertia and actuation.

## Anatomy and design

The November 2026 revision (physics r6) corrected the original stance. The original model placed both girdles at the same height and bent its elbows 45° to fit the forelimbs on the floor. Its elbows and hind knees folded in the same direction. Both pairs of feet stood on identical pads. Under the neutral command, the unsupported neck flexed to its joint stop and the snout lost 1.44 m of height in 20 s.

![Original and revised standing profiles at the same camera scale, with details of the skull, forefoot and hindfoot](../../environments/brachiosaurus_altithorax/data/anatomical_review.jpg)

| Measurement on the scaled model | Original | November revision (r6) |
| --- | ---: | ---: |
| Humerus / femur length | 0.550 / 0.450 m | 0.540 / 0.535 m |
| Shoulder / hip joint height at home | 1.000 / 1.000 m | 1.123 / 1.005 m |
| Elbow flexion at home | 45° | 16° |
| Neck / tail centerline length | 1.63 / 1.46 m | 2.10 / 2.05 m |
| Snout height at home → after 20 s of standing | 2.550 → 1.112 m | 2.977 → 2.974 m |
| Forelimb share of settled floor load | 37.4% | 56.2% |

At the home keyframe the deepest trunk section now spans 1.089 m vertically, compared with 0.970 m before this review. The lowest point of the belly moved from 0.800 to 0.625 m above ground, between the girdles. The top of the back rises 0.354 m from the hip station to the shoulder station (formerly 0.216 m). Taylor’s figure 7 shows a low rib basket and rising back. Its side view guides these contours, while chest width and the amount of flesh remain estimates. [Taylor (2009), fig. 7](https://doi.org/10.1671/039.029.0309)

![Previous and revised shoulder contours at the same scale, viewed from the side and at the oblique angle used for the specimen plate](../../environments/brachiosaurus_altithorax/data/withers_comparison.webp)

The oblique view foreshortens the back and makes the turn into the neck look steeper. The earlier surface also had a short, nearly level ledge followed by a sudden upward bend, visible even in an unlit side outline. The revised surface follows a continuous rise from the back over the shoulder into the neck. Across the neck base in the standing pose, the largest turn between adjacent 25 mm segments of the side outline fell from 14° to about 3°. This measures smoothness of the rendered surface. The exact contour of the muscles and skin here is reconstructed.

A long mid-thoracic rib provides a specimen-specific reason to give the chest considerable depth. Taylor and Wedel catalogued the same holotype as FMNH PR 25107. Riggs reported a length of 2.745 m for one rib. A re-examination found incomplete distal ends and could not identify which surviving rib gave that measurement. Length along the bone does not give the vertical distance from the back to the belly. [Taylor and Wedel (2023), pp. 710 and 714](https://doi.org/10.4202/app.01105.2023)

The forelimb uses pivot spans of 0.540, 0.360 and 0.150 m for the humerus, forearm and metacarpus. A second individual from Potter Creek provides a comparison. Its humerus measures 206 cm, radius 134 cm, metacarpal I 57 cm and metacarpal III 60.5 cm. Relative to metacarpal I, the fossil proportions are 3.61 to 2.35 to 1, close to the model’s 3.60 to 2.40 to 1. The simulation uses a single hand segment. D’Emic and Carrano tentatively refer the Potter Creek material to *B. altithorax*. [D’Emic and Carrano (2020), p. 754, table 10](https://doi.org/10.1002/ar.24198)

The authored skull sections, including the transition to the neck, formerly spanned 0.333 m. The revised caudal cranium to fleshy muzzle spans 0.238 m (about 0.90 m at the limb-based scale). Taylor reported about 0.81 m for the reconstructed Felch Quarry skull, from a different individual. D’Emic and Carrano measured lower maxillary margins of 385 and 425 mm and lower-jaw tooth rows of 340 mm. These proportions guide a compact head with an inclined upper jaw, a broad muzzle and flesh over the bony openings. The historical skull length is an approximate guide to this soft-tissue envelope. Lip line, eye placement and the height of the fleshy narial arch remain estimates. [Taylor (2009), p. 789](https://doi.org/10.1671/039.029.0309) · [D’Emic and Carrano (2020), fig. 1 and tables 2 and 8](https://doi.org/10.1002/ar.24198)

The simulation represents an entire neck with four articulated links and carries the head in an elevated browsing pose. The distal tail and neck curvature require comparisons with related sauropods. The Felch Quarry skull (USNM 5730) is a plausible referral to *B. altithorax*. Limited overlap with the type skeleton makes that referral uncertain. Comparisons with living animals also show why the articulation of dry bones alone cannot establish habitual head height. The springs balance gravitational moments and the servos set target angles. The servo gains, joint limits, damping, segment inertias and sole–floor friction are engineering choices. The simulation uses a level, rigid floor. Foot impressions formed in sediment under different contact conditions. [D’Emic and Carrano (2020)](https://doi.org/10.1002/ar.24198) · [Taylor, Wedel and Naish (2009)](https://doi.org/10.4202/app.2009.0007)

The compact forefoot (manus) has a near-vertical metacarpus. The longer hindfoot (pes) has an inclined metatarsus, a fleshy heel and three outward-directed medial claws. Sauropod hand osteology supports the upright, semi-tubular arrangement. Finite-element studies of sauropod hindfeet, including *Giraffatitan*, support a load-bearing soft pad. A Morrison brachiosaurid foot preserves claws, but its species assignment and the restoration of all three claws are uncertain. In MuJoCo each foot bears load on a single ellipsoid. This supports measuring total load per foot. Individual toe pressures lie outside the model. [Bonnan (2003)](https://doi.org/10.1671/A1108) · [Jannel et al. (2022)](https://doi.org/10.1126/sciadv.abm8280) · [Maltese et al. (2018)](https://doi.org/10.7717/peerj.5250)

## Skin

![MuJoCo standing pose showing the tapering neck and tail and the textured hide](https://mesozoiclabs.com/img/animals/brachiosaurus_altithorax-anatomical.webp)

The hide blends across the moving neck, tail and limb joints. A mapped color texture gives the back soft mottling, the underside a lighter tone and the scales a fine pebbled appearance. Small adjoining scales are preserved in other sauropods. A forelimb patch of *Haestasaurus* has polygonal and rounded scales of different sizes on its two sides. *Diplodocus* also preserves patches with varied scale shapes. These fossils motivate a finely pebbled surface. The distribution of scales over the body, color, markings and sheen of *B. altithorax* remain unknown. The renderer’s palette and shading are artistic choices. [Pittman et al. (2022)](https://doi.org/10.1038/s42003-022-03062-z) · [Gallagher, Poole and Schein (2021)](https://doi.org/10.7717/peerj.11202)

## Balance, walking and browsing

**Standing.** From seconds 8 to 20 of a noise-free stand on physics r7, each forefoot carries a mean of 483 N and each hindfoot 377 N. The forefeet together carry 56.2% of the total floor load. The head-tip site settles from 2.977 m to 2.974 m. In the earlier r6 trials, all four soles loaded at neutral stance. With the center of mass projected onto the floor, its nearest lateral support edge is 0.300 m away and its nearest fore–aft edge is 0.505 m away. All 120 noisy resets in the stage-1 standing panel completed 1,000 control steps. A separate 80-reset stance calibration measured a worst post-landing foot travel of 20.6 mm and a worst turn of 1.8°. Four noisy-reset targets remain open on r7, covering turn from spawn, residual movement at 3 s, settling by 2 s, and post-landing foot travel. Median settling time on the 80-reset panel was 7 s. [Standing tests and target misses](../../environments/brachiosaurus_altithorax/tests/test_com_stance_quality.py)

**Walking.** The reference controller asks for a lateral-sequence walk with diagonal couplets. Each foot swings forward, then bears weight while the torso advances over it. Joint servos, gravity and contact forces determine the actual motion. The controller sends ordinary Gymnasium actions and measures each foot's floor force during the physics substeps. Three wide-gauge Lower Cretaceous trackways from Arkansas support this phase relationship for their sauropod trackmakers. The footprints provide comparative evidence for footfall order. The cadence, speed and contact forces below were measured in MuJoCo. [Lallensack and Falkingham (2022)](https://doi.org/10.1016/j.cub.2022.02.012)

| Six measured strides after startup, level ground, noise-free reset (r7) | Result |
| --- | ---: |
| Touchdown order | Left hind → left fore → right hind → right fore |
| Mean forward speed / median stride period | 0.340 m/s / 1.405 s |
| Median time between same-side hind and fore touchdown | 34.4% of a stride |
| Median stride length across the four individual feet | 0.476–0.484 m |
| Fraction of time loaded, by foot | 62.1–68.0% |
| Median elbow / hind-knee flexion under load | 15° / 21° |
| Peak swing clearance, by foot | 45–51 mm |
| Minimum feet loaded / airborne physics substeps | 2 / 0 |
| 95th-percentile contact slip speed while loaded | 0.019 m/s |
| Torso vertical excursion / maximum absolute roll | 6.5 mm / 2.02° |

All 14 trials completed nine strides on r7, including three resets at noise scale 0.01 (seeds 0–2) and ten at 0.05 (seeds 3–12). Each repeated the same four-foot order. Mean forward speed ranged from 0.338 to 0.342 m/s.

Foot loads above 1% of body weight identify weight-bearing steps. A 50 ms debounce filters brief contact flicker for touchdown timing. Clearance is measured at the bottom of each oriented sole. Slip is the measured tangential contact speed. A quiet stance, a sliding foot and a lifted foot therefore give different readings. The [walking replay](https://mesozoiclabs.com/videos/brachiosaurus_altithorax_anatomical_reference_walk.mp4) shows the same nominal run with its contact traces.

**Browsing.** After a 10 s noise-free stand on r7, a +0.65 normalized command at all four neck pitch joints for 4 s lowered the snout from 2.974 to 1.945 m. The head joint stayed at its neutral target. After release the snout returned to within 5 cm of its original height relative to the neck base and stayed there from 0.99 s onward. The eyes, bony narial arch, forward external nostrils and mouth are separate features. [Witmer, 2001](https://pubmed.ncbi.nlm.nih.gov/11486085/)

**Tail carriage.** The model carries its tail higher than Taylor’s illustrated pose. After a 6 s neutral stand the tail-tip site was 1.045 m above the floor. Holding the three tail pitch controls at −1 for a further 6 s lowered it to 0.611 m while the model stood. Only the first two tail vertebrae are represented in the type specimen. Neither the illustrated angle nor the simulated range establishes habitual tail carriage. [Taylor (2009), fig. 7](https://doi.org/10.1671/039.029.0309)

## Limits

The reference walk tests one speed on level ground with a scripted controller. The November stage-2 stationary baseline earned 2,282 reward points without advancing, so the review uses measured touchdowns, slip and displacement as evidence of walking. Earlier PPO training videos document their own model revisions. The [model README](../../environments/brachiosaurus_altithorax/README.md#training) describes the current command-tracking task and its evaluation.

## Reproduce the trials

From the repository root, install the project with `pip install -e .` (add `".[test]"` for the tests). The reference
controller drives the anatomical environment through its normal actuator actions.

```bash
python -m environments.brachiosaurus_altithorax.scripts.measure_anatomy
python -m environments.brachiosaurus_altithorax.scripts.reference_walk
python -m environments.brachiosaurus_altithorax.scripts.reference_walk --seed 3 --reset-noise 0.05
pytest environments/brachiosaurus_altithorax/tests/test_reference_walk.py environments/brachiosaurus_altithorax/tests/test_com_stance_quality.py
```

The anatomy report measures the visible envelope and the joint landmarks at home, then the loaded stance after 20 s. The reference walk prints the noise-free trial in the table as JSON. Its `--seed` and `--reset-noise` options repeat one of the perturbed trials. The tests check the reference walk and the standing support
margins and recovery limits.

[Reference controller](../../environments/brachiosaurus_altithorax/scripts/reference_walk.py) · [Walking video with contact traces](https://mesozoiclabs.com/videos/brachiosaurus_altithorax_anatomical_reference_walk.mp4) · [Model and training setup](../../environments/brachiosaurus_altithorax/README.md)
