# How this T. rex was made

This is an adult *Tyrannosaurus rex* the size of "Sue" (FMNH PR 2081): 12.3 m long, 3.0 m high at the hips and about
9.2 tonnes. `adult.json` holds the measurements it was built to, each with its source. The scripts shape, unwrap and
paint the animal in `../tyrannosaurus_rex.blend`, which is too large to keep in this repository. Run them to build that
file, and to change the anatomy or the skin pattern everywhere at once.

```bash
python3.13 -m venv venv
venv/bin/pip install bpy==5.2.6 mujoco==3.10.0 numpy numba scipy scikit-image pillow
venv/bin/python make.py form OUT      # sculpt the shape: OUT/form.npz
venv/bin/python make.py rig OUT       # skeleton, walk and joint sweep: OUT/rig.npz, OUT/walk.npz
venv/bin/python make.py skin OUT      # adult proportions, bone weights, UV map and textures: OUT/skin.npz, OUT/textures/
venv/bin/python make.py blend OUT     # everything in one file: OUT/animal.blend
```

The steps take about five minutes on four cores. `OUT/animal.blend` holds no hand edits, and each rebuild overwrites
it. To use it, keep your painted `.blend` under another name, copy `animal.blend` over `../tyrannosaurus_rex.blend` and
export the skin. Then `venv/bin/python make.py model OUT ../demo_skin` rewrites `../adult.xml` and `../walk.npz`.

| File | What it holds |
| --- | --- |
| `adult.json`, `adult.py` | The measurements, and the code that gives the sculpt those proportions |
| `skeleton.py` | The MuJoCo display model, the walk and the joint sweep |
| `head.py`, `torso.py`, `legs.py`, `arms.py` | The anatomy: bones, muscles, folds and claws |
| `paint.py` | Scales, wrinkles, colors, pattern and dirt |
| `parts.py` | Eyes and claw textures |
| `beauty.py` | Skin material, light, trees, ground and camera |
| `rigging.py` | How the skin follows each bone |
| `field.py`, `mesh.py`, `unwrap.py`, `animal.py`, `make.py` | The tools the others use |

The anatomy files work in millimeters on the skeleton of the training model as it was up to physics r12, at about a
quarter of life size. Its legs were about a third too long for an adult.
`adult.py` then moves every part to its measured place, in meters. `clay.py` renders the shape before that step, which
makes the anatomy easier to judge.

## Evidence

"Measured" means a paper or its data was opened and gives the number. "Estimated" means it was scaled from another
animal or read from a drawing.

| Feature | This animal | Basis |
| --- | --- | --- |
| Length along the spine | 12.29 m | Measured, Sue: Hutchinson et al. 2011 |
| Leg joints | 1.12, 1.13 and 0.63 m apart | Measured, "Stan" (BHI 3033): data of Sellers et al. 2017, scaled to Sue by thigh bone length |
| Hip height | 2.98 m in the modeling pose, 2.94 m standing, 2.87 m on average in the walk | Estimated from those lengths and the leg angles of *Daspletosaurus*: Bishop et al. 2018 |
| Upper arm bone | 0.39 m | Measured, Sue: data of Palma Liberona et al. 2019 |
| Hand | Two fingers, claws about 0.12 m | Estimated from a young *Albertosaurus*: Mallon et al. 2020. The angle of the elbow follows the mounted skeleton of Stan |
| Palms face each other | | Senter and Robins 2015 |
| Head | 1.33 m from the front teeth to the jaw joint | Measured, Sue: Gignac and Erickson 2017. Outline from their scan of Stan |
| Trunk outline | Chest 1.45 m wide, 1.94 m deep | Estimated from Bates et al. 2009, Snively et al. 2019 and Hutchinson et al. 2011. The older mount of Sue is wider, which Hutchinson calls an artifact |
| Full belly without a tucked waist | | The belly ribs link breastbone and pubis: Bates et al. 2009. The flesh below them is a judgement |
| Thick tail base | 0.75 m wide | Estimated from the same models. The muscle from tail to thigh fills it: Persons and Currie 2011, read in later papers |
| Foot | 0.80 m long, toes 57 degrees apart | Estimated from tracks of smaller tyrannosaurs (McCrea et al. 2014) and Stan |
| Eye | 12.5 cm eyeball, 53 degrees off straight ahead | Estimated from the skull |
| Closed lips cover the teeth | | Cullen et al. 2023. Disputed: Carr et al. 2017 drew the face without lips |
| Flat scales, armor-like skin on the snout and brow, horn behind the eye | | Bone texture of *Daspletosaurus*: Carr et al. 2017 |
| Tiny scales on the body, no feathers | | Bell et al. 2017: scales of 1 mm or less in clusters about 7 mm wide, from neck, hip and tail. They could not rule out feathers on the back |
| Slow walk | 1.28 m/s with 3.6 m strides, feet nearly in line | Estimated from separate studies. Speed: van Bijlert et al. 2021, who pair it with 3.9 m strides. Narrow track: McCrea et al. 2014, whose animals walked faster |
| Balance in the walk | The feet carry the body within about 10 cm of its center of mass | Calculated from this skin, the tissue densities in `adult.json` and an assumed roll of the load from heel to toes. The center of mass lies 0.39 m ahead of the hips. Published estimates are 0.57 to 0.80 m for Sue and from 0.38 m for other adults, so this one is at the rear edge |
| The heel lifts while the front of the toes stays down | | Living ground birds: Zhang et al. 2017 |

Cullen 2023, Bell 2017, Persons and Currie 2011 and Brochu 2003, the main description of Sue, could not be opened while
this was made. Points that rest on them come from abstracts and from later papers, so check them before you quote them.

Not known, so chosen:

- **Color.** No *T. rex* color is known. The plain grey-brown with a paler belly follows large living animals.
- **Shoulder position.** The sources disagree. This one follows newer reconstructions of Sue. Older skeleton mounts put it up to half a meter further forward.
- **Folds, the wide scales on top of the toes and the size of the face scales.** They follow living reptiles and birds.
- **Standing pose.** No tyrannosaur track shows one standing still.
- **Sway of the body, neck and tail** in the walk.

The mouth stays closed and the arms do not move, because the skeleton has no joints there.
