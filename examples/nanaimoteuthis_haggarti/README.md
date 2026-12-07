# Nanaimoteuthis haggarti in open water

This 8 m MuJoCo reference swims mantle-first from rest using four hinge actuators on two fins.
Both fins flap through the same angle. Rotating each blade about its second axis changes how it
meets the water during the stroke. Equal blade rotations propel the animal straight. Reducing
pitch amplitude on the inside fin to one quarter steers the animal toward that side.

[Animal profile](https://mesozoiclabs.com/animals/nanaimoteuthis_haggarti) · [Aquatic modeling guide](https://mesozoiclabs.com/docs/aquatic-models)

[Compare the earlier and revised MuJoCo surfaces](../../docs/media/nanaimoteuthis_haggarti-comparison.webp)

![Four synchronized fin trials with measured center-of-mass paths](swim.gif)

## How far does it swim?

Each trial begins in the same neutral pose at zero velocity and runs for six two-second strokes
in still water. One stroke period ramps the commands up smoothly. Forward and lateral distances
are whole-animal center-of-mass displacements projected onto the **starting** heading and its left
axis. Yaw is the change in mantle heading. The replay combines tracking cameras with a fixed map,
so sideways translation can be distinguished from a change of orientation.

| Script | Forward (m) | Lateral (m) | Yaw (degrees) | Peak vertical excursion (m) |
| --- | ---: | ---: | ---: | ---: |
| Fins held neutral | 0.000 | 0.000 | 0.00 | 0.000 |
| Straight | 2.406 | 0.000 | 0.00 | 0.097 |
| Left | 1.797 | +0.983 | +20.53 | 0.091 |
| Right | 1.797 | −0.983 | −20.53 | 0.091 |

The straight trial averaged 0.201 m/s over 12 s. Both turns continued through the second half
(another 11.14° of yaw). A fifth trial repeats the straight commands with fluid density and
viscosity set to zero. Its maximum center-of-mass displacement is 0.64 mm at a 4 ms timestep
and 0.32 mm at 2 ms. The fins are the only actuators. The model receives no external steering
or thrust command, the visual seabed has no collision response, and all five trials recorded
zero contacts. With a 2 ms timestep the straight trial travels 2.399 m and the turns reach
±20.52°. [Machine-readable checks and input hashes](validation.json)

The scripted benchmark requires more than 0.8 m of straight progress, positive second-half
progress, less than 0.4 m of cross-track and vertical excursion, and less than 10° of heading
error throughout. Each turn must advance over 0.8 m, shift over 0.16 m toward the intended side,
and turn more than 15° with continued yaw in that direction over the second half. Both controls
must stay within 1 mm of their original center of mass. These thresholds distinguish propulsion
and steering from drifting or turning in place. They are engineering tests for this design.

## Body and water assumptions

The taxonomy and size estimates come from fossil lower jaws. The study estimated a maximum total
length of 6.6–18.6 m using the proportions of living relatives. Eight metres is a design choice.
The neutral model spans 8.00 m along its swimming axis, from the mantle tip to the farthest trailing arm tip. Fins, arm poses, colors, stiffness, and the 2,842 kg
model mass are reconstruction parameters. [Ikegami et al., 2026](https://doi.org/10.1126/science.aea6285)

- The mantle has a free joint. Each fin has flap and pitch actuators. Eight tapered arms have
  four sections each. The first is fixed to the mantle, splayed 15° or 35°, and springs at three
  two-axis bending joints hold the rest of the arm in a crown. The strokes bend those joints at
  most about 12°. The action order, limits and gains are defined in [model.xml](model.xml).
- The [water preset](../shared/still_seawater.xml) represents a fully submerged animal in uniform
  seawater. Each moving link has neutral gravity compensation at its center of mass, so the body
  has no righting moment: a roll or pitch offset persists, and over 60 s of straight strokes the
  trim drifts about 2° nose-down and the body sinks about 0.4 m. The
  [MuJoCo ellipsoid model](https://mujoco.readthedocs.io/en/3.10.0/computation/fluid.html)
  supplies approximate hydrodynamic forces on the mantle, head, fins and arm proxies, all with
  MuJoCo's default coefficients. The model does not resolve wakes or arm-to-arm flow. It has no
  jet or active depth controller. [training.py](training.py) adds a heading-control task with an
  unseen mid-episode yaw push.
- Speeds and turn rates are properties of this fluid model. Its fins act as poor wings, with lift
  at most about equal to drag, so the stroke runs at a Strouhal number near 2.6, against about
  0.2–0.4 for living cruisers. The splayed arms supply about two thirds of the drag. MuJoCo 3.10
  also applies only the velocity-dependent half of potential-flow added mass: the engine disables
  the acceleration reaction, so each link accelerates with its dry inertia. That half supplies
  about a third of the fins' thrust and of the scripted turn's yaw moment. Each fin's omitted
  broadside added mass is about 400 kg, against 80 kg dry. Adding the acceleration term
  consistently shortens the straight trial to about 2.2 m and the turns to about ±13°.
  [Physics review](../../docs/reviews/CEPHALOPOD_PHYSICS_REVIEW_2026_12.md)
- The ordinary flapping gait is inspired by observations of living finned octopuses. These runs
  demonstrate motion in this simulator; the animal's actual stroke and speed are unknown.
  [In situ observations of cirrates](https://doi.org/10.1007/s002270050152)

## Reproduce

### Inspect or rebuild the anatomy

The viewer loads the checked-in [surface definitions](surfaces.xml) with the model. The mantle
and head share a continuous surface. The fins blend onto the mantle at their bases. The web
between each pair of arms follows both arms as they bend. A view into the arm crown shows the
oral disk, beak tips and a single series of recessed suckers flanked by paired cirri. This
arrangement draws on living finned octopuses. The web depth, sucker count, fin outline and skin
pigmentation are illustrative. [Living cirrate anatomy](https://doi.org/10.1016/j.dsr.2022.103706)

As on the project's anatomical *T. rex* and *Velociraptor*, the visible skin has bone weights
across moving joints. The swimmer's 36 underlying ellipsoids supply its mass and fluid forces.
The [surface generator](build_surfaces.py) samples the neutral bind pose, shapes the tissues and
writes native MuJoCo skins and textures. To regenerate those assets, install the authoring
dependencies and run the following commands from the repository root.

```bash
python -m pip install -e '.[test,viz]'
python -m examples.nanaimoteuthis_haggarti.build_surfaces
```

### Run the swim trials

From the repository root with the project installed, run:

```bash
python -m examples.nanaimoteuthis_haggarti.validate --output /tmp/swim.json --trajectory /tmp/swim.npz
python -m examples.nanaimoteuthis_haggarti.validate --timestep-factor 0.5 --output /tmp/swim-half.json
```

The first command saves the time series of poses for all four in-water trials. Both commands
return a nonzero status if any check fails. For offscreen GIF rendering, install the project's
viz extra and select a working MuJoCo OpenGL backend (for example EGL on Linux):

```bash
MUJOCO_GL=egl python -m examples.nanaimoteuthis_haggarti.render --trajectory /tmp/swim.npz --output swim.gif
```

To inspect individual joints and surfaces, open `examples/nanaimoteuthis_haggarti/model.xml`
in the MuJoCo viewer. The [shared measurements](../shared/README.md) can be reused for another
swimmer with a different body or stroke program.
