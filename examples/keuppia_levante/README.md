# Keuppia levante tabletop robot

This dry, fixed-base reference models a life-size *Keuppia levante* with eight flexible arms.
Three pull-only spatial tendons actuate the forward arm. The other seven bend passively at
their joints under gravity and surface contact. The replay shows the active arm curling
across the deck, followed by an opposing tendon pull and release.

![Scripted tabletop arm trial](arm.gif)

## Reproduce the trial

From the repository root with the project dependencies installed, run:

```bash
python -m examples.keuppia_levante.validate
MUJOCO_GL=egl python -m examples.keuppia_levante.render --output /tmp/keuppia-arm.gif
python -m mujoco.viewer --mjcf=examples/keuppia_levante/model.xml
```

The first command steps a six-second scripted trial, prints its measurements, and exits
nonzero if a check fails. The second renders that trial to a GIF on a headless Linux
host with EGL. The third opens the standalone model with MuJoCo's actuator
sliders. Increasing a slider applies tension in newtons to one line. Use
`python -m examples.keuppia_levante.build` to regenerate the self-contained MJCF.

## Body and mechanism

Fuchs, Bracchi and Weis measured a 112 × 63 mm mantle, approximately 202 mm arms, and
a 10 mm thickness at the arms' bases. The forward arm lies along the model's x-axis
in its neutral pose, with 316 mm from the back of the mantle to the arm tip along that
axis. The remaining arms have the same centerline length and different molded curves.
The skin color, mantle depth, poses, stiffness, damping and deck friction are modeling
choices. [Fossil description, 2009](https://doi.org/10.1111/j.1475-4983.2008.00828.x)

Each arm has ten tapering segments with two bending axes per joint. On the active arm,
the three lines enter fixed guides at the root, follow separate guides 120° apart
around the centerline, and anchor roughly 16 cm along the arm. The terminal 4 cm
bends passively. Positive commands pull a line. The simulation applies idealized
tensions at the root and leaves winch dynamics, cable stretch, and sheath friction
for hardware calibration. The suckers are decorative. The body stays fixed to the deck.

## Measured result

The 0.32 N pull on line A displaces the tip **107.4 mm** from its settled location
and shortens the line by **2.23 mm**. Lines B and C each apply up to 0.15 N during
return. Once all lines are released, the tip ends **1.26 mm** from its starting
position. The arm rests on the tabletop throughout the main maneuver. The simple
checks require 50 mm of displacement, 0.5 mm of line shortening, a final error under
10 mm, and a finite state with zero MuJoCo warnings. These thresholds describe this
unloaded demonstration. Grasping, locomotion, and performance of a fabricated arm
remain untested. [Full trial output](validation.json)
