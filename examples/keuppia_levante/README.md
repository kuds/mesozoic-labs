# Keuppia levante

## Train in open water

*Keuppia* swims freely in still seawater. A simulated mantle jet provides thrust, and three tendons
bend the forward arm. The other seven arms remain flexible. The [open-water model](OPEN_WATER.md)
describes the hydrodynamics and the assumptions behind the propulsion system.

In the [SB3 notebook](../../notebooks/sb3_training.ipynb), select
`SPECIES = "keuppia_levante"` and `EMBODIMENT = "anatomical"`. Choose `hold`, `locomote`,
`follow_direction` or `recover` for `BEHAVIOR`. For a short check, set
`TOTAL_TIMESTEPS = 5120` and select **Run all**. A blank budget for Hold
requests 11,000,000 steps and can take hours.
To reopen a saved run, set `MODE = "view"`, paste its absolute directory path into
`REPORT_DIR` and select **Run all** again.

To try one PPO update from the command line, run these commands in the repository root with
a fresh output directory.

```bash
python -m pip install -c constraints.txt -e ".[train]"
python -m examples.shared.train_marine keuppia_levante --behavior hold --timesteps 5120 --output /tmp/keuppia-hold
```

Read `reports/summary.md` in the run directory to compare the trained policy with neutral controls
at 2 ms and 1 ms. The [shared swimming tasks](../shared/SWIMMING.md) describe what each behavior
measures. These experimental runs do not certify a policy.

## Historical tabletop arm trial

This dry, fixed-base reference models a life-size *Keuppia levante* with eight flexible arms.
Three pull-only spatial tendons actuate the forward arm. The other seven bend passively at
their joints under gravity and surface contact. The replay shows the active arm curling
across the deck, followed by an opposing tendon pull and release.

[Animal profile](https://mesozoiclabs.com/animals/keuppia_levante) · [Aquatic modeling guide](https://mesozoiclabs.com/docs/aquatic-models)

![Scripted tabletop arm trial](arm.gif)

### Reproduce the trial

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

### Body and mechanism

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

### Visible anatomy

The holotype preserves eight similar arms and paired rows of circular suckers that decrease in
diameter from about 5 mm at the base. Figure 3B shows the two rows aligned. Impressions suggest
a broad junction between the sac-like mantle and the head. The model follows those features with
a continuous mantle and head surface, tapered arms and two rows of recessed cups per arm.
The amount of webbing and the fin outline are unresolved in this specimen. The reconstruction
keeps the arm bases close to the crown and leaves the mantle outline simple.
[Fuchs, Bracchi and Weis, 2009](https://doi.org/10.1111/j.1475-4983.2008.00828.x)

The lateral eye folds, horizontal pupils and short ventral funnel draw on living octopuses.
The rust-colored mottling, mantle depth, eye color, sucker spacing and resting curls are artistic
choices. Each visible arm and its cups bend across the physical links. The links carry the mass
and contacts, and three tendons bend the active arm. Select the `portrait` camera in the
MuJoCo viewer for a close view of the eye and crown.
[Common octopus pupil study](https://pmc.ncbi.nlm.nih.gov/articles/PMC7530272/) · [MuJoCo surface generator](surface.py)

![Earlier and revised MuJoCo surfaces, including the crown and paired suckers viewed from below](../../docs/media/keuppia_levante-comparison.webp)

### Measured result

The 0.32 N pull on line A displaces the tip **107.4 mm** from its settled location
and shortens the line by **2.23 mm**. Lines B and C each apply up to 0.15 N during
return. Once all lines are released, the tip ends **1.26 mm** from its starting
position. The arm rests on the tabletop throughout the main maneuver. The simple
checks require 50 mm of displacement, 0.5 mm of line shortening, a final error under
10 mm, and a finite state with zero MuJoCo warnings. These thresholds describe this
unloaded demonstration. [Full trial output](validation.json)

The trial uses MuJoCo's default soft contacts, which let a loaded arm creep across the deck at
a speed proportional to its load. The return error is therefore the 6 s value of a tip that is
still moving about 1 mm/s. It grows to 4.6 mm by 20 s. With near-rigid Coulomb friction
(`impratio` 1000) the arm stops about 3.2 mm from its start and stays there; the displacement and
shortening change by less than 2%. With that friction, a tip slowly released from a 0.22 N pull
rests about 28 mm from neutral, so no single tension maps to one position. The deck holds the
inner joints still, and the curl happens in the outer ones. These deck contact measurements apply
only to the dry trial.
[Physics review](../../docs/reviews/CEPHALOPOD_PHYSICS_REVIEW_2026_12.md)
