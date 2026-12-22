---
sidebar_position: 4
---

# Mirror Symmetry

A dinosaur's left and right halves are mirror images of each other, and a
level floor has no preferred side. So the right thing to do in the mirror
image of a situation is the mirror image of the right thing to do in the
original: if the animal leans left and should step its left foot out, then
leaning right it should step its right foot out. A policy that behaves this
way is called *mirror-symmetric*.

Stock PPO is never told this. Every joint, foot and sensor is just another
number to it, so nothing stops it from settling into a lopsided habit, such
as leaning onto the edge of one foot or holding one ankle more bent than the
other, and the T. rex hold runs of 2026 did exactly that. Mirror-symmetric
training adds the missing knowledge. It is an option, **off by default**: only
a stage config that writes its keys turns it on (today the T. rex and
velociraptor Hold stages, and the T. rex Recover, which inherits its Hold's),
and with its keys absent training is stock PPO, bit for bit.

## The mirror map

Everything starts from a *mirror map* for the model: for every observation
and every action, which entry is its mirror partner and whether the value
changes sign. The right hip's pitch angle swaps with the left hip's; a
sideways quantity (the body leaning left, a turn to the left, the lateral
command) flips sign; a forward or vertical quantity keeps it.

The map is derived from the model itself, never written by hand.
`environments/shared/symmetry.py` pairs every body, joint, actuator and
sensor with its partner by name (`r_` and `l_`) and checks the pairing against
the compiled geometry; a model that is not a true mirror image is refused. A
new species' map also needs a paired-rollout test like the T. rex's
(`environments/shared/tests/test_symmetry.py`), which runs a situation and its
mirror image side by side and checks that they stay mirror images. The result
is written to `configs/<species>/<embodiment>/mirror_map.json`, which records
the plant's physics and policy-interface digests. A map only loads for the
exact plant it was derived from, so after any change to the model it must be
regenerated:

```bash
# Derive and write a model's map
python -m environments.shared.symmetry --write --species tyrannosaurus_rex --embodiment anatomical

# Check every committed map against a fresh derivation (the test suite runs this too)
python -m environments.shared.symmetry --check
```

The anatomical velociraptor, T. rex and Allosaurus have committed maps. The
T. rex and velociraptor Hold recipes enable the mirror loss; the Locomote
stages train stock PPO from those holds. The shared tests pair noisy Hold
rollouts, stops and mirrored heading requests for every symmetric anatomical
biped, including Velociraptor and Compsognathus. Generate a plant's own map
before trying the loss. A matching rollout establishes physical symmetry.
Compare learned balance and tracking on independent starts before adopting
a training setting.

The full-size Triceratops uses ordinary
PPO or SAC. Its 26 controls and physical contact surfaces mirror left to right, while
the vertex distribution of its rendered face prevents an exact full-scene map.
The two robot models also have physical asymmetries.

## What mirror-symmetric training does

Turning the option on swaps PPO for `MirrorKLPPO`
(`environments/shared/mirror_kl_ppo.py`), which is the stock algorithm with
four additions:

1. **A mirror loss.** For every training sample, the policy is also asked
   what it would do in the mirrored situation, and it is penalised by how far
   that is from the mirror image of what it actually does. The penalty is
   measured in units of the policy's own exploration noise and grows smoothly
   with the asymmetry; its weight is `symmetry_kappa`.
2. **A mirrored critic.** The value network also learns that a situation and
   its mirror image are worth the same.
3. **Symmetric observation statistics.** The running mean and variance that
   normalise the observations are kept exactly symmetric, so mirroring a
   normalised observation is exact.
4. **Tied exploration noise.** Each left joint explores exactly as much as
   its right partner.

The usual alternative, adding mirrored copies of the experience to the PPO
batch, was measured on stored hold rollouts and rejected. Its corrective
push is measured relative to the exploration noise, and a standing policy
explores very little (a few hundredths of an action unit). At that scale a
small asymmetry already pushes most mirrored samples outside PPO's clipping
range, where they stop correcting anything, while the few left unclipped make
the gradient erratic. The mirror loss above keeps pulling toward symmetry at
any noise level, and leaves the PPO update itself untouched.

Training changes nothing about the result's format: a checkpoint is a normal
PPO checkpoint with normal normalisation statistics, and evaluation, reports
and the next stage load it as usual. The checkpoint also records the settings
it was trained with (`mesozoic_symmetry`), and resuming it in the same stage
requires the same settings.

## Turning it on

Add the keys to a stage's `[ppo]` table:

```toml
[ppo]
symmetry = "mirror_kl"          # "none" (or no key) is stock PPO
symmetry_kappa = 0.3            # weight of the mirror loss
symmetry_sigma_floor = 0.01     # smallest noise scale the loss divides by
symmetry_mirror_critic = true   # the mirrored critic
```

The three settings shown are the defaults, so `symmetry = "mirror_kl"` alone
gives the same training. They are what the T. rex hold screen of October
2026 used. Still, write all four keys in a stage that turns the option on: the
stage's training recipe (its `hyperparameters_sha256`) hashes only the keys
its TOML writes, so a default left implicit could later change without moving
that digest. The keys work with `--override` too. Scope them to the stage and
pass all four, since an override without a stage prefix applies to every stage
of the run:

```bash
--override hold.ppo.symmetry=mirror_kl hold.ppo.symmetry_kappa=0.3 \
  hold.ppo.symmetry_sigma_floor=0.01 hold.ppo.symmetry_mirror_critic=true
```

They are part of the training recipe, not of the task: the task fingerprint
does not move.

The stage's model must have a committed mirror map for its current plant;
otherwise training refuses to start. A stage that warm-starts from a checkpoint
trained without the option is refused too, because that checkpoint's
exploration noise and observation statistics are not mirror-symmetric. So
turn it on from the first stage of a chain, or start the stage fresh.

## Two T. rex hold options

The same screen tried two reward changes on the T. rex hold stage, which ship as
`[env]` options, also off by default:

```toml
[env]
lateral_lean_weight = 0.25            # default 0.0: off
lateral_lean_tolerance_m = 0.015      # default 0.015
leg_home_pose_reference = "settled"   # default "keyframe"
```

- **The standing lean term** (`lateral_lean_weight`) rewards keeping the
  body's centre of mass over the middle of the feet, left to right. It is a
  bonus of up to `lateral_lean_weight` per step, which falls to about 37% of
  that at an offset of `lateral_lean_tolerance_m`. It is paid after the
  stance settle (`stance_width_settle_steps`) while both feet carry load
  (`foot_terms_min_support_force`). On a hold stage, which runs no command
  (`command_mode = "none"`), every step's command is zero. The locomote stage, which
  follows a live command, leaves it at 0 in its `[env]` and pays it at a
  zero command through its `[commands.stand_weights]` stand block
  (decision D-D62 (2)).
  It raises every standing episode's return by about
  `lateral_lean_weight` × 800, so enabling it is a reward change (see the
  comment in `environments/tyrannosaurus_rex/base_env.py`).
- **The settled leg target** (`leg_home_pose_reference = "settled"`) centres
  the `leg_home_pose` term on the pose the legs actually settle into when the
  animal stands still (averaged left and right) instead of the authored
  keyframe. On the plants of the screen the legs settled a few degrees away
  from the keyframe at the hips and ankles, and a policy paid for pulling them
  back toward it tipped the body forward. Since physics r13 the servos carry
  the standing load, and the two poses agree within 0.012 degrees. The settled
  pose is measured on the current plant and re-measured with any plant
  revision (a test checks it).

Off, the options change no reward, no logged value and no task fingerprint.
On, they are part of the task like any other `[env]` setting.

## What the screen found

In the October 2026 screen, three T. rex hold seeds trained to 6M steps
with mirror-symmetric training, the lean term and the settled leg target.
The policies came out symmetric (every joint group's median mirror asymmetry
under 0.1 degree), did not fall in any of the 120 final evaluation episodes
and passed the single-heading stance check (`stance_quality/v2`) on two of the
three seeds; the stage's six-heading certificate was not run. They did not
pass the screen's stricter criteria for the foot's front-to-back pressure and
for robustness to action noise, so no stage enabled the options then. They were
kept as tested building blocks for later hold and walking experiments, and
for other species once they have a map.

## The committed T. rex hold

Arm M, chosen on physics r12 and carried unchanged to r13, keeps mirror-KL PPO.
No hold has been trained on r13 yet. Hold scores lean, stagger and foot
pressure from the first step when the physical conditions allow it. It drops
the width bonus. Recover retains the 140-step delay and the settled width
target. The critic clock defaults to off across all species and stages.
The notebook skips Hold even when the clock is requested because Arm M has
no reward tied to elapsed steps.

### Earlier r10 results

Since the maintainer's stance-landing decision of 2026-11-06 the T. rex hold
stage turns them on, in `configs/tyrannosaurus_rex/anatomical/hold.toml`, as
part of the r10 "LTSB" hold recipe: mirror-symmetric training with all four
keys above, the lean term and the settled leg target, `leg_home_pose_weight`
1.0 and `leg_home_pose_tolerance` 0.05, and two more opt-in `[env]` options of
the T. rex env, a penalty on the front-to-back stagger of the feet
(`stance_stagger_weight = 0.30`, `stance_stagger_tolerance_m = 0.045`) and a
penalty that keeps each foot's centre of pressure inside a band along the
foot (`stance_cop_band_weight = 0.30`). Three screen runs of exactly this
recipe, trained with the critic's episode phase on (the notebook's
`CRITIC_PHASE = True`), passed the stage's six-heading certificate on
physics r10. They trained on a branch, so they never count as certified or
as replicates (`environments/shared/run_exclusions.py`); two new seeds, 44
and 43, certified it on `main` on 2026-11-08, each clean on all 40
certificate seeds at every heading. The recover stage inherits the hold's
`[env]` and `[ppo]` tables, so it trains with the options and mirror-KL too.

## The committed velociraptor hold (2026-12-14)

Since the maintainer's decision of 2026-12-14 the velociraptor hold stage
turns on mirror-symmetric training as well, in
`configs/velociraptor_mongoliensis/anatomical/hold.toml`, with all four keys
above at the T. rex's values and the leg term at `leg_home_pose_weight` 1.0
and `leg_home_pose_tolerance` 0.05 (0.5 and 0.20 before). The velociraptor
env has none of the T. rex options (no lean term, settled leg target,
stagger or centre-of-pressure band), so the port is the four keys and the
leg term. Its committed map,
`configs/velociraptor_mongoliensis/anatomical/mirror_map.json`, is
byte-identical to the one the screens trained with.

Under stock PPO the velociraptor hold certified only near-statue checkpoints
of 50k to 300k steps, and the 11M-step finals of the 2026-12-13 pair failed
the certificate on all 40 seeds with the left MTP pad unloaded. Screen runs of
this recipe with the critic's episode phase on certified late checkpoints,
6.7M to 10.8M steps, just above the zero-action statue on all four of their
seeds; the same leg term without the mirror loss did not. The screens trained
on a branch and were judged on an older version of the gate, so only seeds
trained on this config count. The critic phase is optional on this stage. The first certification seed on this config trained with it off
(`CRITIC_PHASE = False`) and certified on 2026-12-16, a late checkpoint at
10.2M steps, so the second seed trains with it off too (decision D-D83):
replication pairs runs by their recipe digest (`run.hyperparameters_sha256`). The locomote stage pays the hold's leg term on
its stand episodes (decision D-D62) and trains stock PPO from the hold; launch
it with `CRITIC_PHASE = False`, since the switch writes `critic_phase` into
every chain node whose reward reads the step count (decision D-D83), which
here is both the hold and the locomote node, and the warm start would re-phase
the critic under a recipe digest nobody committed.
