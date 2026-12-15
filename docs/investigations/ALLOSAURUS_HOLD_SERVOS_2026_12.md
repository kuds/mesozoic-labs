# The Allosaurus holds on position servos (December 2026)

On 2026-12-14 the Allosaurus moved to physics and policy interface r3
([`configs/plant_versions.toml`](../../configs/plant_versions.toml) note 28).
Its ten leg joints are now stiff position servos preloaded with the standing
torques, as on the Velociraptor and the T. rex, whose holds certify. Its hold
stage gained hold-quality reward terms and the peers' low-noise PPO recipe.

On r3, zero action stands. The statue passes the six-heading hold check on
all 40 seeds at all six headings. Two 3M-step PPO screens of the committed
hold recipe stayed clean on 40 of 40 at all 15 evaluations of each. Both
final policies pass the six-heading check on 40 of 40 seeds (§6). On r2 no
policy had passed: the two stock hold runs of that day were clean on 0 of 40
at all 136 of their evaluations.

Everything below was measured with MuJoCo 3.10.0, Gymnasium 1.3.0 and
Stable-Baselines3 2.9.0 on a 4-CPU Linux machine. The screens are scratch
runs: they certify nothing and are not committed.

## 1. What the r2 runs learned

The two runs, `20261214_150654` (seed 43, about 5.9M steps) and
`20261214_150845` (seed 42, about 7.7M steps), trained the stock hold
recipe at commit `3056c98` on Colab. They were read on Drive and not
changed there. Neither had a clean evaluation episode. Both learned a
splayed, locked A-frame that steps in place under bang-bang actuation. One
leg works as a kickstand while the other carries the load, so the
bilateral load-share and touchdown-rate bars fail. The policy std fell
from 0.92 to 0.175 without the gate failures improving.

## 2. Why

- **No passive basin.** On r2 every leg actuator was a torque motor around
  the home keyframe's gravity torques. Nothing pulled the body back toward
  home, so zero action fell within a second (86-91 steps). The Velociraptor
  and the T. rex use position servos, so their action zero is a standing
  statue and exploration starts from a stance.
- **Exploration far above the noise cliff.** The hold set no
  `log_std_init`, so PPO started at SB3's std 1.0. In the November review's
  quick tests none of 821 Allosaurus training rollouts reached the horizon.
- **A reward blind to the failing bars.** The hold paid alive, posture,
  drift and energy. Nothing priced one-legged support, saturated actions or
  impacts, which the gate refuses.
- **The gate is not the problem.** The r3 statue clears every bar with
  margin (§4), so the bars are feasible as written. They were not changed.

A config-only screen kept the torque plant and changed the recipe: the
support-conditioned alive bonus, `log_std_init` -3.2, learning rate 1e-4,
gamma 0.98, `target_kl` 0.03 and a [512, 256] network. Over 12 evaluations
to 3M steps it was clean on 0 of 40 every time, with mean returns of 312 to
533 of 2,000. A recipe alone does not supply the missing basin.

## 3. The plant (physics r3)

`scripts/build_anatomy.py` regenerates the MJCF.

| Joint | Torque limit (N·m) | kp (N·m/rad) | kv (N·m·s/rad) | Home target (rad) |
|---|---|---|---|---|
| hip roll | 9,500 | 95,000 | 6,390 | ±0.0047 |
| hip pitch | 12,500 | 125,000 | 7,510 | 0.0080 |
| knee | 11,000 | 110,000 | 2,970 | −0.0082 |
| ankle | 8,500 | 85,000 | 964 | 0.0174 |
| mtp | 4,000 | 40,000 | 313 | 0.0164 |

- **Stiffness.** Each servo saturates at its old torque limit after 0.1 rad
  of error (`SERVO_SATURATION_RAD`). The animal's whole-body gravity
  stiffness, mgh, is about 27 kN·m/rad for 1,482 kg.
- **Damping.** kv is critical damping on the free-root mass matrix's
  diagonal at home: 2√(kp·M).
- **Preload.** Every home leg angle is zero, so each home target is the home
  torque over kp, and action zero holds the standing torques.
- **Action map.** `home-keyframe-residual-softcubic/v1`, the anatomical
  Compsognathus map (D-D26): the clipped action becomes
  b = 0.05 a + 0.95 a³ of the span from the home target to each joint limit.
  ±1 still reaches the limits for the locomote stage. On the linear map a
  stiff servo turns target noise into torque noise, and the statue's hold
  was clean on 0 of 6 seeds at white noise σ 0.02. Prototype screens set the
  slope. At 0.1 the hold reached the horizon on 5 of 6 seeds at σ 0.10. At
  0.05 and at 0.03 it reached it on 6 of 6, and every slope fell at σ 0.20:
  the cubic term caps the tolerance near σ 0.15. The anatomical
  Compsognathus uses 0.1. The cube is computed as a·a·a, not with numpy's
  `power`. The last bit of `power` depends on the SIMD code the machine
  runs. On a host without AVX-512, the stiff servos carried that bit into
  the cross-machine pilot replay: 1e-9 to 1e-8 relative at the first step
  and up to 2e-7 by the fifth, against a tolerance of 1e-9.
- **Reference walk.** `scripts/reference_walk.py` still solves for joint
  torques. It now commands the target whose servo force averages to that
  torque over the 0.01 s control step, given the joint's velocity and
  solved acceleration. A target without that lead lifted the swing foot only
  0.010 m, below the test's 0.02 m bar. With it the walk reaches 0.344 m/s,
  alternates feet on 13 of 13 steps, clears 0.049 m (0.062 m on r2) and
  slips at 0.010 m/s. On the full walk panel under a matched 0.345 m/s
  command (20 cruise and 5 stand episodes from 3042) it reads as it did on
  r2. Tracking quality after 2 s is 0.800-0.801 (0.14-0.16 a step), and the
  in-tolerance fraction after the settle is 0.958-0.959. Its speed ratio is
  1.001-1.002. `heading_settle` fails on 20 of 20 and is the only failing
  bar: on seeds 3042-3045 the trailing window first reads in tolerance at
  3.46-3.48 s, after the 2.31 s allowance. Its balance controller holds all
  5 stand episodes.

## 4. The statue on r3

The six-heading hold check of the zero action, with
`stance_gate_report.py --zero-action`, on the hold's committed `[env]`:

| Heading | Clean | LCB95 | Full horizon | Reward |
|---|---|---|---|---|
| −90° to +180° (six) | 40/40 each | 0.9278 | 1.0000 | 2995.3 |

40 of 40 seeds are clean at every heading. The worst settle peak is
1.021 body weights (bar 1.5), the worst window displacement 0.009 m (bar
0.10) and the lighter foot's worst load share 0.4996 (bar 0.40).
`zero_action_baseline.py --model-id allosaurus_fragilis anatomical
--episodes 40 --seed 3042` gives 2995.27 ± 1.47, with all 40 episodes
reaching the horizon.

White action noise through the committed map, 20 seeds from 3042, heading 0:

| σ | Full horizon | Clean | Mean return | Worst settle peak (BW) |
|---|---|---|---|---|
| 0 | 20/20 | 20/20 | 2995.5 | 1.02 |
| 0.05 | 20/20 | 20/20 | 2983.3 | 1.40 |
| 0.10 | 20/20 | 0/20 | 2896.3 | 2.00 |
| 0.15 | 16/20 | 0/20 | 2436.2 | 3.15 |
| 0.20 | 3/20 | 0/20 | 1484.1 | 4.93 |

At σ 0.10 every episode fails the settle peak bar. The gate evaluates the
deterministic policy, so this measures training rollouts, not certification.
The table was measured again after the cube of §3 moved to products, and
it is the same to the digits shown.

On the locomote stage the statue stands every episode to the 3,000-step
horizon: 6784.91 ± 2743.77 over 40 episodes from seed 3042. It walks
nowhere, so each cruise episode fails the speed and tracking bars
(`tests/test_locomotion_walk.py`). On r2 it fell in every episode. A walking
policy must now out-earn standing still through the tracking term.

## 5. The hold recipe

### Hold-quality terms

Each term is opt-in, off by default, and leaves the task fingerprint
unchanged while off (`AllosaurusFragilisEnv.OPT_IN_TASK_KWARGS`). The hold
turns them on in `hold.toml`, and the locomote stand block pays the same
weights on zero commands.

| Term | Weight | Setting | Prices |
|---|---|---|---|
| `bilateral_support_weight` | 0.5 | saturation 5,800 N (0.40 BW) per foot | the weaker foot's load, per substep |
| `leg_home_pose_weight` | 0.5 | tolerance 0.10 rad, broad 0.25 × 6 | the ten leg angles about home |
| `action_saturation_weight` | 0.5 | \|a\| above 0.9 | bang-bang actuation |
| `action_jerk_weight` | 1.0 | | the second difference of the action |
| `floor_impact_weight` | 1.0 | above 1.4 BW, capped at 1 BW | the peak substep floor force |
| `airborne_substep_weight` | 1.0 | every foot ≤ 0.1 N | substeps with no foot loaded |
| `spin_penalty_weight` | 0.1 | | pelvis angular velocity |

The ceiling is 3 points per step. It is made up of alive (1), posture
(1), bilateral support (0.5) and leg pose (0.5).

### Calibration

Each row is per 1,000 steps, each term at weight 1, and two seeds per policy
on r3. The rule is the raptor's: each term must price its hack above that
hack's gain, and at the starting σ the penalties may cost no more than about
a tenth of the alive bonus.

| Policy | Bilateral | Leg pose | Other terms |
|---|---|---|---|
| statue | 998.4 | 999.9 | impact −0.17, spin −0.48 |
| scripted balance | 998.7 | 969 | |
| scripted uneven load | 757 | 805 | drift −58; clean 0/2 |
| noise σ 0.05 | 978 | | jerk −0.9, spin −1.4; clean 2/2 |
| noise σ 0.10 | 835 | 999 | impact −10.3, jerk −3.7, spin −3.5 |

The uneven controller keeps both feet down while shifting its load. At the
committed weights it scores 218 below the statue on the two quality terms
alone. Static posture hacks fall on r3 before they can be priced: splay 0.1
and 0.2 rad, lean 0.05, crouch 0.1, pitch 0.1, toe 0.1, and splay or crouch
under σ 0.10 noise all fall within 137-395 steps. Only near-home postures
stand passively. With the committed weights the statue scores 2995.3 of
3,000. Under σ 0.10 noise it scores 2896.3, 99 below the statue and a tenth
of the alive bonus.

### PPO

After the Velociraptor's hold recipe:

- `log_std_init` −2.3, std 0.10, inside the tolerance of §4;
- learning rate 3e-5 on a cosine schedule to 5e-6;
- gamma 0.98 and `target_kl` 0.03;
- a [512, 256] network.

The T. rex starts at −1.5 on a linear schedule. The raptor's entropy bonus
(`ent_coef` 0.005, decayed to 0 by 7M) is left out, so `ent_coef` stays
SB3's 0, the recipe the screens of §6 ran. Without it the policy's std
falls from 0.10 to about 0.06 by 1.3M steps and to 0.052 (smallest 0.033) by
3M on both P1 seeds. The raptor's hold also trains with mirror-KL PPO since
2026-12-14 (#766); that part is deferred here (§7).

The rails follow the raptor's and are anchored on the r3 statue:

- `min_avg_reward` 1800 (0.60 × 2995.3), up from 1200;
- a collapse backstop at 0.45 × 2995.3 with a 1M-step warmup;
- `statue_constants_physics_revision` 3.

The reward rail only tightens: the statue and every P1 evaluation (§6)
clear it by about 1,200. As on the other D-D74 biped, the
certificate rolls no statue panel. Its floor-truth bars are unchanged.

## 6. PPO screens

Each screen evaluated the deterministic policy on 40 episodes at 0°, every
200k steps (250k for Z), and counted `screen_v2` clean episodes.

| Screen | Plant and recipe | Result |
|---|---|---|
| Z | r2 torque plant, recipe-only change (§2) | 0/40 at all 12 evaluations to 3M (seed 42) |
| P0 | r2 plant with an applied home PD prototype and a torque residual | 40/40 at every evaluation to 800k, both seeds |
| S1 | servo prototype, soft cubic 0.05, alive and PPO recipe | 40/40 at 200k and 400k, both seeds; mean 1994-1996 to 600k |
| P1 | the r3 code and `hold.toml`, before the cube of §3 moved to products | 40/40 at all 15 evaluations to 3M, both seeds: see below |

P1 ran `python -m environments.shared.train --species allosaurus_fragilis
--embodiment anatomical train --stage hold --timesteps 3000000 --seed <seed>
--eval-freq 200000 --post-eval-episodes 0` from the change's tree, seeds 42
and 43 side by side, in 90 and 86 minutes:

| Seed | Evaluations | Clean | Mean return | Lowest episode | Final std |
|---|---|---|---|---|---|
| 42 | 15, 200k to 3M | 40/40 at each | 2994.0-2997.1 | 2987.98 | 0.052 |
| 43 | 15, 200k to 3M | 40/40 at each | 2994.3-2997.3 | 2989.84 | 0.052 |

Both end 1.8 above the statue's 2995.3, of a 3,000 ceiling. No evaluation
came near the reward rail or the collapse backstop. P1 started before five
later edits. Four leave its rollouts unchanged: the rails of §5, the spin
diagnostic's key name (`spin_instability`, the peers'), the airborne term's
divisor for a posed state (a stepped state has five rows either way) and
the policy probe's bank. The fifth takes the action map's cube as a·a·a,
not with numpy's `power` (§3). That moves the last bit of some servo
targets at each step, so P1, which ran policy interface `sha256:0e9dc859…`,
does not replay bit for bit on the committed one (`sha256:fe4bfb13…`).

Each final policy was then put through the six-heading hold check:
`stance_gate_report.py --species allosaurus_fragilis --embodiment anatomical
--model <run>/models/stage1_final.zip --vecnorm
<run>/models/stage1_final_vecnorm.pkl`.

| Seed | Seeds clean at every heading | LCB95 | Episodes clean, pooled | Reward at each heading |
|---|---|---|---|---|
| 42 | 40/40 | 0.9278 | 240/240 | 2996.6 |
| 43 | 40/40 | 0.9278 | 240/240 | 2997.0 |

Both reports end `GATE: PASS`, and no criterion fails a single episode. The
worst cases on the 0° cell, given as seed 42 / seed 43, are:

- settle peak: 1.100 / 1.046 body weights (bar 1.5);
- window displacement: 0.0060 / 0.0062 m (bar 0.10);
- lighter foot's load share: 0.4954 / 0.4917 (bar 0.40);
- episode yaw change: 2.0° / 1.7° (bar 25°).

Actuator saturation is 0 in every episode. The spawn-grace peak, which is
reported but not gated, reaches 1.69 / 1.51 body weights.

The check was run again on the committed map, after the cube moved to
products. The checkpoints are bound to the old policy-interface digest, so
the report's identity check was skipped for that measurement alone. Both
reports are the same line for line apart from that digest, and both still
end `GATE: PASS`.

These screens show that the policy keeps the statue's stance while it
explores, and that the 3M policy keeps it at every heading. They do not show
that it learns more than the statue. Being robust to pushes is the recover
stage's task. The 3M policies are scratch runs, not committed. The run of
record is still the full 11M hold run with its post-training evaluation.

## 7. Left open

- **Behaviour cloning** is not needed to start from a stance. The untrained
  policy's deterministic action is near zero, which is the statue.
- **Mirror-KL** is deferred. Never warm-start it, or anything else, from
  an r2 checkpoint, whose actions were torque offsets.
- **A noise-tolerance test** like the Velociraptor's and the
  Compsognathus's does not exist yet for the Allosaurus.
- **The statue's spawn basin is narrow.** The hold spawns at
  `reset_noise_scale` 0.005, unchanged by this change; the Velociraptor's
  and T. rex's holds spawn at 0.05. With the zero action, 20 seeds from
  3042, heading 0, the r3 statue reaches the horizon on 20/20 seeds at
  0.005 and 0.01, 17/20 at 0.02, 9/20 at 0.03 and 2/20 at 0.05. The
  Velociraptor's statue holds 10/10 at 0.05. Every r3 fall is the same:
  the legs stay at home, and the body rocks in pitch, with a period of
  about 350 steps, as one piece on its feet. The whole-body centre of mass
  starts ahead of the foot bodies: 0.091 m in the home pose, 0.04 to 0.13 m
  across the spawns at 0.03 and 0.01 to 0.15 m at 0.05 (the pelvis stays
  behind the feet throughout). On the backward swing the centre of mass
  passes behind the feet, the toe capsules lift, and the body tips back over
  the rounded heel pads until the tail touches the floor (`body_contact`).
  Stiffer servos widen the basin at 0.03: 0/20 at kp × 0.5, 9/20 at × 1,
  18/20 at × 2 and 20/20 at × 4 (kv × √f, key ctrl / f). A stiffer plant,
  or a home pose with more forward margin, would need its own revision,
  goldens and screens. PPO widens it without being trained there. On seeds
  3042-3051 the P1 seed-42 policy at 800k, trained at 0.005 and run
  deterministically, reaches the horizon on 10/10 at 0.005, 9/10 at 0.03
  and 6/10 at 0.05. The statue reaches it on 4/10 and 1/10 of the same
  seeds. Raising the spawn noise toward the peers' 0.05 is a recipe
  change for a later screen.
- **The reference trial** (`data/reference_validation.json`), the walk
  video and the footfall figure are r2 recordings. The r3 figures are in §3;
  re-recording the video needs a renderer.
- **The locomote `[ppo]`** keeps the r2 hold's settings until a locomote
  screen on r3. On r3 the statue stands in locomote, so a walking policy
  must beat it through tracking.
- **The rollout goldens.** The command-free golden of decision D-D61 keeps
  its Allosaurus hold capture as the record of that tree. The stage is
  replayed from its own fixture, captured on this change
  (`none_stage_rollout_golden.py --allosaurus`), as the adult Triceratops's
  is. The Phase D pilot golden keeps its Allosaurus pilot in the same way.

## 8. Reproduction

From the repository root on the change's tree:

```bash
python environments/shared/scripts/stance_gate_report.py \
    --species allosaurus_fragilis --embodiment anatomical --zero-action
python -m environments.shared.scripts.zero_action_baseline \
    --model-id allosaurus_fragilis anatomical --episodes 40 --seed 3042
python -m environments.shared.scripts.zero_action_baseline \
    --model-id allosaurus_fragilis anatomical --stage 2 --episodes 40 --seed 3042
python -m environments.allosaurus_fragilis.scripts.audit_hold --controller balance --seed 3042
pytest environments/allosaurus_fragilis/tests
```
