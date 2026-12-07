# Cephalopod physics review (2026-12-06)

**Scope.** Pull request #715 (`codex/marine-training-readiness` at `65b4275`), which adds Gymnasium tasks for
the two marine references, and the physics of those references on `main` at `9349cd5`:
`examples/nanaimoteuthis_haggarti/` (8 m finned swimmer), `examples/keuppia_levante/` (tendon-driven tabletop
arm), `examples/shared/open_water.py` and `examples/shared/still_seawater.xml`. MuJoCo 3.10.0, Gymnasium 1.3.0,
Stable-Baselines3 2.9.0, CPU only.

**Method.** Five simulator experiments, one per question: swimmer added mass, swimmer propulsion, swimmer
hydrostatics and passive arms, arm contact numerics, and arm tendon mechanics. A second reviewer re-measured
every high and medium finding with independently written scripts and tried to refute it. The review also ran
the Gymnasium and Stable-Baselines3 environment checkers and repeated the pull request's PPO runs. Status
labels below are the second reviewer's: **confirmed**, **corrected** (the conclusion holds and the number given
is the re-measured one) or **single** (measured once, not re-checked). After the changes were written, a
final independent pass re-ran the code checks, re-measured the distillation's numbers like for like and
checked every documented figure against the evidence; its corrections are included. Everything is
simulation; nothing describes the extinct animals.

The pull request's tasks are distilled on top of its commit (section 1.3). The reference-model changes in
section 4 are recommendations only: they move published numbers and the replay GIFs, which need
re-rendering.

## Summary

- **The pull request's API is sound.** Both environments pass the Gymnasium and SB3 checkers, reset
  deterministically and refuse malformed actions. Their scripted controllers succeed on every goal of a dense
  grid. PPO at 16,384 decisions reached 6 of 6 signed goals on both tasks with two seeds. The swimmer's
  success test, though, also passes turns made without any feedback (PR-7). A turn-rate bound now rejects
  turns still in progress. Each episode of both tasks now starts from a random bearing or deck placement that
  shows only in the observed error, so a fixed schedule holds a goal from at most an eighth of the swimmer's
  starts (section 1.3). Partway through each episode an unseen disturbance, a yaw couple on the swimmer and a
  knock that moves the tabletop animal (it overrides the start, so a fixed schedule holds a goal for at most a
  fifth of the knock places), defeats a policy that reads the error once at reset and then plays a
  fixed move; one more reading after the disturbance is still enough (section 1.3). On these tasks PPO held 120 and
  118 of 120 tabletop episodes at 16,384 decisions, and every swimmer episode at 65,536 (section 1.4).
- **The tabletop "hold" was a creep.** MuJoCo's default soft friction lets the arm slide at a speed
  proportional to its load. Under the scripted controller the tip was still moving 0.4–0.6 mm/s through the
  scored second, so success depended on where the episode stopped. `impratio` 1000 gives a true stick.
- **MuJoCo applies only half of the added-mass force.** The engine disables the acceleration reaction
  (`engine_passive.c`, "disabled due to dependency on qacc"), so every link accelerates with its dry inertia.
  Each fin's omitted broadside added mass is 396 kg against 80 kg dry. The retained velocity-only half
  supplies 34% of the fins' thrust and 39% of the turning moment.
- **The swimmer's speed is set by uncalibrated fluid coefficients, not by the stroke.** The fins act as wings
  with lift at most equal to drag. The splayed arm crown gives two thirds of the drag. The stroke runs at a
  Strouhal number of 2.6 and a Froude efficiency of 2.8%. Stroke sweeps found no stroke that is better
  whether or not the added-mass gap is fixed.
- **Both references have bookkeeping that checks out exactly:** neutral buoyancy, tendon moment arms at the
  neutral pose, free-space statics, timestep convergence and the published trial numbers.

## 1. Pull request #715

### 1.1 What holds

| Check | Result |
| --- | --- |
| `gymnasium.utils.env_checker.check_env`, `stable_baselines3.common.env_checker.check_env` | Pass for both tasks; only the expected warning about unbounded observation boxes |
| Seeded reset, repeatability, malformed actions, physics-failure path | Covered by the pull request's tests; all pass |
| Scripted controller over a dense goal grid | Tabletop 17/17 goals in ±40 mm (hold error ≤ 2.4 mm; ≤ 3.6 mm with the distilled task's friction from the fixed start); swimmer 11/11 in ±15° (≤ 1.21°) |
| Step cost | Tabletop 100 decisions/s, swimmer 85 decisions/s on one core |
| PPO, 16,384 decisions, seeds 0 and 1, goals ±⅓, ±⅔, ±0.9 of the bound | 6/6 on every run. One swimmer seed held −13.5° with a 3.0° error and still passed the 4° threshold |
| Merge onto `main` at `9349cd5` | Clean |

### 1.2 Issues

| Id | Severity | Finding | Status |
| --- | --- | --- | --- |
| PR-1 | High | **The tabletop hold is a creep.** Under default friction the tip moves 0.41–0.59 mm/s in the final, scored second, and the error changes sign within it for one goal of twelve. Continuing the same controller to 6 s raises hold errors from 0.15–2.39 to 0.13–3.54 mm. Freezing the action drifts 1.25–1.68 mm over 3 s. | Corrected (the frozen-action drift was misread at first) |
| PR-2 | Medium | **Success does not require stillness.** A controller that dithers or creeps through the goal can pass. | Confirmed |
| PR-3 | Medium | **The seven passive arms are pure overhead.** The active arm never touches them, even at full tension for 3 s in either direction, yet they cost 60% of each step. They also interpenetrate at the neutral pose (K4). | Corrected (gravity compensation must be set before compiling; see section 5) |
| PR-4 | Low | **The ± actions are not symmetric.** Pulling B and C moves the tip 19% farther than line A at the same command (−72.0 vs +60.6 mm after 3 s at full action), because of the guide routing (K5). The scripted controller is unaffected. | Confirmed |
| PR-5 | Low | **The pull request description's PPO results cannot be reproduced from the repository.** The documentation example constructs PPO but never trains or scores it. | — |
| PR-6 | Low | **The swimmer task's difficulty depends on the added-mass gap (S1).** A full action held 12 s turns this model 19.8°; with consistent added mass, 12.3–13.1°. The scripted controller still succeeds, but its ±15° hold error rises from 1.21° to 3.25–3.67° against a 4° threshold. The random-start task (section 1.3) needs turns of up to 16°, beyond that reach, so adopting S1's fix would also mean smaller bounds. | Confirmed |
| PR-7 | Medium | **The swimmer's success test cannot tell heading control from a timed turn.** It checks the final second's mean heading error, not whether the turn has stopped. A constant command scaled to the goal (a = goal/19.3), which never reads the heading, scores 6/6 with holds of 0.28–0.31°, tighter than the scripted controller's 0.29–0.98°, while still turning up to 1.23°/s. Full-left/full-right control on the sign of the error also scores 6/6 (0.31–0.34°) while swinging about 1°/s. The turn-rate bound (section 1.3) rejects turns still in progress, but every episode started from the same state, so a fixed schedule still passed: full action for round(\|goal\|/0.33) decisions, then the straight stroke, scored 6/6, holding within 1.06° at 0.018°/s or less. The tabletop had the same gap: from its fixed start, a single constant pull held for a chosen time held each of its six goals. Random starts (section 1.3) limit such a schedule to at most an eighth of the swimmer's starts and a fifth of the tabletop's (on the tabletop a mid-episode knock now overrides the start and bounds such a schedule instead, to a fifth of the knock places). | Confirmed; addressed by random starts and a mid-episode disturbance (section 1.3), though one more reading of the error after the disturbance still passes (KNOWN_ISSUES) |

### 1.3 What the distilled version changes

| Change | Effect, measured |
| --- | --- |
| `TendonReachEnv` builds its model with `examples.keuppia_levante.training.task_model()`: `impratio` 1000 (default Newton solver, elliptic cones), and the passive arms keep their molded pose with gravity compensation and no contacts | Tip drift under a held command falls from about 1 mm to 0.006 mm per second. The active arm's trajectory matches the reference model with the same friction to 5e-11 m. On one core, decisions per second rise from about 105 to 175 under random actions and from about 110 to 250 under the scripted controller: freezing the passive arms alone gives 2.2–2.7×, and `impratio` 1000 takes back 15–32% |
| Tabletop success also requires a mean tip speed of at most 0.5 mm/s over the final second | The scripted controller's holds measure ≤ 0.006 mm/s. A bang-bang controller near a 20 mm goal measures 208 mm/s at ±0.9 and about 255 mm/s at ±1, and fails |
| Swimmer success also requires a mean absolute yaw rate of at most 0.5°/s over the final second | With the fixed start, ±15° goals and the old gains, the scripted controller turned at most 0.251°/s in its holds on the six goals and 0.315°/s over a 0–15° grid (17/17), the goal-scaled constant command dropped from 6/6 to 2/6 and full-left/full-right control from 6/6 to 0/6, and a full turn for a fixed time followed by the straight stroke still scored 6/6 (PR-7). Random starts limit that schedule to at most an eighth of starts (next rows). PPO needed a larger budget (section 1.4) |
| `FinHeadingEnv` starts each episode at rest on a bearing within ±8° (`start_heading_deg`), turning the animal about the vertical through its root. Goals shrink from ±15° to ±8° of the same fixed direction, the hold tolerance from 4° to 1°, and the scripted gains change from error/6 − rate/10 to error/2 − rate/4 (since 3 × error − 0.75 × rate, below). Forward and lateral distance are measured along the starting bearing | The turn is exact: over four starts and 60 random actions, heading minus start, rates and distances agree to 1.4e-13, and only the heading error differs at reset. A schedule that ignores the heading error makes the same turn from every start, so it holds a goal from at most 1°/8°, 12.5%, of starts. The best of 3,064 fixed schedules per goal, chosen on 20 seeds, held 749 of 6,000 held-out episodes (12.5%). The scripted controller held 180 of 180 goal and seed pairs (worst 0.115°, 0.076°/s) and a 9 × 9 goal and start grid including the 16° turns (worst 0.198°, 0.143°/s). With these gains it turned up to about 18.5° and stopped; the gains before them missed the 1° tolerance on every turn of 14° or more |
| `TendonReachEnv` sets the animal down up to ±25 mm along y (`start_y_m`) by moving the arm crown before restoring the settled state. Goals shrink from ±40 to ±30 mm in the deck frame, and the scripted feedforward aims at the goal minus the start (since replaced, below) | The flat deck moves the arm the same way wherever it sits (to 9e-9 m over 42 schedules), so a fixed schedule holds a goal from a band of starts at most 10 mm wide, 20% of the range (before the knock, which now overrides the start; see the knock row below). No schedule among 5,091 in five families holds a band wider than 10.000 mm, and the best per goal, chosen on 20 seeds, held 19.7–20.0% of 30,000 held-out episodes. A start left only in the arm by an earlier pull did not work: with the old ±40 mm goals, a full counter-pull for 0.3 s and then a constant pull erased it and held all 120 held-out episodes (20 starts, six goals). The scripted controller held 1,224 episodes, the worst within 3.58 mm. The largest move, 55 mm, is within line A's 56.2 mm reach |
| `FinHeadingEnv` applies an unseen yaw couple about the world vertical to the mantle (`data.xfrc_applied`) for one second: 250 physics steps from the step nearest its onset. Its size is drawn within ±450 N·m (`yaw_torque_N_m`) and its onset within 4–8.5 s (`torque_onset_s`), after the goal and the start; `info` reports both and the observation is unchanged. The evaluator runs every goal and start under +450 and −450 N·m, both at 8.5 s (60 episodes). The scripted gains change from error/2 − rate/4 to 3 × error − 0.75 × rate | Full action turns the gliding animal at about 1.8°/s, as a constant couple of about 350 N·m does, so 450 N·m is about 1.3 times the fins' full steering moment. Uncorrected, the couple turns the animal 5.2–6.6° per 1,000 N·m·s, up to about 3°. Replaying the scripted commands recorded with no couple held 78 of 200 random episodes, exactly those turned less than about 1° (the largest shift held was 0.995°, the smallest missed 1.006°), and 0 of 60 evaluation episodes. The best open-loop schedule per move, chosen on 24–30 draws, held 135 of 340 held-out draws (40%), against an analytic bound of about 41–43%: the couple is capped by the swimmer's reach. Before 8.5 s the two evaluation couples cannot be told apart, and over 101 schedules (timed turns, constants, random commands and scripted recordings) they left the final bearing 5.09–5.80° apart, more than twice the tolerance, so a policy that reads nothing after 8.5 s holds at most 30 of 60. The scripted controller held 60 of 60 evaluation episodes (worst 0.063°, 0.107°/s), 200 of 200 random episodes (0.051°, 0.131°/s) and 124 corner cases, including the 16° turn with ±450 N·m at onsets every 0.1 s from 4 to 8.5 s (worst 0.104°, 0.292°/s). The earlier gains ended that turn against 450 N·m still turning 0.52–0.57°/s, and failed. A couple starting at 9 s leaves too little time to settle: even with no turn the animal still turns about 0.9°/s over the scored second. A couple of 500 N·m puts the 16° turn out of reach (0.60–0.65°/s). A second reading at 9 s followed by an open-loop correction held 40 of 40 random episodes, at 8.6 s 39 of 40, and at 6 s 24 of 40. With the couple at zero, episodes are bit-identical to the task before it. A yaw-rate step, a lateral push and a cross-current, each sized for a 2.4–2.7° shift, put the 16° turn out of reach, and a 2 s gust shifted the bearing only 0.11° |
| `TendonReachEnv` knocks the animal once per episode. At a random time within 0.8–1.3 s (`knock_time_s`), on the nearest 2 ms step, it moves the crown, and the arm with it, to a new random place within ±25 mm (`knock_y_m`), drawn after the goal and the start and independently of the start; `info` reports both. The evaluator runs every goal and start under knocks at 1.3 s to −22.5, −7.5, 7.5 and 22.5 mm (120 episodes). The scripted controller aims at the goal measured from the arm's rest, taking the tip's offset from that rest from the observed line lengths as −37 × (ΔL_A − (ΔL_B + ΔL_C)/2); its breakaway tension follows the error, faded within 4 mm, and its gain rises from 12 to 40 | The knock leaves the arm's motion relative to the crown unchanged (to 5e-8 m over 200 random schedules, and within 3 µm on replays of scripted recordings), so after it a fixed schedule ends the same distance from the animal wherever the knock puts it. Such a schedule holds a goal only for knock places within a 10 mm band, at most 20% of the range, even one chosen from the first error: the best of 901 schedules per evaluation goal and start, chosen on 30 knocks, held 627 of 3,000 held-out episodes (20.9%, against an exact expectation of 20.0%). Replaying the scripted commands recorded with no knock held 105 of 500 and 255 of 1,400 random episodes and 23 of the 120 evaluation episodes. Doing nothing holds exactly 30 of the 120, the most a policy that reads nothing after 1.3 s can hold (the knock shows in the speed term as well as the error, so ignoring only the error is not enough). The earlier controller held 25 of the 120; the new one held 120 of 120 (worst 1.94 mm, 0.051 mm/s), 1,900 random episodes (worst 2.63 mm, 0.030 mm/s) and 2,418 corner cases with knock times every 20 ms (worst 2.09 mm, 0.039 mm/s). With the window extended to 1.5 s it missed one of 60 extreme cases. A single read at 1.4, 1.5 or 1.6 s, with nothing before it, held 1,400 of 1,400; a read at reset and another at 0.9–1.2 s held 36–85%. With the knock pinned to the start, episodes are bit-identical to the task before it. A force poke and a table jolt were rejected because their effect jumps at a threshold, and pushes on the arm alone because an open-loop hold at the edge of the friction band absorbed pushes toward rest (45–62% of held-out pushes held) |
| The goal option, bound and parsing move to `MarinePilotEnv` (`goal_key`, `goal_limit`, `self.goal`), with an optional start option (`start_key`, `start_limit`, `self.start`) drawn after the goal from the same seeded generator, then optional disturbance options (`disturbance_options`, `self.disturbance`) and the evaluator's pinned `evaluation_disturbances`. The base takes a compiled model, and it declares the `scripted_action` baseline | The subclasses lose their duplicate option handling; one evaluator serves both tasks. A seed fixes the whole episode, and pinning one option leaves the seed's other draws unchanged |
| `python -m examples.shared.train_marine <task> --seed N` trains PPO on one PyTorch thread and scores it and the scripted controller on the six signed goals, each from five pinned starts at 0, ±0.45 and ±0.9 of the start bound, under each of the task's evaluation disturbances (60 swimmer and 120 tabletop episodes; 30 before the disturbances), printing JSON with the decisions actually trained | Makes PR-5's claims reproducible (results in section 1.4). The starts lie 3.6° and 11.25 mm apart, more than twice the hold tolerance, so a policy that ignores the error held at most 6 of the 30 episodes before the disturbances; on the swimmer a search over goal-and-clock schedules found exactly 6. The tabletop's knock now overrides the start, so its four knock places, 15 mm apart, bound a policy that reads nothing after 1.3 s instead (30 of 120). Starts drawn from seeds 0–4 were rejected: three of the swimmer's five lay within 1° of each other (−4.21°, −3.68°, −3.22°), and such a schedule scored 18 of 30. On one thread a seed gives the same JSON on a machine whatever its core count; with four threads the fixed-start tabletop's seed 0 held 0.14–2.08 mm instead of 0.12–1.94 mm, and ran no faster |
| Tests: every evaluation goal under the scripted controller; equality of the active arm's motion with and without the frozen passive arms; no contact between the active and passive arms at full tension; creep in the reference versus none in the task model; a constant swimmer command that crosses the goal still turning, which must fail; for random starts, the pinned start and seed determinism, each task's motion unchanged by the start offset, and fixed schedules that hold a goal from one start and fail from starts 2° away (swimmer) or from the other four evaluation starts (tabletop); for the disturbances, their seeding and pinning, that nothing observed changes before they act, the couple's exact window, a knock in place leaving the episode bit-identical, a fixed schedule ending the same distance from the knocked animal, replayed commands failing under every evaluation disturbance while feedback holds, and feedback holding the largest turn against the strongest couple and the largest knocks at both ends of the window; a check that MuJoCo still omits the added-mass acceleration term, which the documentation now states; and, in the SB3 job, one rollout of the training script and its report | `environments/shared/tests/test_marine_training.py`, `test_open_water_reference.py`, `test_marine_training_ppo.py` |
| Documentation: the swimmer's physics limits, arm creep and the task physics in both READMEs and the aquatic guide; the guide's training snippet now scores its policy, and the training recipes link to the section by its new name | Sections 2 and 3 |

### 1.4 PPO with the distilled tasks

`python -m examples.shared.train_marine <task> --seed <seed> [--timesteps N]`, on one CPU thread.

**Mid-episode disturbances (the current tasks).** Each controller runs the six signed goals from the five pinned
starts under each task's evaluation disturbances: the strongest couple each way at 8.5 s on the swimmer (60
episodes) and four knocks at 1.3 s on the tabletop (120 episodes). The runs shared a four-core machine with up to
three other jobs:

| Task | Decisions | Seed | Policy | Policy hold error | Policy's largest final-second mean speed or yaw rate | Scripted | Scripted hold error | Wall time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Tabletop | 16,384 | 0 | 120/120 | 0.00–4.63 mm | 0.340 mm/s | 120/120 | 0.01–1.94 mm | 2.2 min |
| Tabletop | 16,384 | 1 | 118/120 | 0.02–4.32 mm | 0.758 mm/s | 120/120 | 0.01–1.94 mm | 2.1 min |
| Swimmer | 16,384 | 0 | 0/60 | 0.25–2.42° | 1.02°/s | 60/60 | 0.00–0.06° | 4.9 min |
| Swimmer | 16,384 | 1 | 3/60 | 0.35–2.52° | 1.01°/s | 60/60 | 0.00–0.06° | 5.1 min |
| Swimmer | 65,536 | 0 | 60/60 | 0.01–0.12° | 0.17°/s | 60/60 | 0.00–0.06° | 15.3 min |
| Swimmer | 65,536 | 1 | 60/60 | 0.01–0.29° | 0.34°/s | 60/60 | 0.00–0.06° | 15.3 min |

A tabletop policy that reads nothing after 1.3 s holds at most 30 of the 120, so both tabletop seeds used what they
observed after the knock. Seed 0 held all 120; its closest holds to the tolerance, up to 4.63 mm, followed the 7.5 mm
knock. Seed 1 missed two episodes after the same knock, from start +11.25 mm with goals of −20 and −27 mm: it held
within 3.15 and 3.54 mm but was still moving 0.65 and 0.76 mm/s. At 16,384 decisions the swimmer policies held 0
and 3 of 60. They had not learned to recover in the 1.5 s between the late couple and the scored second: of their
117 misses, 87 ended more than 1° off and 105 were still turning faster than 0.5°/s. At 65,536 decisions both seeds
held all 60, within 0.12° and 0.29° and turning at most 0.17 and 0.34°/s, so they read the heading after the
couple and corrected in time. The scripted controller held all 60 within 0.06°, 32 of them within 0.01°.

**Random starts, before the disturbances.** Each controller runs 30 episodes: the six signed goals, each from
the five pinned starts. The runs shared a four-core machine with up to five other jobs:

| Task | Decisions | Seed | Policy | Policy hold error | Policy's largest final-second mean speed or yaw rate | Scripted | Scripted hold error | Wall time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Tabletop | 16,384 | 0 | 29/30 | 0.02–5.003 mm | 0.282 mm/s | 30/30 | 0.02–3.58 mm | 2.0 min |
| Tabletop | 16,384 | 1 | 30/30 | 0.22–2.90 mm | 0.153 mm/s | 30/30 | 0.02–3.58 mm | 2.0 min |
| Swimmer | 16,384 | 0 | 28/30 | 0.02–1.09° | 0.27°/s | 30/30 | 0.00–0.11° | 5.5 min |
| Swimmer | 16,384 | 1 | 22/30 | 0.06–1.50° | 0.39°/s | 30/30 | 0.00–0.11° | 5.3 min |
| Swimmer | 65,536 | 0 | 30/30 | 0.06–0.11° | 0.25°/s | 30/30 | 0.00–0.11° | 15.9 min |
| Swimmer | 65,536 | 1 | 30/30 | 0.01–0.12° | 0.11°/s | 30/30 | 0.00–0.11° | 16.0 min |

Both tabletop seeds learned the random-start task at 16,384 decisions. Seed 0 missed one episode, goal +27 mm
from start +11.25 mm, holding 5.003 mm against the 5 mm tolerance. That 15.75 mm move from the arm's rest lies
in the band where the scripted controller also holds least closely. At 16,384 decisions the swimmer policies held
28 and 22 of 30. Every miss was a still hold outside the 1° tolerance (1.05–1.50°, turning at most 0.20°/s),
nine of the ten at goals of −5.33° and −7.2°. Those policies steer by the error, since a policy that ignores it
holds at most 6 of 30, but they do not settle close enough. At 65,536 decisions both swimmer seeds held all 30,
within 0.12° and turning at most 0.25°/s. Their worst holds match the scripted controller's 0.11°, but it holds 16
of its 30 episodes within 0.01° and turns at most 0.07°/s.

**Fixed start (before the random starts).** The earlier tasks, in which every episode started from one state:
goals of ±40 mm and ±15°, a 4° swimmer tolerance with the turn-rate bound, the scripted swimmer's old gains
(error/6 − rate/10) and six episodes per controller. The swimmer's runs went four at a time on a four-core machine:

| Task | Decisions | Seed | Policy | Policy hold error | Policy's largest final-second mean speed or yaw rate | Scripted | Scripted hold error | Wall time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Tabletop | 16,384 | 0 | 6/6 | 0.12–1.94 mm | 0.004 mm/s | 6/6 | 0.95–3.19 mm | 1.7 min |
| Tabletop | 16,384 | 1 | 6/6 | 0.21–1.76 mm | 0.034 mm/s | 6/6 | 0.95–3.19 mm | 1.8 min |
| Swimmer | 16,384 | 0 | 2/6 | 0.79–3.02° | 1.16°/s | 6/6 | 0.29–0.98° | 4.3 min |
| Swimmer | 16,384 | 1 | 3/6 | 0.17–1.25° | 0.81°/s | 6/6 | 0.29–0.98° | 4.3 min |
| Swimmer | 65,536 | 0 | 6/6 | 0.16–0.33° | 0.35°/s | 6/6 | 0.29–0.98° | 14.8 min |
| Swimmer | 65,536 | 1 | 6/6 | 0.04–0.58° | 0.43°/s | 6/6 | 0.29–0.98° | 14.7 min |

Every tabletop policy reached all six goals and held still. On five of the six it held closer than the scripted
controller, whose breakaway feedforward is fixed; at −36 mm the policies held 1.05 and 1.08 mm against its 0.95 mm.
At 16,384 decisions the swimmer policies reached 2 and 3 of 6. They held the bearing within 4° but were still
turning at the end, at up to 1.16°/s against the 0.5°/s bound (PR-7). They were the same policies the earlier runs
trained, which scored 6/6 under the old test. At 65,536 decisions, with the reward unchanged, both seeds reached
6/6, holding within 0.58° and closer than the scripted controller. Seed 1's +13.5° hold turned at 0.435°/s, close
to the bound. A yaw-rate penalty in the reward did not help at 16,384
decisions: with a penalty of 1/15 or 0.3 per °/s the seeds still reached only 2 or 3 of 6 (measured once); the
training budget did.

## 2. *Nanaimoteuthis* swimmer

| Id | Severity | Finding | Evidence | Status |
| --- | --- | --- | --- | --- |
| S1 | High | **MuJoCo's ellipsoid model has no acceleration-proportional added-mass force.** `mj_ellipsoidFluidModel` passes no accelerations to `mj_addedMassForces`. The compiled virtual mass and inertia in `geom_fluid[6:12]` (Lamb's coefficients, matched to 1e-6) enter only the velocity terms and the implicit damping derivative. | Least-squares fits under prescribed sinusoids give an acceleration coefficient ≤ 4e-15 for fin and mantle in all six directions. Pushed from rest, the whole animal's effective mass is its dry 2842 kg. | Confirmed |
| S2 | Medium | **The omitted inertia is as large as the body.** Whole animal: surge 642 kg, sway 1844 kg, heave 2880 kg (dry 2842 kg); roll 1.23×, pitch 0.91× and yaw 0.73× the dry inertia. Fin: 396 kg broadside against 80 kg; flap hinge 98 kg·m² against 23.6 kg·m². | Sums of independent ellipsoids, as MuJoCo assumes. The mantle and head overlap, and the arm crown shields itself, so these are upper-end values. | Confirmed |
| S3 | High | **The retained half drives propulsion and turning.** Over a straight stroke the fins' velocity-only added-mass force averages +98 N of 288 N thrust; in the left turn +72 N·m of 184 N·m yaw moment. The complete force averages near zero. In ideal flow (drag and lift off), the shipped model drifts 0.22 m backward while a complete model swims 0.58 m forward, so the gap also removes genuine reactive thrust. | Fin-only budget, 8–12 s means, 4 ms timestep. | Corrected |
| S4 | High | **Consistent added mass changes the benchmark.** Straight 2.21 m (−8%), turns ±13.3–13.4° (the validator's 15° turn check fails), vertical excursion halves, actuator power +29–34%. Flap peaks reach 77–86% of the 1800 N·m limit; nothing saturates or hits a joint limit. Scaling the servo gains by the hinge-inertia ratio (flap kp 26800, kv 1133; pitch kp 5560, kv 262) restores tracking, and turns then reach 15.0–15.2°, on the threshold. | Two independent implementations (real water mass plus a lagged anisotropic correction; a stateless projected solve) agree at 0.5 ms. | Corrected |
| S5 | Medium | **Joint-armature and isotropic-mass shortcuts mislead.** Lamb's inertia as armature on the fin hinges and the free joint's rotation increases distance 16% and breaks the 1 mm fluid-off check (3.2 mm). Isotropic extra mass adds 2936 kg in surge where Lamb gives 642 kg. | | Confirmed |
| S6 | High | **The fins act as poor wings.** In this model the fin's best lift-to-drag ratio is 0.99, at 45° incidence, because MuJoCo's blunt-drag area is 2.5–3.5 times the true projected area at 10–20°. The repo stroke runs at Strouhal 2.6 (living cruisers 0.2–0.4, Taylor et al. 2003), Froude efficiency 2.8% and dimensionless cost of transport 0.38. | Isolated-fin polar at 0.25–4 m/s. | Confirmed |
| S7 | Medium | **Fin angular drag dominates the power.** With the default coefficient 1.5, the angular term dissipates most of the 2.7 kW put into the water and adds no thrust. Fin `fluidcoef=".5 .25 .5 1 0"` cuts actuator power 45% (2839 to 1574 W) at +2% speed. Turns stay ±19.3°, and the current scripted controller still holds all 60 evaluation episodes of the disturbed task (worst 0.079°, 0.253°/s); the earlier gains held all 30 of the random-start task (worst 0.18°, 0.14°/s). | Knockout attribution, because MuJoCo's torque terms do not add. Its comparison with strip theory depends on the assumed normal-force coefficient. | Corrected |
| S8 | Medium | **The servos do not deliver the commanded stroke.** Pitch reaches 0.51 of 0.67 rad (77%) with 28° lag, flap 0.735 of 0.76 rad with 21° lag, and the realized pitch-flap phase is 83°, not 90°. In vacuum both track within 4%. The commanded 90° phase partly compensates for the lag. | | Confirmed |
| S9 | Medium | **Stroke sweeps exploit S3.** 875 strokes per model variant (period 1–3 s, amplitudes, phase 0–180°): each of the 27 strokes that beat the repo stroke on both speed and power in the shipped model gets 72–142% of its fin thrust from the velocity-only term (17 of the 27 swim backward without it), and speed rankings anti-correlate between the two variants (r = −0.54). Near the current phase, amplitude and period rankings agree (r ≈ 0.9). Keep the repo stroke. | | Corrected |
| S10 | Medium | **The arm crown is a bluff body.** The arms give 66–68% of tow drag, 77% of drag while stroking and 94% of rigid-body yaw damping, and they make the animal directionally stable. 91% of their drag is MuJoCo's blunt term on segments 5–43° off the flow. The first arm section has no joint; it is fixed at 15° or 35° of splay and carries a third of the arm drag. Halving or doubling arm stiffness changes speed by less than 1%. Scaling each arm geom's blunt coefficient by its true projected-area ratio (0.20–0.68) gives +21% distance and turns of 20.2°. | Locked-fin tow tests; frontal drag coefficient 3.9. | Confirmed |
| S11 | Medium | **No righting moment.** Gravity compensation at each link's center of mass makes attitude neutrally stable: a 10° roll or pitch stays at 10°. Over 60 s of straight strokes the trim drifts −1.9° and the body sinks 0.40 m. A couple equal to raising the mantle's buoyancy 5 cm (an assumption; no source found) rights the body and changes 12 s speed and turns by less than 1%. When it rights itself from a pitch, the crown sweeps the body's center of mass 0.35 m in 24 s. | Within 12 s episodes, no action sequence threatens the env's 0.4 m vertical limit. | Confirmed / corrected |
| S12 | Low | Bookkeeping is exact: every body's mass equals 1025 kg/m³ times its ellipsoid volumes, gravity compensation cancels weight to 6.5e-14 m/s², and neither fluid model adds buoyancy. The ellipsoids overlap by 4.5% of their volume, which is counted twice in mass and in the head's frontal drag. | | Confirmed |
| S13 | Low | Confirmed sound: the README table reproduces exactly; results converge from 4 to 0.5 ms; the energy balance closes; arm joints stay inside ±25° (largest 12°) and proxies of different arms never touch: jointed sections stay at least 0.348 m apart while swimming, and the fixed root sections sit 0.073 m apart. | | Confirmed |

## 3. *Keuppia* tabletop arm

| Id | Severity | Finding | Evidence | Status |
| --- | --- | --- | --- | --- |
| K1 | High | **Friction creeps.** Every sticking friction row obeys `efc_vel = −(R/B)·efc_force` (slope 1.000), so a loaded contact slides at a speed that rises with its load: about 0.3 mm/s at 0.02 N and about 1 mm/s at 0.11 N and above (0.4–0.6 mm/s in the scripted holds), faster for higher friction coefficients, the same at 1 and 2 ms. `impratio` 1000 with the Newton solver matches a converged no-slip solve within 0.11 mm at 84% of the default throughput under held commands (about 68% under random actions). `noslip_iterations` ≥ 10 works at about 2.4× the cost. Pyramidal cones and smaller timesteps do not help. A stiffer `solref` (0.004) or `solimp` (0.99 0.999) slows the creep at higher loads (up to 8× at 0.2 N) but does not stop it. CG fails to converge at high `impratio`. | Drift from 3 to 6 s under a held 0.1 N: 2.08 mm default, 0.017 mm with `impratio` 1000. | Confirmed |
| K2 | High | **Friction dominates the arm's elasticity.** With Coulomb-like friction the tension-to-position loop is about 40 mm wide for line A and 57 mm for B and C. A tip released from a full pull rests about 28 mm from neutral. After the tension starts to fall, the tip keeps advancing until about 0.165 N (A); the truly motionless band is about 0.01 N. Under default friction the loop depends on ramp rate. | 10 s and 40 s ramps. | Corrected |
| K3 | Medium | **The published return error is transient.** The trial's 1.26 mm is the 6 s reading of a tip moving about 1.2 mm/s; it reads 0.52 mm at 8 s and 4.61 mm at 20 s. With `impratio` 1000 the trial gives 105.8 mm displacement, 2.20 mm shortening and a stationary 3.15 mm return error. Every solver, timestep and contact variant passes the validator's checks. | 18 variants. | Confirmed |
| K4 | Medium | **Passive arms interpenetrate at the neutral pose.** Six pairs overlap by up to 1.9 mm. The two root contacts settle at 0.77 and 0.57 N against a 0.48 N model weight, and arms 1 and 3 creep 6–7 mm over 30 s, so the model never comes to rest. Giving the passive arms' skins `contype="2" conaffinity="0"` (they keep deck and arm-0 contact) brings the whole model to rest by 3.5 s. Arm 0 is not involved. | | Confirmed |
| K5 | Medium | **Single guides per link make the distal moment arms depend on angle.** Each straight span runs 1 mm on the parent and 19 mm on the child. At the trial's curl, B's and C's yaw moment arm at joint 7 reverses (−0.073 of neutral) while A's grows to 1.33. This causes PR-4's 19% asymmetry. Pairs of guides 0.5 mm either side of each joint reduce it to 4%; fixed tendons with the neutral moment arms remove it. Both variants pass the validator (93.4 and 89.1 mm), and pull request #715's scripted task controller scores 9/9 on them over ±40 mm. In the random-start task they shorten line A's full pull to 49.5 and 47.6 mm, short of the 55 mm largest move, and the earlier scripted controller, before the knock, held 29 and 24 of the 30 evaluation episodes of the random-start task. | Finite differences of tendon length. | Confirmed |
| K6 | Low | **The stiffness law is a robot design, not tissue.** k = 0.010(r/r0)³ + 0.00045 N·m/rad implies a bending modulus of 0.45 MPa at the root (about a Dragon Skin 30-class silicone) rising to 44.7 MPa at the tip. A constant-modulus r⁴ profile leaves the tip too compliant to straighten on the deck and fails the validator (68 mm return error). | Literature values from search snippets only. | Single |
| K7 | Low | **The deck holds the inner joints.** Friction holds joints 0–2 still, or bends them slightly against the command, so the curl is distal. On the deck the tip reaches 10–60% of its free-space displacement. | | Single |
| K8 | Low | Confirmed sound: neutral moment arms equal the guide geometry to four figures; signs are right (A toward +y; B and C split the yaw moment, and their pitch moments cancel); the anchor is on link 7, leaving a 41 mm passive tip; free-space equilibrium matches θ = −J·T/k (within 0.4–2.5% at 0.02 N); tendon spans stay inside the tissue; no joint limit is reached; results are timestep-robust from 1 to 4 ms; the 0.22 N cap reaches 61 mm (+y) and 72 mm (−y). A hardware note: while A shortens 2.23 mm, B and C lengthen only 0.74 and 0.67 mm, so the lines need independent take-up. | | Confirmed |

## 4. Recommendations for the reference models

These move published numbers and replays, so each belongs in its own change with regenerated
`validation.json`, README tables, the aquatic guide and the GIF.

1. **Keuppia friction (K1, K3).** Add `impratio="1000"` to the option element in `build.py` and keep the Newton
   solver. Expected: 105.8 mm, 2.20 mm and a stationary 3.15 mm return error, at about 0.8× the speed. The
   training task already uses it.
2. **Keuppia overlaps (K4).** Give the passive arms' skins `contype="2" conaffinity="0"`, or re-pose arms 1–3
   and the 2/3 and 6/7 curls. Excluding only the root pairs is not enough. Add a validator check that no
   arm-arm pair penetrates at the neutral pose.
3. **Keuppia routing (K5).** Route each line through a guide pair at ±0.5 mm around every active joint (or
   use fixed tendons if a constant-moment-arm ideal is intended). Either shortens line A's full pull in
   `TendonReachEnv` to 49.5 or 47.6 mm, short of its 55 mm largest move, so the task's bounds change with it,
   and the scripted controller's line-length estimate of the arm's rest would need refitting.
4. **Swimmer fluid calibration before any stroke tuning (S6, S7, S10).** Fin `fluidcoef=".5 .25 .5 1 0"` first:
   45% less power, turns ±19.3°. Then consider scaling the arm blunt coefficients by their projected-area
   ratios.
5. **Swimmer added mass (S1–S5).** Keep the documented caveat, or adopt a density-scaled helper: real
   isotropic water mass plus an explicit anisotropic correction between `mj_step1` and `mj_step2`, reset each
   episode. Adopting it requires servo retuning, re-baselined turn thresholds (for example 10°, or nine
   strokes) and a fluid-off control that removes the added mass with the density. Do not add added mass
   as joint armature.
6. **Swimmer righting moment (S11).** If adopted, apply a buoyancy couple on the mantle every step and label
   the 5 cm offset as an assumption.
7. **Validator reporting.** Report steady speed, mean actuator power and realized first-harmonic amplitudes
   and phase. Also report a non-gating trial with the fins' `geom_fluid[:, 6:12]` zeroed, so stroke edits
   cannot silently lean further on S3.

## 5. Method notes

The second reviewers caught four MuJoCo pitfalls, which apply to any future experiment of this kind:

- Changing `body_ipos` or `body_iquat` on a compiled model leaves `body_sameframe` stale, and `mj_setConst` does
  not refresh it, so MuJoCo keeps using the old inertia frame. It biased one implementation's added-mass
  results by up to 4 percentage points until the flag was cleared.
- Clearing `geom_fluid[g, 0]` does not remove a body's fluid force. A body with no flagged geom falls back to
  the inertia-box model. To isolate a geom, keep the flag and zero `geom_fluid[g, 1:12]`.
- Setting `body_gravcomp` on a compiled model does nothing while `model.ngravcomp` stays 0. Set it in the
  MJCF or an `MjSpec` before compiling, as `task_model()` does.
- After `mj_setState`, call `mj_forward` before reading site positions.

The experiment scripts ran in a scratch directory and are not committed. The tests added with the
distilled tasks pin the claims that the documentation now relies on: S1's missing term, K1's creep
and its removal, and the frozen passive arms' equivalence.
