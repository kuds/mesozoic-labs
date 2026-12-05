# 60 cm Triceratops build: independent engineering review

- **Date:** 5 Dec 2026.
- **Reviewed:** `main` at `15738acc`; the hardware build records on branch `claude/pensive-pasteur-o3bqtv` at
  `24e79822` (`hardware/triceratops_build/`); the first-round stance results on the owner's Google Drive (runs
  `trike60-main-stance1` and `trike60-main-stance2`, 30 Nov 2026).
- **Asked:** is the 60 cm build feasible, can it be built, do its mechanics hold, can it stand and walk, where does
  the project stand, and what should change.

**Basis.** Nothing is built, bought, weighed or measured. Every number here is a MuJoCo simulation result on the
adopted model (`sim/generated/trike60_C_closed_capsule_fore128.xml` on the build branch, and its port
`triceratops_horridus/robot` on main), a desk calculation, or a reading of the records, and is labelled *(sim)*,
*(calc)*, *(records)* or *(judgement)*. Most maker datasheet hosts could not be opened from the review session;
drive figures that rest on reseller listings are marked *unverified*.

**Method.** Two passes, each with an author and an independent checker who wrote their own scripts and was asked to
refute the author.

- *First pass, seven areas:* standing; walking; actuation, power and heat; mechanical design and buildability;
  simulation fidelity and sensing; training; cost, schedule and safety. Each reviewer re-simulated or recomputed
  rather than reading the records' conclusions. Of 91 findings, 47 were confirmed, 32 confirmed with corrections,
  none refuted, 2 could not be checked and 10 (eight low-severity, two medium) were not re-checked; the checkers
  added 34 points the reviewers had missed. This document carries the corrected versions.
- *Second pass, three whole-robot configurations:* the fixes from the first pass were composed and tested together
  on a realistic drive model, then attacked. Of 56 claims, 25 were confirmed, 26 confirmed in part, 2 refuted and 3
  could not be checked; the checkers found 38 conditions, inside or just outside the claimed envelopes, where a
  configuration breaks. Composing the fixes changed several first-pass conclusions (section 10), which is why it
  was done.

More than 9,000 simulated episodes and about a dozen short training probes stand behind the numbers. The scripts
were session-local and are not committed; appendix B gives the recipe for the results that matter.

---

## 1. The answer

| Question | Verdict | Short reason |
|---|---|---|
| Can it stand? | **Yes in simulation.** The margins are large on holding torque and fore-aft tipping; sideways is the weak axis. On hardware the stand needs four additions. | Tip-over angles 26 deg sideways and 40 / 45 deg fore and aft; holding torques under half the continuous rating (hind knee 43.5 % of the X4's 7.5 N m, 48 % of the build's 6.75 N m joint-side figure). Holding still it survives a sideways shove of 1.1 m/s-equivalent (14 N s over 0.1 s at body height); a sharp knock tips it at about 0.9 (12 N s) *(sim, reproduced)*, and a 0.1 s shove 0.55 m above the floor tips it at 9 N s *(sim, one checker's run)*. A stiff four-point servo stand is statically indeterminate, so the real robot needs a softer standing gain, load-equalising trim, joint-zero calibration and physical joint stops. |
| Can it walk? | **Yes in simulation: as a slow, straight crawl with a wide drive margin on mounts that conduct heat, and thinly as a trot on a level floor.** No learned controller that could run on the robot exists. | A lateral-sequence crawl at 0.05-0.10 m/s kept every drive at or under 0.82 of its continuous rating in 64 of 64 conditions, including 16.5 kg, 5 deg slopes in any direction and the pessimistic rotor inertia. It was run straight only (no turning, stops, starts or change to the trot), and on a mount that does not conduct heat its margin shrinks to 0.61-0.97, and to 0.77-1.04 if the rotor inertia is also 33 times *(calc)*. The trot at 0.15-0.25 m/s walks without a fall or a slow state on a level floor, but on a realistic drive model its limiting drive runs at 0.7-0.9 of rating in the benign case, and at 0.8-1.0 (0.15 m/s) or 1.03-1.16 (0.25 m/s) once the floor grips and the joint zeros are 0.5 deg out. |
| Do the mechanics hold? | **The drive set is enough to crawl and marginal to trot; the transmission and bearing loading are unresolved.** | Which side of the line the trot falls on depends on two numbers nobody has measured (rotor inertia and the continuous torque on the real mount). In the trot on a level floor at the model's friction (0.85), at 12 times the rotor inertia, the limiting drive is the hind hip pitch X4, not the hind knee. The hind knee limits instead in most crawl conditions and on a slippery floor, and on a heavy build with the high inertia the fore pitch, hind pitch and hind knee drives are within 0.15 of each other. The overhung 28 mm crank and the hip output bearings see loads for which the maker gives no moment rating. The X4 gear train can be judged only against the maker's 30 N m peak torque: simulated gear torque stays under it in steady level-floor walking at 12 times the inertia, reaches 20-50 N m at 33 times, and reaches 34-46 N m in a restart at 0.25 m/s even at 12 times (author's runs only, single-sample peaks). |
| Can it be built? | **Not from what exists.** | There is no CAD. In the model 10 of the 12 leg drives have a structural member passing through the housing. A drive arrangement that clears every housing with the adopted drives and keeps every joint axis, link length and the track does exist *(sim)*; it has not been checked with an X6 at the hip-pitch or hind-knee stations. The legs, hips, chassis, stops and feet still have to be designed. |
| Is the programme feasible? | **Technically yes. Not at $20k all-in. Q3 2027 needs hardware work to start this month and is uncertain even then.** | The project's own parts table lands at $20.8k-$23.6k; a realistic figure is about $24k for the same scope and $26k through a first demo (P90 $29k). Float to 30 Sep 2027 is about five weeks on likely durations, and the chance of being ready by then is somewhere between 5 % and 60 % depending on assumptions; it cannot be narrowed until one hardware task has a measured duration (section 9). No hardware-side work has started: the last 58 build commits concern a simulation certificate that is off the critical path. |

**Terms used in this section** (each is defined in full in the section named).

- *Realistic drive model:* the adopted model with the servo gains the drive documents (kp 500, kd 5), rotor inertia
  12 times the model's (33 times where stated), 0.6 N m of joint friction, 20 ms of command delay and the X4's
  speed-torque limit. It is assumed, not measured (sections 4.3 and 12).
- *Floor that grips (non-creeping contact):* contact settings that stop a loaded foot sliding slowly, which the
  model's default floor allows (section 7).
- *A shove of x m/s (x m/s-equivalent):* a 0.1 s push whose impulse is the robot's mass times x; 1.1 m/s is 14 N s
  (section 3).
- *Comfortable, workable, marginal:* the worst drive's RMS torque is at most 0.70, 0.85 or 1.0 of its continuous
  rating, with no fall and at least 0.9 of the commanded speed (section 10).
- *Wide stance:* the soles commanded 40 mm further out per side by hip abduction, 0.36 m between soles (section
  4.2).
- *Retimed trot:* the build's scripted trot with each foot down for longer; in configuration A period 0.80 s, duty
  0.65-0.70 and `k_pitch` 0, against 0.70 s, 0.55 and 0.6 as committed (sections 4.1 and 10.1).

Four things matter more than the rest.

1. **The records' main walking problem is a controller property, but fixing it does not buy a comfortable trot.**
   The "slow, hot gait" (F26) behind the hind-knee question and the thin walking margins of the readiness review goes
   away with the trot's timing (section 4.1). What is left, on a drive model the hardware could actually be, is a
   trot whose hind hip pitch drives run at 0.7-1.0 of their continuous rating at 0.15 m/s and at 0.7 to about 1.15
   at 0.25 m/s, depending on floor grip, joint-zero accuracy, mass and where the centre of mass sits. The crawl has
   little of that sensitivity.
2. **Two unmeasured drive numbers decide more than any design change tested.** If the X4's reflected rotor inertia
   is 12 times the model's and its continuous torque on the real mount is 7.5 N m, the adopted hardware trots on a
   level floor. If the inertia is 33 times and the mount gives 5.9 N m, the adopted hardware runs at about 1.0-1.5
   of rating on the flat at 15.5 kg, and no single change tested (knee crank ratio, X6 hind knees, battery position,
   wider hips) takes the 0.25 m/s trot clear of its rating (they read 0.97-1.17); X6 hind knees alone bring back
   only the 0.15 m/s trot on a level floor (0.78-0.85 in benign runs). The nearest thing to a fix is X6 drives on
   the four hip-pitch joints and the hind knees (+2.76 kg, +$954). On a level floor at friction 0.85 (the model's
   value) or below, with calibrated joint zeros and the centre of mass at or aft of its adopted position, it is
   workable at 0.25 m/s (0.73-0.79) and workable to marginal at 0.15 m/s (0.72-0.88). It is marginal to failing
   elsewhere, marginal at both speeds if the build's 0.90 pushrod factor is applied, and judged against an X6 rating
   that has no source. One X4 and one X6 on a bench settle which case applies. The parts table already has a spare
   of each and a bench line with a supply, a torque lever rig and a CAN adapter; what does not exist is a bench plan
   for them (the one in the records is the 75 cm foreleg's).
3. **The stance work is off the critical path and will not pass as set up.** The zero-action hold already passes the
   certificate, a policy after one update passes it, every longer run fails it, and the second stance round (D67:
   spin weight x10, smoothness weight x50, 11M steps per seed) will fail the same way (section 8). A pass would not
   transfer either: main's policy reads 15 of 59 inputs the robot will not have.
4. **What blocks a build is mechanical design and bench measurement, and neither has started.** The four items the
   21 Nov review put before any order (send the maker questions, rewrite the bench plan for the 60 cm leg, fix the
   clashes in CAD, close the compute and chassis decisions, D3 and D5) are still open.

What I would do, in order:

1. Read the second stance round at its first 100k-step checkpoint and stop it if it is stepping (section 8);
   certify the zero-action hold as the stance; take the stance stage off the critical path.
2. Send the maker questions, rewrite the bench plan for the 60 cm leg (it is still the 75 cm foreleg's) and order a
   drive-level bench kit: three X4 and one X6, a CAN adapter, a current-limited bench supply for 42-49 V, a lever
   arm and load cell, a Teensy, an e-stop and a contactor (about $1.7k-$2.3k of hardware, *calc*). One X4 and one X6
   serve the measurements of section 10.5; a second X4 loads the first back to back for a heat test; the third, the
   planned spare, completes a first hind leg. The bench supply is a generic lab supply, not the tether and charger
   supply with the 12-week lead (section 9). Measure, in this order: reflected rotor inertia; the gains the drive
   will run and their units; continuous torque on an aluminium and on a plastic mount; command-to-torque delay;
   behaviour above 83 rpm at 48 V. Ask the maker for the output-bearing moment rating and which X6 variant ships.
   Until the bench has decided, keep the four hip-pitch and two hind-knee drives out of the four-leg drive order
   (section 10.5).
3. Close D3 (compute) and D5 (chassis), which the decision log has due on 15 Dec 2026, and start leg CAD, hind
   leg first, on the kinematics-preserving hip layout with forked joints, a straddled crank and energy-sized joint
   stops (section 6). That layout was checked with an X4 at every hip station (smallest gap 5.0 mm), and an X6
   housing is 12.5 mm larger in radius and 6.5 mm longer. **So first check whether an X6 fits the four hip-pitch
   and two hind-knee stations, re-space the hip if it does not, and draw those six stations to accept either an X4
   or an X6**, so the bench result can pick the drive without a redesign. Design the over-speed trip, the second
   contactor, a belly skid or sit pads and the crank and knee guards in before the chassis CAD is frozen (section
   9).
4. Adopt configuration A of section 10 as the reference controller: the crawl as the first gait, the retimed trot
   with the wide stance for level floors, a separate soft standing mode. Re-base the simulated servo on what the
   drive can run, and report every walking claim on non-creeping contact with a joint-zero error as well as on the
   nominal model. Before relying on the crawl, test it turning, stopping and starting and tune its speed tracking:
   it was run straight only and runs 4-15 % faster than commanded.
5. Plan the first public showing around standing and the crawl, with the trot as a stretch goal on a level floor,
   and decide the fallback showing now (section 9). Head, jaw and tail motion (the expression package adopted under
   D14) can be added, but this review did not assess it: the jaw joint is not in the model, the neck and tail servo
   torques looked adequate in one first-pass run that was not re-checked, and the head and tail still need their
   own bearings and hard stops (section 6).
6. Run the own-sensors training on the build stack with the realistic drive ranges randomised (sections 7 and 8).
7. Re-baseline the budget and decide D6 (the T. rex restart), which competes for the same people from March and the
   same money from the second quarter (section 9).

---

## 2. Where the project stands, from the commit history

**Build branch (`claude/pensive-pasteur-o3bqtv`): 272 commits under `hardware/triceratops_build/` in 17 days.**

| Date (2026) | What happened |
|---|---|
| 18 Nov | Build records start: PR #669 review, decision log, 75 cm T20 / T15 models; same day the owner adopts the budget study's option C, 60 cm with the T. rex's drive set of 10 X4 and 2 X6 on 12S (D2) |
| 21 Nov | First engineering review of the 60 cm design (`REVIEW_60CM.md` at `2ac57608`): gait an early prototype, parts and CAD not order-ready; sets a four-item gate before any order |
| 22-26 Nov | Capsule sole and passive ankle (D19), 128 mm upper foreleg (D25), flat-ground scope (D28); four learned policies on the build stack meet the speed and heat rules in the records (with 11 inputs the robot will not have; this review did not re-run them) |
| 27 Nov | Readiness review; the model is adopted for building (D41) |
| 28 Nov | Packaging and pushrod findings F22-F24; form-factor study 50-80 cm (F30-F31); a 50 cm candidate is parked as a fallback and the owner chooses to iterate on 60 cm (D59) |
| 27-29 Nov | Port to the main pipeline as `triceratops_horridus/robot` (design record in main PR #706, the model in #708); sixteen stance bars (D60) |
| 30 Nov | First stance round on main: both seeds fail, 0 of 40 clean (F32) |
| 1 Dec | Stance diagnostic sheet and results |
| 3-4 Dec | D63-D67; round-2 settings on main (#712); round-2 step sheet marked final |
| 5 Dec | No round-2 result on Drive yet |

Of the last 150 build commits, 120 touch `rl/`, 47 the decision log, 14 `sim/`, 8 `design/`, 2 `walk/`, 1
`budget/` and none `bench/`; 78 are text only and 57 subjects name a check, review or wording fix. Of the 60 non-merge
build commits since 29 Nov, all but the first two (58) concern the main-pipeline stance run; the first two finish a
hardware-readings tool. `bench/BENCH_PLAN_FORELEG.md` has not changed since 18 Nov and is still the 75 cm
foreleg's plan. No CAD or board file for the Triceratops exists in either tree *(records, verified with git)*.

**Main:** the robot model, its stance stage and gate, opt-in observation noise, actuation delay and physics
randomisation arrived 27-29 Nov; main's decision D-D80 (a stance hands on the checkpoint its gate statistic chooses)
on 28-29 Nov; the round-2 stance weights on 3 Dec. Main's walk for this robot draws commands from 0.075-0.15 m/s,
never commands a turn, start or stop inside an episode, and its policy reads 15 of 59 inputs the robot will not
have.

**Open owner decisions against their dates** *(records)*: D3 (compute) and D5 (chassis), due from the owner by
15 Dec 2026; D6 (what the T. rex milestone shows, which decides whether the T. rex restarts), D7 (whether to plan
a bench pilot of the PLEM control platform) and D8 (pull-request triage), due by 15 Jan 2027; F12 (hind knees),
open with no date. The decision log calls these two batches decision rounds 1 and 2; they are not the
stance-training rounds of section 8. Decision ids D1-D67 are the build's decision log; D-D70 and D-D80 are main's
own decisions. The renders due 8 Dec were delivered on 22 Nov and redrawn on
26 Nov.

**Reading.** The project has a careful, well-recorded simulation and an adopted model, and no hardware evidence at
all. Since the port, effort has gone to certifying a stand that the plant already has and that would not transfer to
the robot if certified. The readiness review of 27 Nov had the position about right (the records support the owner's
expectation "partly": "in simulation, for straight walking on a flat floor"). What this review adds is the cause of
the slow gait, the size of the margin once the drive model is realistic, and the finding that the stance route
cannot pass.

---

## 3. Standing

**The adopted model stands statically; the margins are large on holding torque and fore-aft tipping, and sideways is
the weak axis** *(sim, reproduced by two independent scripts)*.

| Quantity | Value |
|---|---|
| Mass; centre of mass at home | 12.751 kg; 24 mm ahead of mid-wheelbase, 285 mm high |
| Support rectangle | 521 mm wheelbase by 281 mm track; front share 54.6 % |
| Tip-over angles | 26 deg sideways, 40 deg forward, 45 deg rearward (simulated slope limits 24 / 38 / 43 deg) |
| Holding torque at home | fore elbow 3.1 N m (26 % of the X6's 12 N m; 29 % of the build's 10.8 N m joint-side figure), hind knee 3.26 N m (43.5 % of the X4's 7.5 N m; 48 % of the build's 6.75 N m joint-side figure, the base used in the bullets below), roll 1.1, pitch 0.5-1.0 N m |
| Shove tolerance holding still | Sideways, pushed at the chassis: a 0.1 s shove of 1.1 m/s-equivalent (14 N s) is survived and 1.2 falls; a sharp knock (0.02 s, or an instant velocity step) is survived at 0.8-0.9 and falls at 0.9-1.0 (the 0.02 s knock: 10 N s survived, 12 N s falls); a 0.1 s shove 0.55 m above the floor, about horn and frill height, is survived at 8 N s and falls at 9 N s (one checker's run). Fore-aft never tips to 3 m/s (slides) |
| Floor friction, servo gain | stands at friction 0.05 and at gain x0.02 |
| One servo dead | stays up in the three cases tried (with a dead hind knee it is a diagonal stand near rating) |
| Stand-up from the power-off rest pose | succeeds with a 1-3 s joint ramp, peak 7-16 N m, no drive at its limit; it relies on joint stops that do not yet exist |

Sideways is the weak axis: the track (281 mm) is narrower than the centre of mass is high (285 mm).

**What will not carry over to hardware as it stands:**

- **STAND-1 (medium to high). The four-point stand is statically indeterminate on stiff position servos.** At the
  model's gain, 1 mm of leg-length error moves 7 N between the diagonals on the simulator's creeping floor and 11-15
  N on a floor that grips. A joint-zero error of 0.25-0.5 deg takes the lightest foot below 17 % of the total floor
  load, the least that main's stance gate (the "certificate" of section 8) lets the lightest foot carry (an even
  share is 25 %); about 1 deg leaves the robot on three feet with a hind knee at 6.7 N m, which is 99 % of the
  build's own joint-side rating. The stand is bounded (worst case is a diagonal stand, not a fall), but the
  zero-action hold (no policy output, the servos holding the home pose; the records call it the statue) passes the
  certificate only because the simulated zeros are exact. The same is true horizontally, which the simulated floor
  hides: a 10 mm mismatch between where a foot stands and where its servos aim it holds 6.4 N m in a hip pitch drive
  (85 %) on a grippy floor.
- **Remedies, tested together in the second pass** *(sim: +-0.5 deg zero errors on all twelve joints, a 3 mm shim
  under one foot, realistic drive)*: on the walking gain (kp 500) the lightest foot averages 8-9 % of the weight and
  in the worst draw goes to zero, with a hind knee at 6.4 N m. On a standing gain of kp 150 the lightest foot keeps
  14 % of the weight in the worst draw (4-6 % on soles that do not slip) and the worst drive is 4.4 N m. Adding a
  slow load-equalising trim driven by drive torque estimates (no foot load cells) lifts the worst draw to 16-21 %
  (12.5-17 % on soles that do not slip), depending on how the +-0.5 N m torque-estimate error is distributed. The
  trim bounds the bad draws; it does not guarantee the certificate's 17 % share. Switching between the standing and
  walking gains over 0.5 s was benign in the author's runs (two cells; not repeated by the checker). Joint zeros
  still need calibrating to 0.25-0.5 deg with a fixture and software offsets; rod-length adjustment on a 28 mm crank
  cannot do it (0.25 mm is 0.5 deg). The standing mode must be an impedance mode with no integral action: a position
  loop with an integrator turns any 1 mm error into a three-foot stand.
- **STAND-6 (medium). A power cut drops the body onto the knee and elbow joint limits within about 0.15 s** (50 mm
  at up to 0.9 m/s; it comes to rest 100-130 mm lower), and those limits do not exist as hardware. The stop torque
  depends on how soft the stop is: 19-29 N m with 4 deg of give, 73 N m with 0.8 deg, over 200 N m for a hard metal
  stop. Design the stops at the joints, with at least 4 deg of elastomer travel (about 5 J arrives at the four
  flexion stops), never on the crank or rod.
- **A three-leg hold is a time-limited pose.** With the body shifted for a true tripod the loaded hind knee holds
  6.7 N m, 0.99 of its rating, at 12.75 kg. Without a shift (one hind foot's target raised 20 mm on the walking
  gain, wide stance) the other hind knee reads 0.93-0.95 at 12.75 kg (6.3 N m on the checker's simulation and 6.4 N
  m on the author's, over 6.75) and 1.13 at 15.5 kg, but the third foot then carries 4 % of the weight, so that is a
  two-foot diagonal balance with almost no margin. Lifting a fore foot from the home stance is statically unstable
  (the centre of mass is 11-12 mm on the fore side of both diagonals), so any static gait needs a body shift first.
- The passive ankle and capsule sole do nothing at the stand. The model gives the ankle an assumed damper
  (0.09 N m s/rad) and an armature that a motorless joint will not have, so the real foot is lighter and would
  flap near 23 Hz; specify a damping element of about 0.02 N m s/rad.

**Verdict: stands. Works with changes** (soft standing gain with trim, joint-zero calibration, joint stops).

---

## 4. Walking

### 4.1 The slow gait is a controller property

The build's scripted trot as committed in `walk/walk60.py` (the "frozen trot" below, the records' own name: period
0.70 s, duty 0.55, stance pitch-correction gain `k_pitch` 0.6, `k_roll` 0.6, lift 35 mm) drops into a slow,
nose-up gait with the hind knees over their rating after pushes, small slopes or a small aft shift of the centre of
mass (payload, a softer gain and delay also trigger it at the model's 1 ms physics step and fade at finer steps).
Finding F26 records it; the failed simulation checks of the form-factor study, the thin margin of the readiness
review and the hind-knee question F12 all lean on it.

In the first pass three studies, working separately, each removed it by changing only controller settings, on the
model's own servo *(sim)*: `k_pitch` 0 at the neutral stance (0 slow in 374 episodes over 43 conditions, against 76
slow in the matching 140); duty 0.65 with period 0.80 s at both stance widths (0 slow in 90 disturbed episodes
against 27 of 45); period 0.85 s alone at the neutral stance (17 of 17 clean, also at 15 kg and on 5 deg).

The second pass tested them together, at both stance widths, on the realistic drive model *(sim, 666
episodes, reproduced by the checker in 368)*. **They are not one fix. Only the longer duty survives.**

| Duty, over every period and `k_pitch` tested | Slow cells in the factorial with a backward push (both stances, inertia 1 and 12 times) | Slow cells under the known triggers at 0.25 m/s (wide stance, inertia 12 times) |
|---|---|---|
| 0.55 (the frozen value) | 17 of 96 | 28 of 84, whatever `k_pitch` or period |
| 0.65 | 0 of 96 | 0 of 84 |
| 0.70 | 2 of 96 | 0 of 84 |

In the factorial, 12 of the 17 slow cells at duty 0.55 and both at duty 0.70 are at the neutral stance with a 1.0 s
period; with the wide stance duty 0.70 had none.


With the wide stance, `k_pitch` 0 at the frozen timing gives a bouncing gait (worst drive 1.10-1.21 of rating) and
period 0.85 s at duty 0.55 a slow one. `k_pitch` 0 is still worth having: it makes an IMU pitch error of +-2 deg
harmless. The mechanism is a rocking mode: at duty 0.55 a diagonal pair stands alone for 1.6-1.8 times the body's
toppling time constant and the fore feet touch down three times a stride (F17). So the frozen trot's recorded
sensitivities (IMU pitch bias, 30-40 ms of delay, a few millimetres of centre of mass, mass) are mostly
measurements of that controller, not of the robot.

### 4.2 The wide stance

Commanding the soles 40 mm further out per side by abduction (0.36 m between soles) is the most useful single
change for robustness *(sim)*. While trotting, sideways pushes of 1.25 m/s-equivalent gave no fall in 144 episodes
with it, against falls from 1.0 m/s without it. It needs 0.159 rad of fore abduction, more than main's roll action
reach of +-0.150 rad, so main needs a reach near 0.20 rad or a wide home pose. It is also what lets a duty-0.70 trot
with a 1.0 s period and the feet 16 mm forward pass main's walk gait clause as written (24 of 24 episodes; 0 of 18
at the neutral track). With a 0.80 s period, the timing of section 10.1, the same trot passed 10 of 18, so the
recommended timing has not been shown to pass that clause. The stance costs 2.4-2.6 N m of standing roll torque (a
third of the roll drives' rating) and, at 15.5 kg, raises the roll torque of a three-leg hold from about 4 to 7 N m
(0.9 of the rating).

### 4.3 What the retimed trot and the crawl do on a realistic drive model

"Realistic" here means: servo gains the drive documents (kp 500, kd 5), reflected rotor inertia 12 times the
model's, 0.6 N m of dry friction per joint, 20 ms of command delay, the X4's speed-torque envelope, the robot's own
sensors only, a 100 Hz controller. The figure in each cell is the worst drive's RMS torque over its continuous
yardstick: 7.5 N m for an X4 and 12 N m for an X6, with the build's 0.90 pushrod factor applied to the hind knee
(6.75 N m) and the fore elbow (10.8 N m). In every flat-floor trot cell that drive is the **hind hip pitch X4**, on
the plain 7.5 N m; in most crawl conditions (52 of 64, on one reading of the checker's result file) it is the hind
knee, on 6.75 N m. All *(sim)*, with the gait of configuration A (section 10).

| Case | Nominal model contact | Contact that does not creep | Plus +-0.5 deg joint-zero error |
|---|---|---|---|
| Crawl, 0.05-0.10 m/s, 12.75-16.5 kg, flat and 5 deg slopes | 0.48-0.82 over 64 conditions, which already include grippy contact and 1 deg zero errors | | |
| Trot 0.15 m/s, flat, 12.75 kg | 0.70-0.72 | 0.77-0.78 | 0.82 |
| Trot 0.15 m/s, flat, 15.5 kg | 0.78-0.81 | 0.91-0.92 | 0.92 (0.98-0.99 with the centre of mass 10 mm either way) |
| Trot 0.25 m/s, flat, 12.75 kg | 0.69-0.80 | 0.82-0.85 | 1.04 |
| Trot 0.25 m/s, flat, 15.5 kg | 0.77-0.86 | 0.93-0.95 | 1.07 (1.03-1.16 with the centre of mass 10 mm either way) |

The table shows 12.75 and 15.5 kg only. The ranges in section 10.1 also cover 14.5 and 16.5 kg; 16.5 kg reads
0.82-0.83 at 0.15 m/s and 0.81-0.88 at 0.25 m/s on the nominal contact, and 0.97-0.98 and 0.95-0.97 on contact that
does not creep. The third-column reading was not run at 16.5 kg; with +-0.5 deg zero errors on the nominal contact
it reads 0.81-0.93 at 0.15 m/s and 0.95-1.11 at 0.25 m/s (two draws).

There was no fall and no latched slow gait on the flat in any of these. Read across a row and the trot goes from
workable to over its rating on conditions a real robot will meet: rubber soles on a show floor grip, and zeros are
never exact. Part of the load appears to be the feet working against each other through the floor: torque rose with
grip in all three studies, though the split was not measured. Zero errors alone, on the nominal contact, give
0.77-1.13 at 0.25 m/s at +-0.5 deg and 0.71-0.92 at +-0.25 deg, which sets the calibration target.

Other limits of the trot on the realistic model *(sim)*:

| Property | Result |
|---|---|
| Rotor inertia 33 times the model's | At or over rating with the same timing and gains, though it still walks: 0.97-1.23 on the flat, 12-18 torque-limit hits per second. A longer period (1.05-1.15 s), kp 300 together with a 1.0 s period, or kp 200 on the unchanged timing (at 0.93-0.96 of the commanded speed) brings a level floor back to 0.72-0.98. Slopes and pushes with the soft gains were not run |
| Limiting drive | Hind hip pitch X4 in all 24 flat trot cells at 12 times the inertia (the hind knee on a slippery floor, friction 0.4, and at 0.15 m/s at 33 times the inertia); fore pitch and hind knee within 0.15 of it at the pessimistic build |
| Slopes at 0.15 m/s | Uphill to 5 deg 0.73-0.86 (0.80-0.95 on grippy contact); 3 deg cross slope 0.76-0.94 (0.84-1.10); 3 deg downhill 0.65-0.77 at 1.06-1.09 of the command with the centre of mass at or 10 mm aft of adopted, and 1.11 at 1.18 of the command with it 10 mm forward at 15.5 kg (nominal contact only); 5 deg downhill runs at 1.10-1.30 of the command (author's runs, not repeated by the checker) |
| Slopes at 0.25 m/s | 3 deg uphill 0.88-1.01; 5 deg uphill slow; 3 deg downhill 1.09 and running ahead of the command; no cross slope supported |
| Steady roll error | The trot is sensitive to it. With the 0.80 s period a 2 deg IMU roll offset costs 0.16; with a 1.05 s period a 1 deg cross slope or a 1.5 deg IMU roll offset puts it over rating. Level the IMU roll zero to under 0.5 deg |
| Centre of mass | At 0.25 m/s the adopted position is the best case (0.69-0.88 over 12.75-16.5 kg). 10 mm aft reads 0.81-0.93 and 10 mm forward 0.90-1.09; at 0.15 m/s 10 mm either way stays at 0.70-0.83 (0.68-0.84 on the author's runs). The frozen trot is sensitive in the opposite direction: it fails with the mass aft |
| Payload | 1 kg above the centre of mass 0.73-0.83; the same 1 kg 0.20 m forward 1.08-1.18 |
| Sideways push while trotting, wide stance | 1.25 m/s-equivalent: 0 falls in 144. 1.5 m/s is the edge (8 falls in 160). A centre of mass 17 mm higher, or (on the 1.05 s gait) a push 0.10 m above the centre of mass, lowers the limit to about 1.0-1.25 m/s |
| Speed | X4 peaks 61-72 rpm at 0.25-0.30 m/s against the 83 rpm cap. Push recovery uses 100-110 rpm, which the drive model allows at reduced motoring torque (full to 83 rpm, zero at 111 rpm). If the real drive faults or stops at 83 rpm at 48 V, the push results in this table are not established for it. The only run with no motoring torque above 83 rpm is from the first pass, on the model's own servo: 0 falls in 28 pushes (side 1.25-1.5, fore-aft 1.0-1.5 m/s-equivalent) |
| Control rate | 100 Hz. At 50 Hz the 0.25 m/s trot reads 0.98-1.07 |
| Delay | 10-30 ms of command delay holds; 40 ms round the loop is the edge at 15.5 kg and above |
| Turning | 0.3 rad/s at 0.71-0.91 |
| Stop and restart *(not repeated by the checker)* | No falls in 36. Even with a ramp, a restart at 0.25 m/s puts 34-46 N m through an X4 gear train against the maker's 30 N m peak torque; at 0.15 m/s 21-26 N m (single-sample peaks at a 1 ms step, so upper-side estimates). Start and stop at 0.15 m/s or below |
| Mass growth | Growth spread over every body, legs included, adds 0.06-0.10 at 0.25 m/s over the same mass as a chassis lump |

On the model as adopted (its own servo, creeping contact, no joint friction) a retimed trot reads 0.61-0.76 on the
flat and climbs 5 deg at 0.24-0.25 m/s with a 0.85 s period at the neutral stance (0.21 m/s at 0.92 of rating with
duty 0.65 and the wide stance). Those first-pass figures are the optimistic reading and should not be quoted for
hardware. Three first-pass results were not repeated on the realistic model: fore-aft pushes of 1.0 and
1.5 m/s-equivalent gave no falls; a 20 mm step is crossed at the default 35 mm lift without losing speed, and a
40 mm step is crossed only with a slow-down and a pitch drive at up to 1.02 of rating (at a 50 mm lift the worst
drive reads 0.78, with pitch-drive speed peaks of 83-105 rpm); and on the flat X4 speed peaks cross the 83 rpm cap
at 0.35 m/s.

### 4.4 What is not established

- **No learned policy exists that could run on the robot.** The build stack's four policies *(records; not re-run)*
  read 11 of 68 inputs the robot will not have; main's reads 15 of 59. The own-sensors training sheet is a draft.
  This review's own 300k-step scout of main's walk stage (one seed, trained from scratch) does not follow commands
  *(sim)*: with its exploration noise it drifts forward at about 0.04 m/s whether the command is 0.04 m/s or zero,
  and without the noise it moves at 0.003 m/s.
- **The scripted trot is brittle.** Three second-pass studies each found a different best timing (0.80 s with duty
  0.65-0.70; 1.05 s with duty 0.60; 1.15 s with duty 0.60 and the hind feet 30 mm aft for a heavy, aft-heavy
  build), the optimum is narrow (at the 33-times inertia, 0.95 s fails where 1.05 s is workable), and neighbouring
  gait cells differ by 0.2-0.4. It shows the robot can trot; it is not a controller to ship.
- **Nothing turns at zero speed**, no steering policy exists, and no gait transition (crawl to trot) has been tested.
- **A cross slope has no working trot above about 1-3 deg**, and downhill the trot runs ahead of the command. At
  0.25 m/s 3 deg downhill is over rating (1.09). At 0.15 m/s 3 deg downhill holds (0.65-0.77) with the centre of
  mass at or aft of adopted and fails with it 10 mm forward (1.11); 5 deg downhill runs 10-30 % fast. Neither has
  been tried with a controller that adapts to tilted ground.
- The lowest leg parts (ankle hubs 5 mm and limb covers 17 mm above the floor) have no collision shapes.

**Verdict: walks in simulation.** The crawl holds its torque margin in straight walking as tested (0.48-0.82 over
64 conditions, with mounts that conduct); it runs 4-15 % faster than commanded, is not in the build's controller
set, and has not been tested turning, stopping, starting or changing to the trot. The trot works with changes on a
level floor and its margin is not established until the drive is measured.

---

## 5. Mechanics: actuation, power and heat

**Drive loading.** On the model as adopted the frozen trot at 12.75 kg, when it is not in its slow gait, puts the
hind knee at 4.1-5.6 N m RMS (0.60-0.83 of 6.75, in 11 of 13 flat runs) and the hip pitch drives at 5.1-5.5 N m
(0.68-0.73 of 7.5) *(sim)*; the hind knee is "at or over rating" only in the slow gait, on a one-diagonal static
hold, above 5 deg uphill, or with payload on a slope. On the realistic drive model the limit moves to the **hind hip
pitch X4** (section 4.3), and at a heavy build with the pessimistic inertia the fore pitch, hind pitch and hind knee
drives sit within 0.15 of each other, so a fix at one joint moves the limit to the next. The X6 fore elbow is not
the limit on the adopted hardware.

| Finding | What it means |
|---|---|
| **The yardstick itself spans 5.1-8.6 N m.** | The X4's continuous torque is 7.5 N m on the maker's 83 rpm row, 8.0-8.5 N m at the 0-30 rpm the legs actually run, and about 5.1-6.6 N m on a mount that does not conduct heat (a bare housing sheds only 0.2 W/K). The 0.90 "pushrod efficiency" behind 6.75 N m has no source; a parallelogram is 1:1 and pin joints lose a few percent. The same 4.65 N m knee torque is 0.54 of rating on a good heat-conducting mount at 27 C and 0.91 on a plastic one at 45 C. Mount every drive on aluminium tied to the structure and measure it. |
| **Rotor inertia is probably 12-33 times the model's** *(unverified datasheet reading)*. | The model uses 0.00324 kg m2 per X4 joint; the reseller figure reflects to 0.039 and the maker's listed figure to 0.106. At 12 times the trot walks with the margins of section 4.3. At 33 times it fails on the documented gains, and gear torque (motor torque less the rotor's inertia reaction) reaches 20-50 N m in steady walking, worst on the fore pitch drives, against the maker's 30 N m peak torque for the X4 (99.9th percentile over the flat cells in the second pass; 34-49 N m single-sample peaks at foot strike on a grippy floor in the first) *(sim; the size depends on contact softness)*. The 30 N m is a peak output torque, not a tooth or shock rating. Measure it on the first drive. |
| **Each hind knee reaches its 18.9 N m limit about 0.9 times a second** (about 0.6 times a stride at the 0.70 s period, or 3,300 times an hour per knee) **and each fore pitch drive reaches 21 N m five or six times a second** in the frozen trot *(sim, model as adopted)*. | There is no peak-torque headroom at the modelled mass, and the limit-torque rod load is a walking load, not a fault load (section 6). |
| **The X6-60's 12 N m continuous figure is a stand-in**, and the X4's 10.5 N m "rated" torque is an intermittent rating that reaches 100 C in 5-12 minutes. | Ask for the X6 equilibrium table or measure it. Every X6 result in section 10 rests on it. |
| **The model's servo exceeds what the drive documents.** | kp 598.5 against a documented 0-500 (one paragraph says 0-1000), and damping 11.5 / 24.5 N m s/rad against 0-5 on older firmware. See section 7. |
| **Run time is about an hour per charge, not 84-96 minutes.** | Central estimate 57-61 min of continuous trotting on 110-117 Wh usable (46-70 min band); the records' figure needs a draw below the low case. Budget 45-50 min per charge of the two-pack set (the two 6S packs in series, 146.5 Wh); that is the high-draw end of the band. |
| **Heat in the trunk is a battery and computer problem.** | The trunk shell is 0.21-0.35 m2 and holds 34-53 W (electronics and four roll drives); sealed it settles 22-67 K above the room on the central estimate (18-82 K at the extremes), which in a 35 C room is 57-102 C against the roughly 60 C upper limit of comparable packs (the chosen pack's own figure was not found). 6-10 CFM of through-flow holds +10 K. The leg drives sit outside the trunk and need conduction paths or vented covers, not trunk airflow. In the model the packs sit 8 mm from a hind roll drive. |
| **Only 4.6-5.8 V separate a full pack from the drives' 55 V limit**, and the ideal diodes block regeneration. | A powered knock-over returns 3-4 J at up to 550 W. Fit about 13 mF at the distribution point or a clamp rated by peak power (5 ohm or less), set the drives' over-voltage trip near 54 V, and drop servo gains on a tilt trigger. |
| **A 100 A main fuse on a 10-12 AWG trunk** leaves 40-100 A unprotected. | All twelve drives stalled draw 40 A; use a 50-60 A fuse and 15-20 A leg fuses, and give the limb power connector a rating. |
| **A knock-over drives X4 joints to 150-310 rpm** against the 83 rpm cap. | Neither the build's training environment nor main's enforces the cap or a torque-speed curve, so a trained policy is free to use speeds the drive is told not to reach. This review's realistic drive model does not stop a joint at 83 rpm either: it gives the full torque limit up to 83 rpm, fades the motoring torque to zero at the 111 rpm no-load speed and leaves braking torque unlimited. Ask the maker what the drive does above rated speed at 48 V. |

**Hardware changes that leave the 0.25 m/s trot at or over its rating by themselves** (0.97-1.17), tested with
a retuned gait on a pessimistic build *(sim, section 10.3)*: a hind-knee crank ratio of 1.2, 1.3 or 1.5 (the
reflected inertia cancels the gain); X6 drives on the hind knees alone; X6 on the hind knee and hind pitch; X6 on
the four pitch joints alone; moving the battery 50 or 100 mm forward; hips 20 mm further out per side. At 0.15 m/s
on a level floor X6 on the hind knees alone does help (0.78-0.85 in benign runs against 0.98-1.25 for the adopted
drives), but it is slow on a 5 deg slope at that speed. From the first pass, on the frozen trot and the model as
adopted and not re-tested with a retuned gait: a straighter hind leg raised the knee torque in the trot (5.1-5.4
against 4.2 N m), and direct-drive knees gave no torque gain at a matched centre of mass (4.94 against 4.95 N m at
16 kg), though they do remove the rod load and about 20 parts.

**Verdict: workable with changes for a slow walker; not established for the trot.** Mounts that conduct, the
retimed gait and a measured drive come first. Whether the drive set needs upgrading is a bench question with a
known answer either way (section 10.5).

---
## 6. Mechanical design and buildability

**BUILD-1 (critical). Nothing can be built from the model as drawn, and no mechanical design exists.** 120 of 4,560
solid-part pairs overlap at home; 26 of those are a structural member entering a drive housing, and 10 of the 12 leg
drives are affected (38.7 mm deep at the hind knee). The parts list has one $2,460 line for "CNC frame and links,
bearings, cast soles, fasteners" and no itemised leg bearing or bracket.

**A buildable hip that keeps the trained geometry exists** *(sim)*. Slide each roll drive 63 mm along its own axis
(fore forward, hind aft, so the centre of mass does not move) and each pitch drive 41.7 mm inboard with its output
face on the link. Every joint axis, link length and the 0.281 m track stay as they are; the smallest drive-to-drive
gap over the whole joint range is 5.0 mm; mass, centre of mass and the trot are unchanged (6 of 6 at 0.235-0.237
m/s). It still needs the frame members redrawn, the range-sensor mount moved, 1.2 mm off the tail base, and the hind
upper link made as a plate beside the knee drive. Moving the leg plane 45 mm outboard, the other option tested,
costs 60 % more roll torque, 15 % more hind-knee torque and 90 mm of width, and is not needed. The layout was
checked with X4 pitch drives. An X6 at those stations (section 10.3) needs 12.5 mm more housing radius and 6.5 mm
more length, which is more than the 5.0 mm gap, and its fit there and at the hind knee has not been checked; the
only X6 stations in the adopted design are the two fore elbows.

| Finding | Status | What to do |
|---|---|---|
| **Overhung 28 mm crank loads the knee and elbow drive bearings.** With the crank at the angles the trot uses, rod force is 1,500-1,640 N at the X6's 42 N m limit and 675-750 N at the hind knee's 18.9-21 N m limit, which the frozen trot reaches about 0.9 times a second at each hind knee (about 3,300 times an hour per knee). At the flexion stop, which the trot does not approach, the rod meets the crank at 43 deg and the same limits give 2.2 kN and 1.1 kN. | Loads confirmed; the ratio to a bearing rating is unknown (the one listing found gives 1.3 kN radial, 1.0 kN axial for the X4, *unverified*) | Make the clevis the link itself: two side plates with both cranks and the rod between them in the leg plane, so the drive output carries torque only. Longer cranks do not fix it. On the first-pass reviewer's assumptions (the overhang makes the bearing load about 2.0 times the rod force on the X4 and 1.7 times on the X6; retailer radial figures of 1.5 kN and 2.0 kN; the drives' limit torques of 21 and 42 N m; the rod at 43 deg to the crank, as at the flexion stop), holding the bearing load to half the retailer figure needs an 83 mm crank at the hind knee and 106 mm at the fore elbow, and still 57 and 72 mm with the rod square to the crank *(calc; the overhang and bearing figures are assumed, and the X4 figure is 15 % worse on the 1.3 kN listing)* |
| **Roll and pitch outputs carry the leg's bending moment**: 15-36 N m peak in the trot. Three quarters of it is intrinsic to a serial roll-pitch hip. | Loads confirmed by a second method; rating unknown | A support bearing opposite each drive (fork or cradle): 30 N m over 60 mm is 500 N per bearing. Ask the maker for the moment rating |
| **A sideways tip-over lands on bare drives, the frill and a horn**: 1.8-2.0 kN on a fore X6, 1.1-1.2 kN on a hind X4, 165-300 N m through a fore roll flange. The impulse that tips the standing robot depends on how sharp the push is: a 0.02 s knock at the chassis is survived at 10 N s and tips it at 12 N s (0.8-0.9 m/s-equivalent), against 14 and 15 N s for the 0.1 s shove of section 3. | Confirmed (order of magnitude; contact-stiffness dependent) | Bumpers help (flange moment down to 61-158 N m) but do not bring it inside ratings; breakaway frill, horn and tail mounts; an overhead tether for all early walking is the only reliable protection |
| **Joint end stops do not exist**, yet the power-off rest pose and the stand-up rely on them. | Confirmed | Section 3: stops at the joints, sized by energy |
| **The ladder chassis is torsionally soft**: 800 N m/rad, 3.1 mm of twist across the track in a diagonal stance, about as much again as the leg servos give. | Confirmed (calc) | A closed section is 29 times stiffer for the same mass, but the bay's electronics do not fit inside an 80 x 60 mm box; a 160 x 80 x 1.0 mm box that encloses the bay gives 66,000 N m/rad at 0.67 kg if its covers are structural. This is decision D5 |
| **Placeholder leg parts fail hand stress checks at the drive limits**: 583 MPa in the 3 x 12 mm strap, 259-380 MPa in the 12.8 mm axle. | Confirmed (calc) | They are placeholders; a realistic estimate for frame, links, joints, feet and fasteners is 2.6-3.8 kg against the ledger's 1.84 kg |
| **Built mass will exceed 12.75 kg.** 47 % of the mass is estimated; the shell in the model covers only an arch over the bay (0.15 m2 of about 1.1 m2); the harness is 0.23 kg for twelve 48 V drives. One reviewer's estimate is 15.5 kg. | The estimate is judgement and cannot be checked without CAD | Track mass per part from CAD. Growth spread over every body, legs included, costs more than the same mass as a chassis lump (0.06-0.10 on the worst drive at 0.25 m/s, 0.02-0.03 at 0.15 m/s, *sim*); growth in the legs alone was not run |
| **Fore-aft centre of mass is a first-order design variable, and the safe direction depends on the gait.** The frozen trot fails with the mass aft (battery 50 mm aft: hind knee 0.63 to 0.92 of rating). The retimed trot is best at the adopted position and fails with the mass forward: at 0.25 m/s 10 mm aft reads 0.81-0.93 and 10 mm forward 0.90-1.09, and a robot on external power with its packs removed (15.9 mm forward) reads 0.89-1.08. Moving the battery is a trim, not a fix. | Confirmed in both passes *(sim)* | Make the adopted position the packaging target, with any error on the aft side and under 10 mm; weigh every build state on four scales; keep the packs, or 1.01 kg of ballast at the pack position, whenever it runs on external power with the packs out; randomise +-10 mm in training |
| **Six drive stations may need a bigger drive.** | Section 10.3 | Check that an X6 fits the four hip-pitch and two hind-knee stations, then draw them to accept an X4 or an X6, and size the chassis, feet and stops for 18.3 kg until the bench has decided |
| **The fore cranks and rod sit 18-28 mm outside the limb cover** at child height, carrying about 0.9 kN at the trot's peaks and 1.5-1.64 kN at the X6's limit. | Seen in passing | Guard or gaiter; with the side-plate link above it moves inboard |
| Bay blocks 0-2.5 mm apart; head and tail hang on servo outputs with no bearing or stop; leg-to-leg clash region (1 % of poses, outside the walking range) | Recorded already or minor | Lay out the bay in CAD; carry head and tail on their own bearings with hard stops; coupled software limit on fore-aft pitch |

Remaining mechanical design before a full build: about 80-125 person-days *(judgement, not checked)*.

**Verdict: does not work as designed, but nothing found requires a different robot.** The joint axes, link lengths
and track can all stay, and so can the size (section 10.4). What is missing is the design.

---

## 7. Simulation fidelity and sensing

The model audit, the agreement between the build's and main's environments and the derivation check all hold.
What does not match a buildable robot:

| Gap | Size | Action |
|---|---|---|
| **Servo model** | kp 598.5 N m/rad, kd 11.5 (pitch, flexion) and 24.5 (roll) N m s/rad on all twelve leg drives; the drive's motion mode documents kp 0-500 and kd 0-5 *(unverified, units unconfirmed)* | Re-base at kp 500, kd 5 or softer and say the loop runs inside the drive. With inertia 12 times the model's the joints are underdamped (damping ratio about 0.5) and the trot of section 10.1 walks a level floor inside its ratings on the nominal contact (0.69-0.86), but not on every reading: on a floor that grips with +-0.5 deg zero errors it reads 0.82-0.99 at 0.15 m/s and 1.03-1.16 at 0.25 m/s. At 33 times the ratio is about 0.35 and it walks at or over its rating (0.97-1.23 on the flat). kp 300 reads lower than kp 500 on the hardest flat-floor reading (0.80-0.97 against 1.03-1.16 at 0.25 m/s) and is worth a proper test |
| **Sensors** | 15 of main's 59 inputs and 11 of the build's 68 have no sensor on the parts list (body velocity, four foot loads, ankle angles and rates) | Minimum set: 12 drive encoders plus IMU gyro and gravity direction, all already on the parts list. Train the actor on those plus history; keep the rest for the critic. The scripted gaits of section 10 already run on that set |
| **Calibration** | The trot needs joint zeros to about +-0.25 deg and a levelled IMU roll zero: on the 0.80 s gait a 2 deg roll offset costs 0.16, and the 1.05 s gait needs under 0.5 deg (section 4.3). The stand needs joint zeros to 0.25-0.5 deg (section 3). Neither procedure exists | A zeroing fixture and software offsets; level the IMU at the stand on a reference surface. The crawl tolerates 1 deg and a 2 deg roll offset |
| **Randomisation** | Friction, mass, kp, force limit, delay (0-10 ms on the build stack, 0-20 ms on main) and zero-mean sensor noise are randomised. kd, rotor inertia, dry friction (zero on every joint), backlash, joint zeros, IMU bias and ground height are not | Add: inertia from 1 to 33 times until it is measured, friction 0-1 N m, kd 3-5, kp x0.6-1.1, backlash, joint zeros +-1 deg, IMU roll and pitch bias +-2 deg, centre of mass +-10 mm, floor friction up to 1.2, ground tilt +-3 deg and per-foot ground height +-3 mm; widen delay to 0-30 ms *(ranges are judgement)* |
| **Contact** | The model's floor lets a loaded foot creep, which relieves the force the feet exert against each other. Contact that does not creep adds 0.07-0.19 to the worst drive ratio | Report every headline cell on non-creeping contact (`impratio` 10 or no-slip iterations) as well |
| **Physics step** | On the model's own servo, torque ratios fall 15-20 % and power up to 33 % when the 1 ms step is refined, and single-sample peaks are not converged. On the realistic servo the ratios move by under 0.02 at 0.5 and 0.25 ms for the trot of section 10.1, and by up to 0.05-0.08 in the other two studies, inside their reading-to-reading scatter | Keep 1 ms for ratios on the realistic servo; treat peak foot loads and gear torques as order-of-magnitude |
| **Backlash** | 10-15 arcmin per drive plus rod-end lash gives 1.8-2.8 mm of fore-aft foot play, more than the stance gate's 0.8 mm drift bar. As a dead band in the servo error it changes the walking ratios little alone (0.66-0.72) and adds to other errors (0.96-1.05 at 15.5-16.5 kg on grippy contact) | Re-state stance bars for hardware to include the dead band; a two-mass backlash model was not run |
| **Control stack** | Drive mode, loop placement, bus layout and estimator are undefined (D3 open) | One Teensy with three CAN buses of four drives at 500 Hz (44-54 % bus load; 250 Hz as fallback) doing interpolation, IMU, leg odometry and the safety monitor; PD in the drives; the hardware stop chain independent of the Teensy. **Gait targets at 100 Hz or faster**: the scripted trot updated at 50 Hz reads 0.98-1.07 at 0.25 m/s against 0.69-0.86 at 100 Hz, so a 50 Hz policy needs its targets interpolated on the Teensy, and that has to be tested in simulation first |
| **Main's observation omits the action-filter state** | The build's carries it | Use the build's layout |

Two "sensor risks" raised in the first pass were downgraded on checking. The IMU pitch-bias sensitivity disappears
when `k_pitch` is 0, and so does the 30-40 ms delay degradation on the model's own servo, so neither is evidence
that a better IMU is needed. On the realistic drive a delay limit stays: the trot of section 10.1 holds to 30 ms
of command delay, with 40 ms round the loop as the edge. The second pass also found the sensor error that does
matter: a steady roll error, from the IMU's roll zero or from a floor tilted 1-2 deg sideways, loads the retimed
trot heavily, most of all on the longer-period gaits.

**Verdict: works with changes.** The simulation is good enough to design against once the servo is re-based and the
drive unknowns are measured; it is not yet evidence about hardware.

---

## 8. Training: the stance rounds and the walk

### 8.1 Round 1, from the Drive results

| | Seed 42 | Seed 43 | Zero-action hold |
|---|---|---|---|
| Steps; Colab time at 4 environments | 11.0M; 22 h 53 m | 11.0M; 23 h 05 m | - |
| Best in-training evaluation | 1499.22 at 800k steps | 1499.31 at 600k steps | 1499.997 |
| Final evaluation at 11M | 1494.26 | 1497.70 | - |
| All four feet loaded (bar 0.98) | 0.32 | 0.52 | passes |
| Touchdowns per foot per second (bar 0.25) | 7.6 | 5.8 | passes |
| Drift (bar 0.8 mm) | 66 mm | 50 mm | 0.1 mm |
| Settle peak floor force (bar 1.23 body weights) | 2.98 | 2.57 | 1.02 |
| Gate | fail, 0 of 40 | fail, 0 of 40 | pass, 40 of 40 |

The table shows four of the certificate's sixteen bars (D60). "All four feet loaded" is the share of time with all
four legs on the floor. The 17 % load-share bar of section 3 is a separate bar on how the load is split: the
lightest foot's share of the total floor load.

The certificate rows are those of the judged checkpoints (the 800k-step save for seed 42, the 600k-step save for
seed 43); the 11M finals also scored 0 of 40. The zero-action drift and settle peak are this review's simulation
(12 episodes at heading 0); its reward and 40 of 40 are from Drive.

Both policies march in place; neither falls. The reward gap between marching and standing still is 0.05 %, and
training made both seeds worse after 0.6-0.8M steps. Only round 1 was on Drive when this review was written.

### 8.2 Why it fails *(sim; reproduced on a second seed with independent training and metric code)*

- **The action scale is 20-40 times too coarse for the tight bars.** One unit of action moves a foot 77-118 mm
  against a leg that is 52-96 N/mm stiff. White action noise of 0.005 of full scale passes; 0.01 breaks the 1.23
  body-weight bar; 0.02 breaks the 0.8 mm bar; PPO starts exploring at 0.2.
- **The reward cannot see it.** At round-2 weights, noise that fails both bars costs 0.96 of 1500 (0.064 %). The
  D67 change adds about 0.8 % of one batch's gradient noise. Smoothness x50 is nearly inert (it prices the action
  after the filter); the change is in effect spin x10.
- **The policy's own gain grows with training** (about steps^0.55 over the first 200k steps; in the round-1 record
  the action jitter then levels off near 0.3 of full scale, 60 times the level that passes): sensor noise through
  that gain becomes foot chatter, then stepping by about 50k steps. A second channel is a slow drift of the mean
  pose (0.5-0.7 deg of joint offset), which alone unloads a foot. 94 % of the noise-driven jitter enters through two
  assumed noise figures (gravity direction 1.15 deg white, joint position 0.29 deg white) that nobody has measured.
- **A policy after one PPO update passes the full certificate** (240 of 240 across headings). The stage certifies
  the plant's hold, not learning.
- Four mitigations were tested to 200-300k steps (lower exploration, a tenth of the action range, no reward
  constant, a tenth of the learning rate): each delays the failure, none prevents it.

**Round 2 as committed will not pass** (estimate under 2 %). On seed 43 at round-2 weights the policy fails the
tight bars by 20k steps, is stepping at 49k, and at 200k reads support 0.68, 3.0 touchdowns per foot per second,
58 mm and 2.2 body weights. **Read round 2 at its first 100k checkpoint**: touchdowns above 0.25 per foot per
second or support below 0.98 there means the same failure, and stopping saves about 22 h per seed. Stopping early
departs from D67, so it is the owner's call.

### 8.3 What to do instead

1. **Do not train the stance.** Certify the zero-action hold (or a 4,096-step policy) as the stance and move on.
   This needs an owner decision (it runs against main's D-D70, under which every stance trains 11M steps, and the
   build's D67, which sets the second round to the full 11M steps per seed) and either a zero-policy checkpoint or a
   manifest change, because the walk declares `warm_start_from = "stance"`. Common practice has no stance stage:
   standing is a zero command inside the walking policy, with a fraction of standing episodes and a stand-still
   posture term.
2. **Stand on hardware by switching to a servo hold** when the command is zero and the body has settled, on the
   soft standing gain of section 3. Feedback at the stand is possible if it is slow: gain-1 joint feedback through a
   0.4 Hz low-pass is 8 of 8 clean.
3. **If a trained stance is kept**, re-base the bars on what a quiet closed loop can do (drift 3 mm, settle peak 2.0
   body weights, as D60 allows) and add a direct load-share or force-ripple term; shrinking the action range alone
   still fails the settle bar by 200k steps.
4. **Put a 200k-step scout with deterministic gate metrics in front of every long run.** Every stance question in
   this review was answered in about 7 minutes of CPU that way.
5. **Train the hardware walk on the build stack** (692-878 steps/s on Colab against main's 137-140) with the robot's
   own sensors and the randomisation of section 7. Take the envelope of section 10.1 as the target the policy has
   to beat, put 0.05-0.10 m/s in the command range, and add a zero-command row (touchdown rate, support, load
   share) to its report: no build-stack policy has ever been checked for quiet standing.
6. **Main's trainer is slow for a known reason and an unknown one.** Two `np.isin` scans cost 28 % of each
   environment step (a lookup table is bit-identical and 1.3 times faster); subprocess environments give another
   1.4 times. Colab is still 2.7-3.8 times slower than this review's 4-core sandbox, and the first thing to check is
   whether the L4 runtime puts a 256 x 256 MLP with four environments on the GPU.

**Verdict: the stance stage does not work as designed and does not need to.**

---

## 9. Cost, schedule and safety

**Cost.** The parts table sums to $17,316 and lands at $20,752-$23,635 on the project's own counting, so the $20k
all-in ceiling (D12) is missed by $0.75k-$3.6k. The 18 Nov accounting that fits inside $20k moves about $2.2k of
bench gear and spares elsewhere without removing it. An independent estimate: the robot's own parts $17.2k (P50);
the D12 scope $23.7k; through a first demo with a road case, barriers and event cover $26.0k (P90 $29.0k). Left out
or under-priced: the frame has no drawing and no quote; duty is applied to the drives only; the M8 steel linkage is
not re-priced; labour is not counted. Priced scope cuts total about $1.95k and do not close the gap. A drive
upgrade, if the bench calls for one, adds $318 or $954 at catalogue prices (section 10.3), small against the rest.
Plan on $26k-$27k all-in with $30k as the cap, or hold $20k for the robot's own parts with a separate line of
$8k-$10k.

**Schedule.** 42 weeks remain to 30 Sep 2027 against 37.5 weeks of likely durations on the critical path (decisions,
leg CAD, one-leg article and bench, four-leg order, lead time, assembly, bring-up, walking, steering, sign-off):
about five weeks of float. The chance of readiness by then is somewhere between 5 % and 60 % depending on
assumptions and cannot be narrowed until one hardware task has a measured duration; a four-week later start cuts it
by a factor of 1.5 to 12 in every variant. The drive bench now also gates which drive goes on six stations, so it
belongs at the front. Long-lead parts the records already know are in neither the schedule nor a first order: the
tether and charger supply (two Mean Well RSP-1000-48, about 12 weeks; the tethered fallback needs one) and the main
fuse (the 100 A Littelfuse BF1, 16-23 weeks). Section 5 recommends a 50-60 A fuse instead, and its lead time is not
in the records, so quote it now. Foot load cells (TE FX29, 21-23 weeks) are not in the adopted design and section
10.6 does not recommend them for walking; if they are wanted after all they need ordering by about 28 Jan 2027. The
drive bench does not wait on the 12-week supply: it uses a generic current-limited bench supply. The T. rex restart
(latest 1 Mar 2027 if D6 keeps it) takes the same people from March and the same cash from the second quarter (its
drive order is $3.5k at list). Decide a fallback showing now: if the four-leg order is not placed by mid-April, Q3
2027 becomes a tethered walk under a catch line or a standing animatronic with simulation video. A showing planned
around standing and the crawl is the lowest-risk version of the full one.

**Safety** *(sim and calc)*.

| Hazard | Finding | Action |
|---|---|---|
| Runaway | A periodic controller fault (targets alternating between extremes at 4 Hz) runs the robot upright at 1.6 m/s: 3.2 m in 2.5 s, tilt under 14 deg, controller alive. The planned watchdog (heartbeat, bus voltage, tilt) does not see it | Add an over-speed trip independent of the main controller. In simulation, cutting all torque 0.1 s after the body's true horizontal speed (any direction, read from the simulator) passes 0.6 m/s holds all 34 tested faults to 1.12 m, and at 0.8 m/s to 1.25 m; at 1.0 m/s it is 1.56 m and 7 of 24 random faults never trip. The robot has no body-velocity sensor, so the trip needs its own speed estimate (for example leg odometry from the drive encoders, or the IMU); that was not tested, and neither was the trip during walking or under pushes. A sideways shove of 1.0-1.25 m/s-equivalent, which the gaits are credited with surviving, is above the threshold and may trip it, and a trip is a 0.13 m collapse. Set barrier distance from the 1.1-1.25 m figure once the estimate and the threshold are settled |
| Stop | A fast power cut is a 0.13 m collapse at up to 0.9 m/s | A belly skid or sit pads in the chassis CAD; a second contactor with monitored contacts; name and bench-test the radio stop |
| Pinch | At the model's joint torque limits: 205-756 N at the fore leg (at the ankle and 50 mm from the pivot) and 1.35-1.98 kN in the fore rod, from the crank square to the rod to the flexion stop (3.1 kN at the stop at the X6's 60 N m peak; section 6 gives 1.5-1.64 kN at the drive's 42 N m over the trot's crank angles). The finger limit for collaborative robots is 140 N. Close to the pivot and in the rod it is still over at half torque (189-378 N at 50 mm; up to 990 N in the fore rod) | Guard the cranks and knee gaps; "stop pressed and contactor open" before any hand enters a leg |
| Tip | 4.1 J tips it sideways; 35 N at 0.55 m does it slowly. A push 0.10 m above the centre of mass fells the trotting robot at 1.25 m/s-equivalent (7 of 8, on the 1.05 s gait) | Rigid low barrier, two people per demo, soft horn tips |
| Battery | 2 x 6S soft-pouch packs, 146.5 Wh, 198 A capability behind a 100 A fuse; the cut-off (D47) is in no wiring design; packs 8 mm from a drive housing | Fix the pack position and a thermal barrier in CAD; wire a cut-off temperature input to the pack face; ask the actual venue for its charging rule |

**Verdict: the programme does not work as planned** on cost and on the order of work; the safety concept needs the
over-speed trip, stops and guards designed in before the chassis CAD is frozen.

---

## 10. Proposed configurations

The first pass produced a list of separate fixes. The second pass asked whether they still work together, on a
drive the hardware could be, and then tried to break the answer. Three studies, each with an author and a checker
on separately written simulation code *(all sim)*:

- **A, corrected 60 cm:** same drives and geometry, controller settings and layout only.
- **B, margin hardware:** what to change if the build comes out heavy (15.5 kg), aft-heavy (10 mm), with the
  pessimistic rotor inertia (33 times) and the non-conducting-mount rating (5.9 N m).
- **C, smaller or simpler:** whether a 50 or 55 cm robot, or a stripped one, is materially safer.

A, B and C are this review's own study names. They are not the size options A-D of the project's 18 Nov budget
study; that study's option C (60 cm with the T. rex's drive set, adopted under D2) is the design all three studies
start from.

Margin labels are the worst drive's RMS torque over its continuous yardstick: comfortable to 0.70, workable to
0.85, marginal to 1.0, fails above that or if the robot falls or drops below 0.9 of the commanded speed.

### 10.1 Configuration A (recommended): the adopted robot, corrected

No change to the drives or the kinematics. The joint axes, link lengths, track, drive set and mass ledger stay as
adopted; the hip drives move and the frame is redrawn around them (section 6).

| Item | Setting | Was |
|---|---|---|
| Hip layout | The kinematics-preserving layout of section 6 | Housings overlap |
| First gait | Lateral-sequence crawl: duty 0.80, 30 mm body sway, feet 12 mm forward, `k_pitch` 0; period 1.6 s at 0.05 m/s and 1.4 s at 0.10 m/s | Not in the build's controller set |
| Trot timing | Period 0.80 s at every speed; duty 0.70 at 0.15 m/s and below, falling linearly to 0.65 at 0.25 m/s; lift 35 mm; no fore-aft foot shift | Period 0.70 s, duty 0.55 |
| Trot feedback | `k_pitch` 0, `k_roll` 0.6 | 0.6 and 0.6 |
| Stance width | Soles 40 mm further out per side by abduction, standing and walking | Track 0.281 m |
| Walking servo | kp 500, kd 5 on the twelve leg joints to start; test kp 300 | kp 598.5, kd 11.5 / 24.5 |
| Standing | A separate mode: kp 150, kd 5, no integral action, a 0.5 s gain ramp to and from walking, and a slow load-equalising trim from drive torque estimates (integrator 1e-5 m per N s at 50 Hz on the diagonal load difference, limit +-8 mm) | One gain set |
| Commands | 0.25 m/s2 ramp on every change; on a stop keep stepping in place until all four feet are in clock stance; restart the gait clock at phase 0; start and stop at 0.15 m/s or below | Ramp at the first start only |
| Sensing | 12 drive encoders and the IMU; stance decided by the gait clock | Controller reads foot loads |
| Calibration | Joint zeros to +-0.25 deg; IMU roll zero under 0.5 deg; centre of mass at the adopted position, any error aft and under 10 mm, checked on four scales | None |
| Mounts | Every drive on aluminium tied to the structure | Undefined |
| Controller rate | Gait targets at 100 Hz or faster | Undefined |

**What it can be expected to do** *(sim; inertia 12 times the model's unless the row says otherwise; yardsticks as
in section 4.3: 7.5 N m for an X4, 6.75 N m for the hind knee, 10.8 N m for the fore elbow)*:

| Mode | Where | Worst drive over rating |
|---|---|---|
| Stand, soft gain with trim | +-0.5 deg zero errors and a 3 mm shim under one foot | Hind knee at 0.52-0.64 of its 6.75 N m at 12.75 kg and 0.73 at 15.5 kg; the lightest foot keeps 16-21 % of the weight in the worst draw (12.5-17 % on a floor that grips) |
| Crawl, 0.05-0.10 m/s | To 16.5 kg; 5 deg up, down and across; floor friction 0.4-1.0; inertia 1 to 33 times; 30 ms delay; 1 deg zero errors; 2 deg IMU roll offset. Side pushes to 1.0 m/s-equivalent through the centre of mass | 0.48-0.82; 58 of 64 conditions at or under 0.70 |
| Trot, 0.15 m/s | Level floor and up to 5 deg uphill; 3 deg downhill with the centre of mass at or aft of adopted; 3 deg cross slope at the modelled mass only | Over 12.75-16.5 kg with the centre of mass up to 10 mm either way: 0.70-0.83 nominal; 0.77-0.98 on a floor that grips (0.77-0.78 at 12.75 kg, 0.91-0.92 at 15.5 kg, 0.97-0.98 at 16.5 kg). With +-0.5 deg zero errors as well, run at 12.75-15.5 kg only: 0.82-0.99 (0.82 at 12.75 kg, 0.89 at 14.5 kg, 0.92 at 15.5 kg, 0.98-0.99 at 15.5 kg with the centre of mass 10 mm either way). On the flat workable at 12.75 kg and marginal above; marginal on the slopes (5 deg uphill 0.80-0.95, the 3 deg cross slope 0.91, on a floor that grips) |
| Trot, 0.25 m/s | Level floor only, zeros at +-0.25 deg, centre of mass at the adopted position | 0.69-0.86 nominal at 12.75-15.5 kg and 0.81-0.88 at 16.5 kg (0.81-0.93 with the centre of mass 10 mm aft); 0.82-0.97 on a floor that grips (0.82-0.85 at 12.75 kg, 0.93-0.95 at 15.5 kg, 0.95-0.97 at 16.5 kg). With +-0.5 deg zero errors as well, run at 12.75-15.5 kg only: 1.04-1.11 with the centre of mass at the adopted position, 1.03 and 1.16 at 15.5 kg with it 10 mm aft and forward. Marginal at best |
| Not supported | Inertia 33 times with these gains; a trot on any cross slope at 0.25 m/s or downhill at 0.25 m/s; payload ahead of the centre of mass; a 50 Hz gait update; a trot on external power with the packs removed and no ballast at the pack position | |

On a mount that does not conduct (5.9 N m) the same figures scale by 1.27 *(calc)*: the crawl becomes 0.61-0.97 (up
to 1.04 at 33 times the inertia) and the trot is not supported at all. The crawl runs 4-15 % faster than commanded,
and the trot's first steps load a foot to 3.8-4.8 body weights; neither has been tuned.

**Bring-up order for the first article.**

1. Build it bare: no shells, frill or expression hardware (11.34 kg, centre of mass 6.9 mm aft). The worst drive
   reads a median 0.05 lower than on the dressed robot (16 of 21 conditions; not at 33 times the inertia), and
   every later problem is easier to see.
2. Keep the two packs on board whenever it walks. If it is run from an external supply with the packs taken out,
   put 1.01 kg of ballast at the pack position first: without it the centre of mass is 15.9 mm forward and the trot
   reads 0.89-1.08 in 6 of 7 conditions *(sim)*. The crawl was not run that way.
3. Stand on the soft gain, then crawl, then trot at 0.15 m/s, then 0.25 m/s; under an overhead tether throughout.
4. Dress it and repeat, re-weighing on four scales each time.

### 10.2 Why the scripted trot is not the controller to ship

Each study retuned the trot for its own case and each arrived somewhere different:

| Study | Tuned for | Best timing found | Breaks on |
|---|---|---|---|
| A | Inertia 12 times, 12.75-16.5 kg | 0.80 s, duty 0.65-0.70 | Inertia 33 times; +-0.5 deg zeros on a grippy floor at 0.25 m/s; a 3 deg cross slope at 0.25 m/s (1.13-1.23 after 30 s) |
| B | Inertia 33 times, 15.5 kg, 10 mm aft | 1.15 s, duty 0.60, hind feet 30 mm aft | Centre of mass forward (1.25-1.44 of 5.9 N m at +10 mm); poor on the nominal build (0.83, against 0.63 for a 0.85 s, duty 0.65 gait) |
| C | Both inertias, 12.75 kg | 1.05 s, duty 0.60 | A 1 deg cross slope (1.13); an IMU roll offset of 1.5 deg (1.10); 0.10-0.15 m/s; a period 0.10 s shorter at the high inertia (1.03) |

The optimum is narrow and moves with the plant, single cells scatter by 0.1-0.15, and neighbouring gait cells
differ by 0.2-0.4. The longer period that the high inertia wants is the one that cannot take a steady roll error,
and the hind-foot trim that helps an aft-heavy build hurts a nose-heavy one. A fixed open-loop trot cannot cover
that range. The crawl can, because three feet are always down. So the scripted trot is a demonstration that the
drive set can trot and a reference for training, and the trot that ships has to be a controller that adapts:
the own-sensors policy of section 8.3, or a model-based trot with real foot-placement feedback.

### 10.3 Configuration B: drive upgrades for a pessimistic build

Tested on 15.5 kg, centre of mass 10 mm aft, inertia 33 times, with labels on the non-conducting-mount yardsticks
(X4 5.9 N m; X6 9.44 N m, itself an unsourced 12 N m scaled by an assumed factor, and without the build's 0.90
pushrod factor that sections 4 and 10.1 apply to the knee and elbow). Each variant got its own gait retune.
Figures are the worst drive at 0.25 / 0.15 m/s on the flat.

| Change | Mass, cost | Worst drive | Result |
|---|---|---|---|
| Adopted drives, retuned trot | - | 1.04-1.19 / 0.98-1.25 in benign runs; 0.97-1.47 over all 180 flat runs. Against 7.5 N m: 0.77-0.98 at floor friction 1.0 or below, 1.05-1.14 at 1.2-1.5 | Walks: 0 falls and 0 slow in 201 unpushed runs. Fails on margin. Fore pitch, hind pitch and hind knee within 0.15 of each other |
| Hind-knee crank ratio 1.2, 1.3, 1.5 | - | 1.11, 1.02, 1.15 / 1.01, 0.99, 0.95 | No gain: swing torque grows with the ratio. 1.5 gives 49 N m of gear torque |
| X6 on the hind knees | +0.92 kg, +$318 | 0.99-1.06 / 0.78-0.85 | Limit moves to the hind pitch drives; centre of mass 12.7 mm aft |
| X6 on hind knees and hind pitch | +1.84 kg, +$636 | 0.97 / 0.80 | Limit moves to the fore pitch drives; centre of mass 27 mm aft |
| X6 on the four pitch joints only | +1.84 kg, +$636 | 1.10 / 1.05 | Hind knee limits; slow on 3 and 5 deg |
| Battery 50 or 100 mm forward | - | 1.07, 1.17 / 1.02, 1.07 | No gain; one fall in 8 pushes each |
| Hips 20 mm further out per side | - | 1.10 / 1.03 | No gain over abduction; one fall in 8 pushes |
| Hip-pitch gain halved | - | 1.06 / 1.06 (1.07-1.35 without a gait retune) | No gain alone |
| **B1: X6 hind knees with hip-pitch kp 250** | +0.92 kg, +$318; 16.42 kg | Median 0.81 / 0.73, range 0.70-0.92 | **Marginal, level floor only.** The gait alternates between a quiet and a rough state (to 0.97-1.01 over 10-15 s); 0.95-1.16 at floor friction 0.5-0.7 at 0.15 m/s; 0.92-1.00 with 1 deg zeros; 0.81-1.09 with the centre of mass 10 mm forward; slow on 5 deg. Fore-pitch X4 gear torque 21-52 N m against its 30 N m peak |
| **B2: X6 on the four hip-pitch joints and the hind knees** (4 X4 + 8 X6) | +2.76 kg, +$954; 18.26 kg | 0.73-0.79 / 0.72-0.88 | **Workable on a level floor at 0.25 m/s; workable to marginal at 0.15 m/s** (5 of 17 benign runs read 0.86-0.88, limited by the fore elbow). This holds at friction 0.85 or below with calibrated zeros and the centre of mass at or aft of adopted; 0.90-0.97 on 3-5 deg; 0.81-1.07 at friction 1.0 and above. With the 0.90 pushrod factor it reads 0.82-0.88 / 0.80-0.98, which is marginal at both speeds. Comfortable (0.60-0.66) if the X6 rotor inertia is the lower of its two readings (0.0254 kg m2) |

Three things follow. First, every single-joint change leaves the 0.25 m/s trot at or over its rating (0.97-1.17),
because three joints are near the limit together. X6 on the hind knees alone does bring the 0.15 m/s trot on a level
floor to 0.78-0.85 in benign runs, against 0.98-1.25 for the adopted drives, but it is slow on a 5 deg slope at that
speed. Second, where the pessimism is relaxed B1 is workable on a level floor in benign runs: 0.64-0.70 at 12 times
the inertia, 0.55-0.72 on the 7.5 N m yardstick. It stays marginal under adverse conditions and does not relieve the
fore-pitch gear torque. Third, the crank ratio, the battery position and the hip spacing can be left alone; none of
them is a lever for trot margin (a higher crank ratio does lower the knee torque of a three-leg hold, and the
battery remains a fore-aft trim). The checker re-simulated the adopted drives, X6 on the hind knees, B1 and B2, and
the halved hip-pitch gain without a gait retune only. The crank-ratio, battery and hip-spacing rows and two of the
three partial X6 rows (hind knees with hind pitch; the four pitch joints only) were read against the author's result
files but not re-simulated, and differences under about 0.15 between variants are not resolved.

### 10.4 Configuration C: the size stays at 60 cm

The form-factor study preferred smaller robots on heat. That preference rests on desk scaling of the learned
policies' torque profiles (about 0.25 lower at 50 cm); its only simulation check used the frozen, un-retuned trot,
whose slow gait disturbed it. Static loads do scale that way (the three-leg hold below); walking loads do not.
With one retuned trot at every size *(sim, models from the build's own generator, 11.46 and 12.06 kg at 50 and
55 cm; yardsticks as in section 4.3)*:

| | 60 cm | 55 cm | 50 cm |
|---|---|---|---|
| Worst drive, flat 0.25 m/s, inertia 12 times | 0.67 | 0.68 | 0.67 |
| Same, inertia 33 times | 0.77 | 0.82 | 0.79 |
| X4 peak speed, rpm | 49 | 52 | 58 |
| Falls in 12 side pushes of 1.5 m/s-equivalent | 1 | 2 | 7 |
| Lightest foot on a 3 mm shim, stiff gain | 10 % | 7 % | 2-3 % |
| Three-leg hold without a body shift, hind knee torque over its 6.75 N m (author's simulation; the checker's reads 0.93 / 0.81 / 0.71) | 0.95 | 0.82 | 0.71 |

Over paired conditions the 50 cm robot is lower by a median 0.03 at 12 times the inertia on the checker's 18 pairs
(0.06 over the author's 50 pairs at every inertia) and no better at 33 times, which is less than the scatter between
two readings of one cell. Only 3.61 kg of the 12.75 kg scales with size; the drives, battery and electronics do not.
Smaller is worse on drive speed, side pushes, shim sensitivity and the battery bay, and saves about $0.8k per 5 cm
*(records, not recomputed)*. The same CAD, bench and calibration work is needed at any size. **Keep D59.** What
simplification does buy is the bare first article and the crawl, both already in configuration A.

### 10.5 What the bench decides

| The bench finds | Crawl | Trot on the adopted drives | Drive set |
|---|---|---|---|
| Inertia near 12 times the model's; 7.5 N m or more on the aluminium mount | 0.48-0.76 | Level-floor mode: at 0.15 m/s workable at the modelled mass and marginal as the build gets heavier; at 0.25 m/s marginal at any mass (section 4.3) | **Adopted set.** B1 is an optional upgrade for trot margin |
| Inertia near 33 times; 7.5 N m | 0.60-0.82 | 0.77-0.98 at 15.5 kg with a long-period gait at floor friction 1.0 or below, over rating on a grippier floor: marginal | Adopted set for a crawl-first robot; **B1** for a trot (0.55-0.72 in benign runs, but it does not relieve the fore-pitch X4 gear torque: 29-48 N m at 0.25 m/s and 21-52 N m at 0.15 m/s against the 30 N m peak torque, under it only in the lowest readings) |
| Inertia near 12 times; about 5.9 N m (mounts cannot be made to conduct) | 0.61-0.97 *(calc)* | 0.88-1.09 *(calc)*: not supported | **B1** (0.64-0.70) and fix the mounts |
| Inertia near 33 times and about 5.9 N m | 0.77-1.04 *(calc)*: marginal, just over rating at 0.10 m/s on a floor that grips | 0.97-1.47: fails | **B2** for a level-floor trot (workable at 0.25 m/s, 0.72-0.88 at 0.15 m/s; marginal at both with the 0.90 pushrod factor), or show the crawl |

Measure, on one X4 and one X6, in this order: reflected rotor inertia (a no-load torque step in current mode,
reading the acceleration from the encoder, at several torques and both directions); the gains the drive will run and
their units; continuous torque at 0-30 rpm on an aluminium and on a plastic mount, to a steady temperature; command-
to-torque delay; behaviour above 83 rpm at 48 V; and ask the maker for the output-bearing moment rating and which X6
variant ships. Until then, draw the six stations for either drive, and do not order the hind-knee and hip-pitch
drives with the rest.

### 10.6 Considered and not recommended

- **Re-opening the size decision** (section 10.4).
- **X6 on the hind knees alone, a different knee crank ratio, or moving the battery** as a fix for margin (section
  10.3).
- **A straighter hind leg, or direct-drive knees for torque** (first pass: worse, and no gain at a matched centre
  of mass; direct drive does remove the rod load and about 20 parts, which is a separate argument).
- **Moving the leg plane 45 mm outboard** to clear the hip (section 6): the same clearance comes without the
  torque and width penalty.
- **Foot load cells for walking.** The gaits here run on the gait clock, and the standing trim runs on drive torque
  estimates. Load cells remain useful as bench instruments.
- **More stance training** (section 8).

---

## 11. Corrections to the records

Statements in the records that this review found stale or wrong, for one tidy-up pass:

- "about 12 kg" (build README, main `docs/hardware/README.md`, `SIZES.md`) against 12.751 kg adopted and 13.053 kg
  with the cut-off; "$20.1k-$23.0k" against $20,752-$23,635 after D47.
- "its trot passed every rule at 10 ms" (main `docs/hardware/README.md`; `LESSONS_LEARNED.md` has "the Triceratops
  trot passed at 10 ms") is true of the superseded 188 mm roll-ankle model, not of the adopted one.
- "round 1 ... declined, so all decisions are open" (build README) and "T20 (recommended; decision D1 open)" (bench
  plan) against D1, D2 and D4 adopted on 18 Nov.
- The slow gait's cause ("not investigated" in the walk report, whose next step 1 is to find it): the trot's timing.
  A duty of 0.65 removes it at either stance width, and 0.70 does with the wide stance (at the neutral stance 2 of
  the 96 duty-0.70 cells stayed slow, both with a 1.0 s period at 0.15 m/s); `k_pitch` 0 or a longer period removes
  it at the neutral stance only (section 4.1).
- F12 frames the hind knee as the limiting drive. That is true of the frozen trot's slow gait. On a realistic drive
  model the hind hip pitch limits the retimed trot, and an X6 on the hind knee alone moves the limit to the next
  joint (sections 4.3 and 10.3).
- The heat study (`rl/analysis/REPORT_HEAT_35C.md`) is an open-air result and says so; the records hold no in-shell
  or battery-bay temperature estimate (section 5).

- `sim/data/drives.json`: the servo block lists the 75 cm design's servos; the X4's 10.5 N m should be labelled
  intermittent; `transmission_efficiency` 0.90 has no source.
- The form-factor study's preference for smaller sizes rests on desk scaling of the learned policies' torques, and
  its only simulation check used the frozen, un-retuned trot; with one retuned gait the 50 cm robot is lower than
  the 60 cm one by a median 0.03 at 12 times the inertia and no better at 33 times (section 10.4).
- `bench/BENCH_PLAN_FORELEG.md` is the 75 cm foreleg's plan.

---

## 12. Limits of this review

- Simulation and desk work only, on one model, sharing its contact, sole and mass assumptions with the records it
  checks. Agreement between two scripts on the same model is not hardware evidence.
- The "realistic drive model" is itself assumed: 0.6 N m of dry friction, 20 ms of delay, a speed-torque envelope
  and two candidate inertias from datasheet readings that could not be opened at source. It is closer to hardware
  than the adopted model's servo; it is not a measured drive.
- The second pass ran mostly one seed per cell on 14 s episodes. Single cells scatter by 0.1-0.15, neighbouring
  gait cells by 0.2-0.4, and two long-run effects were missed by 14 s windows until a checker ran 40-60 s. Any
  figure within 0.1 of a label boundary is undecided, and differences under about 0.15 between hardware variants
  are not resolved.
- RMS torque over a continuous rating stands in for temperature. No thermal model was run in the second pass, and
  the X6's rating is a stand-in.
- The first pass had retimed trots climbing 5 deg at a 0.25 m/s command on the model's own servo (section 4.3); the
  second pass has the wide-stance trot slow there on the realistic drive model. Which element of that model (gains,
  friction, inertia, delay or the clock-gated stance) causes the difference was not isolated.
- The crawl was tested at 60 cm only, without turning, stops or a transition to the trot.
- Backlash was a dead band in the servo error, not a two-mass model. Chassis twist, supply sag and cable drag are
  not modelled.
- No trained trike60 policy from the project was available to test (the Drive checkpoints were too large to pull
  through the connector, and the build worktree stores no policy file). The only learned policies measured are this
  review's own short training probes on main's environment, one seed each: the stance probes of section 8.2 and two
  300k-step scouts of main's walk stage, with and without its speed ramp (section 4.4 reports the one with the ramp;
  the one without it moved at 0.002-0.006 m/s at every command). The four build-stack policies of section 2 are
  quoted from the records and were not re-run. Every walking margin is for a scripted gait.
- The training probes are short (at most 300k of 11M steps, one seed each); the round-2 prediction rests on them and
  on the round-1 record.
- Not checked: neck and tail servo loads in a tip-over, the 15.5 kg mass estimate line by line, CAN latency, the BMS,
  insurance and certified-stop prices, the person-day estimate, shell clearance at 9 deg of abduction, an X6 at the
  hip and thigh stations, the IMU-levelling and joint-zeroing procedures themselves.

---
## Appendix A. Finding register

Status: C confirmed by the independent checker; P confirmed with corrections (the text above carries the corrected
claim); U could not be checked; N not re-checked. Finding titles are the first-pass authors' wording. Where a
figure in a title differs from the body of this review (in some C rows too, for example TRAIN-5 and SAFE-4), the
body carries the checker's value. In these titles "stock trot", "ordinary walking" and "the baseline" mean the
frozen trot. Rows marked "added by the checker" are the first-pass checkers' own points and had no second check in
that pass.

Several first-pass titles were overturned or narrowed by the second pass. Where a title and the body of this review
differ, the body holds. Overturned: the one-setting cures of the slow gait (Actuation added 1, Simulation added 1;
only the longer duty survives the wide stance) and the hind knee as the binding drive (Walking added 3, SIM-9; on
the realistic drive model the hind hip pitch limits the trot). Narrowed to the frozen trot or to the model's own
servo: KNEE-1, MASS-1, WALK-4, RAMP-1, SWAP-1, KNEE-2, Walking added 2 and Mechanical added 1 (the aft centre of
mass is the unsafe direction for the frozen trot; the retimed trot fails with the mass forward). Narrowed for other
reasons: Walking added 1 (section 4.2: with the 0.80 s period the trot passed main's gait clause in 10 of 18) and
Standing added 3 (section 3: the second-pass trim runs on drive torque estimates, not foot load cells). HEAT-1's
title was reversed by its own first-pass checker (section 5: the battery and computer overheat first). KNEE-2 was
KNEE-1 in the mechanical reviewer's own numbering; it is renumbered here because the actuation reviewer used the
same ID.

**Standing** (reviewer's verdict: works with changes)

| ID | Severity | Finding | Status |
|---|---|---|---|
| STAND-1 | high | The four-foot stand is statically indeterminate on stiff position servos: millimetre errors move a foot's whole load | P |
| STAND-2 | high | The X4 hind knee has about 10 % continuous margin whenever one foot is off the ground | P |
| STAND-3 | high | F32 from the mechanics: the action scale is 20-40 times too coarse for the two tight stance bars | C |
| STAND-4 | medium | The stance reward cannot see what the certificate measures, even at the second round's weights | C |
| STAND-5 | medium | The body's sway modes sit above what the action path can control, and their damping rests on an assumed servo velocity gain | C |
| STAND-6 | medium | A power cut drops the robot onto its knee and elbow joint stops within 0.15 s | P |
| STAND-7 | medium | Lifting a fore foot from the home stance is statically unstable; a static gait needs a deliberate body shift first | C |
| STAND-8 | low | Sideways is the weak axis: track 281 mm against a 285 mm CoM height | C |
| STAND-9 | low | No standing pose within the joint ranges cuts knee and elbow torque by more than about a third | P |
| STAND-10 | low | The simulated floor lets a loaded foot creep; slope and side-load results are not physical at the model's contact settings | C |
| STAND-11 | low | The passive ankle and capsule sole do nothing at the stand; roll is held by the track and the four roll servos | C |
| added 1 | high | Horizontal load sharing between the feet is as indeterminate as the vertical one, and the simulated floor hides it | added by the checker |
| added 2 | medium | The power-cut stop torque is set by how soft the stop is; the 30 N m figure is the simulator's default | added by the checker |
| added 3 | medium | Foot load cells are not in the adopted design, but the warp-trim proposal and main's observation both assume them | added by the checker |
| added 4 | high | A 100k-step training probe reproduces the stance failure at the round-2 weights, and the x0.1 residual alone drifts over the settle bar | added by the checker |
| added 5 | medium | The standing ratings used are the 83 rpm drive-side ones; the build's joint-side and 0 rpm figures move the margins | added by the checker |

**Walking** (reviewer's verdict: works with changes)

| ID | Severity | Finding | Status |
|---|---|---|---|
| WALK-1 | high | The frozen trot drops into a slow gait with hind knees over rating under almost any disturbance | P |
| WALK-2 | medium | F17 (front feet touch about 3 times per stride) and F26 (slow nose-up gait) are one rocking mode; the fix is gait timing, not the plant | P |
| WALK-3 | high | Sideways stability is limited by the 0.28 m track; a 40 mm wider stance by abduction fixes it in software | C |
| WALK-4 | high | A 2-3 deg slope breaks the frozen trot; the duty-0.65 gait holds to 3 deg, is marginal at 5 deg and fails at 8 deg | C |
| WALK-5 | medium | The first limit with speed is the X4 83 rpm cap: usable top speed is about 0.30 m/s | C |
| WALK-6 | medium | At the slow end the frozen trot neither tracks nor steps cleanly; duty 0.65 with a longer period does | C |
| WALK-7 | medium | The main walk gate's gait clause counts a grounded, unloaded foot as a step and rejects gaits that walk correctly | P |
| WALK-8 | medium | Turning works on the model-based gaits to 0.4 rad/s; the frozen trot overloads at that rate and nothing turns at a zero speed command | C |
| WALK-9 | medium | No steering policy exists, and the main walk never commands a turn, a start or a stop | C |
| WALK-10 | medium | A lateral-sequence walk with body sway is workable at 0.05-0.11 m/s and is the better slow gait | C |
| WALK-11 | low | Swing clearance is 27-38 mm: steps above 20 mm need a 50 mm lift, and the lowest leg parts are not in the collision model | P |
| WALK-12 | low | Load cells are not needed to walk, but the full deployable stack (no load sensing, speed envelope, main interface) brings the bounce back at 0.15 m/s | P |
| WALK-13 | low | At 0.25 m/s the X4 pitch and knee drives work at their rated power corner in peaks | P |
| added 1 | high | The wide stance does not fit the main pipeline's roll action reach, and a duty 0.70-0.75 trot passes the main gait clause as written | added by the checker |
| added 2 | medium | Headline rates, torque ratios and power depend on the physics step | added by the checker |
| added 3 | medium | The hind-knee X4 is the binding drive under combined load; an X6 hind knee was tested and trades one problem for another | added by the checker |
| added 4 | medium | Reflected rotor inertia of the X4 may be 12 times the modelled value | added by the checker |
| added 5 | medium | Stop and restart were simulated: no falls, but restarts overspeed because the controller ramps only once | added by the checker |

**Actuation, power and heat** (reviewer's verdict: works with changes)

| ID | Severity | Finding | Status |
|---|---|---|---|
| HEAT-1 | high | A sealed shell overheats the drives; the records' heat model has no shell | P |
| KNEE-1 | high | Hind knee X4 runs at or above its continuous rating | P |
| MOUNT-1 | medium | The maker's continuous rating depends on a heat-conducting mount | C |
| RUN-1 | medium | Run time is 45-50 min per pack, not 84-96 min | P |
| RAMP-1 | medium | A 5 degree upslope exceeds continuous ratings and halves speed | P |
| VOLT-1 | medium | Only 4.6-5.8 V between full charge and the 55 V drive limit, and the pack cannot absorb regeneration | C |
| MODEL-1 | medium | Reflected inertia and joint friction in the model do not match the maker figures | C |
| KP-1 | medium | Position gain 598.5 N.m/rad exceeds the drive's motion-mode range | P |
| BEARING-1 | medium | No moment rating for the X4 output bearing that carries roll torque | U |
| WIRE-1 | medium | Main fuse and limb connectors are not matched to the wiring and loads | P |
| DATA-1 | medium | Fore-elbow continuous rating is a stand-in; X4 'rated' torque is not continuous | C |
| SWAP-1 | medium | No like-for-like drive swap fixes the knee; heavier swaps degrade the stock trot | C |
| BMS-1 | low | Orion BMS Jr 2 suits 12S electrically but its mass and hot-swap cell taps are unresolved | N |
| SERVO-1 | low | drives.json servo block is stale; head and tail servos themselves are adequate | N |
| added 1 | high | The slow gait, the knee overload and the 5 degree 'break' go away with one gait setting (stride period 0.85 s) | added by the checker |
| added 2 | high | Gear shock torque above the X4's peak rating if the maker's inertia figure is right | added by the checker |
| added 3 | medium | A knock-over drives the X4 joints to 150-310 rpm against the 83 rpm cap, and neither simulator models the cap | added by the checker |
| added 4 | medium | In a closed trunk the battery and computer overheat first | added by the checker |
| added 5 | medium | The continuous-torque yardstick itself spans 5.1-8.6 N.m, more than the effect of 12.75 to 15 kg | added by the checker |

**Mechanical design and buildability** (reviewer's verdict: does not work as designed)

| ID | Severity | Finding | Status |
|---|---|---|---|
| BUILD-1 | critical | No mechanical design exists; the hip layout in the model is physically impossible | C |
| MECH-1 | high | The 28 mm single overhung crank overloads the knee and elbow drive output bearings at every torque-limit event | P |
| MECH-2 | high | Roll and pitch outputs carry the whole leg as a cantilever; a support bearing is needed | P |
| SURV-1 | high | A sideways tip-over lands on bare drives, the frill and a horn with loads far above bearing and servo ratings | C |
| MASS-1 | high | Expected built mass is about 15.5 kg, and the hind-knee thermal margin is used up from about 16 kg | P |
| STRUCT-1 | medium | The ladder chassis as drawn is torsionally soft | C |
| STRUCT-2 | medium | Leg parts as drawn fail hand stress checks at the drive limits | C |
| SHELL-1 | medium | The 0.94 kg shell covers only an arch over the bay; full coverage in printed PA11 is 1.5-2.1 kg | N |
| HEAD-1 | medium | Head and tail hang on small servo outputs with no support bearing, stop or breakaway | P |
| KNEE-2 | medium | Two hind-knee fixes tested: a straighter hind leg makes it worse; a 1.2:1 crank helps only at moderate mass | P |
| BUILD-2 | medium | Remaining design work is about 80-125 person-days and the harness is under-budgeted | N |
| PACK-1 | low | Leg-to-leg clash region confirmed but outside the walking range | N |
| FOOT-1 | low | Foot and ankle concept is sound but nothing is designed; the sole gives almost no roll or yaw moment | N |
| BAY-1 | low | Bay layout packs blocks 0-2.5 mm apart with no room for connectors or cable bends | N |
| added 1 | high | Fore-aft centre of mass, not total mass, decides whether the hind knees overheat | added by the checker |
| added 2 | medium | A buildable hip exists that keeps the track, the joint axes and the trained geometry | added by the checker |
| added 3 | medium | The 0.90 'transmission efficiency' on the knee and elbow is an assumption that understates the pushrod layout | added by the checker |
| added 4 | medium | The hind knees reach their torque limit in ordinary walking, about once a stride | added by the checker |
| added 5 | medium | Leg end stops do not exist in the design, yet the power-off rest pose and the stand-up depend on them | added by the checker |

**Simulation fidelity and sensing** (reviewer's verdict: works with changes)

| ID | Severity | Finding | Status |
|---|---|---|---|
| SIM-1 | high | The simulated joint servo is not one the drive can be commanded to be, and it cannot be closed over CAN | C |
| SIM-2 | high | Stiff four-leg position hold is statically indeterminate: millimetres of floor or calibration error move the load | C |
| SIM-3 | high | Nothing trained can run on the robot's sensors, and the own-sensors run has not started | C |
| SIM-4 | high | A 2 degree IMU pitch bias, inside the sensor's quoted error, breaks the frozen trot's speed and thermal margins | P |
| SIM-5 | medium | Reflected rotor inertia may be 12x the model's value and is not randomised | C |
| SIM-6 | medium | Latency budget is 20 ms; training covers 10-20 ms and the real figure is unmeasured | P |
| SIM-7 | medium | Simulated joints are slow and overdamped; push survival is passive, and the 4 Hz filter leaves little room for an active reaction | C |
| SIM-8 | medium | Domain randomisation omits every drive and calibration parameter this review found uncertain | C |
| SIM-9 | medium | The trot's margin is hind-knee torque: the baseline is already bimodal and needs peaks of 2.6x continuous | P |
| SIM-10 | medium | The control stack is not defined: drive mode, where each loop runs, bus layout and estimator are open | C |
| SIM-11 | low | Foot contact inferred from drive torque is about 90 % accurate at best | N |
| SIM-12 | low | Backlash gives 1.6-2.5 mm of foot play, larger than the stance gate's 0.8 mm drift bar | C |
| SIM-13 | low | Main's observation omits the action-filter state that sits between policy and joints | C |
| added 1 | high | The trot's 'slow gait' is caused by one controller gain; most of the reviewer's frozen-trot sensitivities measure that gain, not the robot | added by the checker |
| added 2 | medium | A position loop with integral action turns the four-leg stand into a diagonal stand at any error | added by the checker |
| added 3 | medium | Joint-zero accuracy needed for a stiff stand is about 0.25-0.5 deg, and the knee linkage cannot be set that finely by hand | added by the checker |
| added 4 | low | Peak load and power figures from the 1 ms simulation are not step-converged | added by the checker |

**Training** (reviewer's verdict: does not work as designed)

| ID | Severity | Finding | Status |
|---|---|---|---|
| TRAIN-1 | high | Round 1 failed by stepping in place, not by falling; reward could not see it | C |
| TRAIN-2 | high | The 0.8 mm and 1.23 BW bars measure action jitter and need it at or below about 0.005 of full scale | C |
| TRAIN-3 | critical | Root cause: policy jitter is sensor noise times network gain, and it grows with about the square root of training steps | P |
| TRAIN-4 | high | PPO has no usable gradient toward stillness; D67 adds 0.6 to 1.5 % of one batch's noise | C |
| TRAIN-5 | critical | Round 2 as committed will not pass; my estimate is under 5 % | C |
| TRAIN-6 | medium | D67's smoothness x50 is nearly inert; the change is in effect spin x10 | C |
| TRAIN-7 | high | Three mitigations tested: each delays the failure, none prevents it | C |
| TRAIN-8 | high | Any feedback on the stage's sensor noise fails the tight bars; the certificate is incompatible with a closed-loop policy at zero command | P |
| TRAIN-9 | high | An essentially untrained policy passes the full certificate; the stance stage certifies the plant and blocks the walk | C |
| TRAIN-10 | medium | Walk stage on main: signal exists with the ramp, but at 300k steps the deterministic policy does not walk | P |
| TRAIN-11 | high | Iteration speed: about 24 h per stance seed on Colab; measured levers of x1.36, x1.5 and +40 % | C |
| TRAIN-12 | medium | Hardware-directed walk training belongs in the build's own stack, not the main pipeline | U |
| TRAIN-13 | low | Common legged-robot practice has no stance stage; standing is a zero command inside the walking policy | N |
| added 1 | high | The servo hold only stands on four loaded feet when the joint zeros are exact | added by the checker |
| added 2 | high | Main's policy reads 15 of its 59 inputs from signals the robot will not have | added by the checker |
| added 3 | medium | Two assumed noise numbers carry the stance failure, and running normalisation turns the tilt inputs into mostly noise | added by the checker |
| added 4 | medium | Training also drifts the standing pose, a second failure channel that no noise fix touches | added by the checker |
| added 5 | medium | The recommended path has no evidence yet that it stands quietly or runs on the robot's sensors | added by the checker |

**Cost, schedule and safety** (reviewer's verdict: does not work as designed)

| ID | Severity | Finding | Status |
|---|---|---|---|
| COST-1 | critical | The $20k landed all-in ceiling will not be met; my all-in estimate centres on about $30k | P |
| PROG-1 | high | No hardware work has started; all effort since 29 Nov is on a simulation certificate off the critical path | C |
| SCHED-1 | high | Q3 2027 is reachable only if the hardware path starts in December; about a 1-in-4 chance even then | P |
| BENCH-1 | high | The bench plan is for a different leg and tests the wrong one; the first purchase should be a drive-level kit | C |
| SAFE-1 | high | The stop chain is a concept, ends in a drop, and leaves a faulted controller powered for up to 1.5 s | P |
| SAFE-2 | high | Battery: soft-pouch hobby LiPo with an undesigned cut-off, and venue charging rules not yet addressed | P |
| SAFE-3 | medium | The robot tips easily sideways and a belt stanchion does not contain it | C |
| SAFE-4 | medium | Pinch and crush forces at the legs are 2.7-14 times the finger limit used for collaborative robots | C |
| COST-2 | medium | What the estimate leaves out or under-prices | C |
| COST-3 | medium | Drive price holds today, but stock and the X6 variant are unconfirmed | P |
| PROG-2 | medium | Main's pipeline now trains a different walk from the one the build needs | C |
| PROG-3 | medium | Open decisions and owner actions against their dates | C |
| CONS-1 | low | Stale or contradictory statements across the two branches | N |
| added 1 | high | A periodic controller fault runs the robot upright at 1.6 m/s; the planned watchdog cannot see it | added by the checker |
| added 2 | medium | The pouch packs sit 8 mm from drive housings, and the only heat study has no shell | added by the checker |
| added 3 | medium | Long-lead parts already known to the records are in neither the schedule nor the first purchase | added by the checker |
| added 4 | medium | The T. rex restart competes for the same people, bench and cash on the critical path | added by the checker |
| added 5 | medium | The top two proposals repeat the 21 Nov review's Gate 2, which is still open 14 days later | added by the checker |


**Second pass: configurations**

| ID | Configuration | Author's verdict | Checker's verdict | Claims: confirmed / in part / refuted / not checkable | Breaks found | What the checker changed |
|---|---|---|---|---|---|---|
| CFG-A | Corrected 60 cm, settings and layout only | mixed | marginal | 10 / 10 / 1 / 1 | 15 | Margin labels have to be read on contact that does not creep and with a joint-zero error; the side-push limit is 1.25, not 1.5 m/s-equivalent; the 3 deg cross slope at 0.25 m/s is not steady; a 50 Hz gait update fails; the standing trim's benefit depends on how the torque-estimate error is distributed |
| CFG-B | Margin hardware for a pessimistic build | mixed | marginal | 7 / 10 / 0 / 1 | 12 | X6 hind knees with a softened hip-pitch gain is marginal, not workable (the gait is not stationary; floor friction 0.5-0.7 at 0.15 m/s); the six-X6 package is workable only at friction 0.85 or below with calibrated zeros; both labels lean on an unsourced X6 rating |
| CFG-C | Smaller or simpler robot | mixed | mixed; the recommendation survives | 8 / 6 / 1 / 1 | 11 | The retuned trot fails at a 1 deg cross slope and at a 1.5 deg IMU roll offset, not at 3 deg; its flat-floor label is one step too good; the crawl, the size comparison and the bare and tethered results hold |

## Appendix B. Reproducing the results that matter

All on the build branch at `24e79822` with its pinned environment (`rl/requirements-colab.txt`), unless noted.

- **Slow gait is a controller property (4.1).** In `walk/walk60.py` set `WalkParams.duty` to 0.65-0.70 with
  `period_s` 0.80 and re-run the judged conditions of `walk/fore128_walk60.py`; count episodes whose 10-20 s speed
  is under 0.9 of the command and whose hind-knee RMS exceeds 6.75 N m. Repeat with `k_pitch` 0 alone and with
  `period_s` 0.85 alone, at the neutral stance and with the wide one, to see that only the duty survives.
- **Wide stance (4.2).** Offset the neutral foot targets 40 mm outward per side and repeat the side-push sweep at
  0.75-1.75 m/s-equivalent over eight stride phases and both directions.
- **Realistic drive model (4.3, 7, 10).** Set every leg actuator to kp 500, kv 5; joint armature 12 times the
  model's (0.039 kg m2 on an X4 joint), or 33 times (0.106); `frictionloss` 0.6 N m; delay each joint target by 20
  ms with the controller at 100 Hz; limit torque by the X4's speed-torque envelope; feed the controller the IMU and
  encoders only, with stance from the gait clock. Mass levels 12.75, 14.5, 15.5 and 16.5 kg; centre of mass -10, 0
  and +10 mm.
- **The harder reading (4.3).** Repeat each headline cell with `impratio` 10 or no-slip iterations, then add a
  random-sign +-0.5 deg zero error to all twelve joints (the joint goes to its target plus the error and reports
  its angle minus it), and run at least 40 s.
- **Configuration A (10.1).** `TrotController` with period 0.80 s, duty 0.70 at 0.15 m/s falling to 0.65 at
  0.25 m/s, `k_pitch` 0, `k_roll` 0.6, soles +40 mm; a lateral-sequence crawl with duty 0.80, 30 mm sway, period
  1.6 s at 0.05 m/s and 1.4 s at 0.10 m/s.
- **Static indeterminacy (3).** Load the adopted model, hold the home keyframe, raise a 1-5 mm plate under one sole
  or add +-0.25-1 deg to the joint targets, and read the four sole contact forces after 10 s; repeat with
  `impratio` 10 or no-slip iterations, and with kp 150.
- **Round-2 prediction (8.2).** On main at `15738acc`, train the robot's stance stage for 200k steps with the
  committed weights and evaluate each checkpoint deterministically on the gate's per-episode measures at heading 0;
  compare with the zero action and with a policy after one update.
- **Hip layout (6).** Move each roll drive body 63 mm along its own axis and each pitch drive 41.7 mm inboard in a
  copy of the model, sweep the joint ranges for housing overlap with `mj_geomDistance`, and re-run the trot.
- **Drive upgrades (10.3).** Replace the named joints' drive mass, torque limit and armature with the X6's, scale
  the non-drive mass to the build level, retune period and duty on a 3 x 3 grid, and read at least seven runs per
  cell (seeds, 0.5 ms step, both contact settings, 10 and 30 ms delay).
- **Size (10.4).** Generate 50 and 55 cm models with `sim/build_scaled_trike.py`, scale the trot period by the
  square root of the size ratio and the stance offset by the ratio, and compare paired conditions.
- **Runaway (9).** Alternate all leg targets between the two range extremes at 4 Hz from a stand and log
  centre-of-mass travel and tilt for 2.5 s.
