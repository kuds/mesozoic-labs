# 60 cm Triceratops build: independent engineering review

**Date:** 5 Dec 2026.
**Status:** draft. Sections 1-9, 11 and 12 are complete; section 10 (proposed configurations) is pending.
**Reviewed:** `main` at `15738acc`; the hardware build records on branch `claude/pensive-pasteur-o3bqtv` at
`24e79822` (`hardware/triceratops_build/`); the first-round stance results on the owner's Google Drive (runs
`trike60-main-stance1` and `trike60-main-stance2`, 30 Nov 2026).
**Asked:** is the 60 cm build feasible, can it be built, do its mechanics hold, can it stand and walk, where does the
project stand, and what should change.

**Basis.** Nothing is built, bought, weighed or measured. Every number here is a MuJoCo simulation result on the
adopted model (`sim/generated/trike60_C_closed_capsule_fore128.xml` on the build branch, and its port
`triceratops_horridus/robot` on main), a desk calculation, or a reading of the records, and is labelled *(sim)*,
*(calc)*, *(records)* or *(judgement)*. Most maker datasheet hosts could not be opened from the review session;
drive figures that rest on reseller listings are marked *unverified*.

**Method.** Seven areas were reviewed: standing; walking; actuation, power and heat; mechanical design and
buildability; simulation fidelity and sensing; training; cost, schedule and safety. Each reviewer re-simulated or
recomputed rather than reading the records' conclusions. Every finding then went to a second, independent checker who
wrote their own scripts and was asked to refute it. Of 91 findings, 47 were confirmed, 32 confirmed with
corrections, none refuted, 2 could not be checked and 10 minor ones were not re-checked; the checkers added 34 points
the reviewers had missed. Where a checker corrected a claim this document carries the corrected version. A second
pass composes the fixes into whole-robot configurations and tests them together (section 10). Well over a thousand
simulated episodes and about a dozen short training probes stand behind the numbers; the scripts were session-local
and are not committed (appendix B gives the recipe for the results that matter).

---

## 1. The answer

| Question | Verdict | Short reason |
|---|---|---|
| Can it stand? | **Yes in simulation, with large margins.** On hardware the stand needs four additions. | Tip-over angles 26 deg sideways and 40 / 45 deg fore and aft; holding torques at most 44 % of the continuous rating; survives a 1.1 m/s sideways shove holding still *(sim, reproduced)*. A stiff four-point servo stand is statically indeterminate, so the real robot needs a softer standing gain, load-equalising trim, joint-zero calibration and physical joint stops. |
| Can it walk? | **Yes in simulation, on a flat floor at 0.075-0.30 m/s, with the build's scripted trot once two of its settings are corrected.** No learned controller that could run on the robot exists. | The "slow, hot gait" that has shaped the records since F26 is a property of the scripted controller's settings, not of the robot: with the stance pitch-correction gain at 0 the same trot had no slow, hot or fallen episode in 374 episodes over 43 conditions *(sim)*. |
| Do the mechanics hold? | **The drive sizing is workable but thin at the hind legs; the transmission and bearing loading are unresolved.** | Hind-knee and hip-pitch X4 drives run at 0.6-0.8 of their continuous rating in a normal trot and at rating on slopes above 5 deg or with payload. The overhung 28 mm crank, the hip output bearings and the gear teeth see loads nobody has compared with a rating, and the model's rotor inertia is probably 12 times too low. |
| Can it be built? | **Not from what exists.** | There is no CAD. In the model 10 of the 12 leg drives have a structural member passing through the housing. A drive arrangement that clears every housing and keeps every joint axis, link length and the track does exist *(sim)*; the legs, hips, chassis, stops and feet still have to be designed. |
| Is the programme feasible? | **Technically yes. Not at $20k all-in, and Q3 2027 only if hardware work starts this month.** | The project's own parts table lands at $20.8k-$23.6k; a realistic figure through a first demo is $24k-$26k. Float to 30 Sep 2027 is about five weeks on likely durations. No hardware-side work has started: the last 58 build commits concern a simulation certificate that is off the critical path. |

Three things matter more than the rest.

1. **The robot is closer to walking than the records say, and the stance work is further from useful than they say.**
   The scripted trot walks at 0.25 m/s on the flat with every drive under 0.8 of its continuous rating once its
   timing is corrected, and it needs only the sensors the robot will have. The stance stage on main, by contrast,
   asks PPO to learn "do nothing" from a reward that cannot see the difference; the zero-action hold already passes
   the certificate, a policy after one update passes it, and every longer run fails it. The second round as
   committed (D67) will fail the same way (section 8).
2. **What blocks a build is mechanical design and bench measurement, and neither has started.** The same four items
   the 21 Nov review put before any order (send the maker questions, rewrite the bench plan for the 60 cm leg, fix
   the clashes in CAD, close D3 and D5) are still open.
3. **Five unmeasured drive properties carry most of the uncertainty**: reflected rotor inertia (model value probably
   12 to 33 times too small), the gains the drive can actually run (the model's exceed the documented range), the
   continuous torque on the real mount (5.1-8.6 N m depending on mount and room), command-to-torque delay, and the
   output-bearing moment rating. One X4 and one X6 on a bench settle all five for about $2k.

What I would do, in order:

1. Stop the second stance round at its first 100k-step checkpoint if it is stepping (section 8), certify the
   zero-action hold as the stance, and take the stance stage off the critical path.
2. Send the maker questions and order the bench kit (three X4, one X6, CAN adapter, 48 V supply, lever and load
   cell): rotor inertia, gains and their units, continuous torque on an aluminium and on a plastic mount, delay,
   bearing moment rating, behaviour above 83 rpm at 48 V, which X6 variant ships.
3. Start leg CAD, hind leg first, on the kinematics-preserving hip layout with forked joints, a straddled crank and
   energy-sized joint stops (section 6).
4. Adopt the corrected trot settings and the wide stance as the reference gait (sections 4 and 10) and re-base the
   simulated servo on what the drive can run before any further training (section 7).
5. Run the own-sensors training on the build stack with the realistic drive ranges randomised (sections 7 and 8).
6. Re-baseline the budget and decide D6 (the T. rex restart), which competes for the same people and money from
   March (section 9).

---

## 2. Where the project stands, from the commit history

**Build branch (`claude/pensive-pasteur-o3bqtv`): 272 commits under `hardware/triceratops_build/` in 17 days.**

| Date (2026) | What happened |
|---|---|
| 18 Nov | Build records start: PR #669 review, decision log, 75 cm T20 / T15 models; same day the owner adopts the 60 cm option C (D2) |
| 21 Nov | First engineering review of the 60 cm design (`REVIEW_60CM.md` at `2ac57608`): gait an early prototype, parts and CAD not order-ready; sets a four-item gate before any order |
| 22-26 Nov | Capsule sole and passive ankle (D19), 128 mm upper foreleg (D25), flat-ground scope (D28); four learned policies on the build stack meet the speed and heat rules (with 11 inputs the robot will not have) |
| 27 Nov | Readiness review; the model is adopted for building (D41); packaging and pushrod findings F18-F24 recorded |
| 28 Nov | Form-factor study 50-80 cm (F30-F31); a 50 cm candidate is parked as a fallback and the owner chooses to iterate on 60 cm (D59) |
| 29 Nov | Port to the main pipeline as `triceratops_horridus/robot` (main PRs #706, #708); sixteen stance bars (D60) |
| 30 Nov | First stance round on main: both seeds fail, 0 of 40 clean (F32) |
| 1 Dec | Stance diagnostic sheet and results |
| 3-4 Dec | D63-D67; round-2 settings merged to main (#712); round-2 step sheet marked final |
| 5 Dec | No round-2 result on Drive yet |

Of the last 150 build commits, 120 touch `rl/`, 47 the decision log, 14 `sim/`, 8 `design/`, 2 `walk/`, 1
`budget/` and none `bench/`; 78 are text only and 57 subjects name a check, review or wording fix. All 58 non-merge
build commits since 29 Nov concern the main-pipeline stance run except the first two. `bench/BENCH_PLAN_FORELEG.md`
has not changed since 18 Nov and is still the 75 cm foreleg's plan. No CAD or board file exists in either tree
*(records, verified with git)*.

**Main:** the robot model, its stance stage and gate, opt-in observation noise, actuation delay and physics
randomisation landed 27-29 Nov; the handoff-by-gate-statistic change (D-D80) on 28-29 Nov; the round-2 stance
weights on 3 Dec. Main's walk for this robot draws commands from 0.075-0.15 m/s, never commands a turn, start or
stop inside an episode, and its policy reads 15 of 59 inputs the robot will not have.

**Open owner decisions against their dates:** D3 (compute) and D5 (chassis) with round 1 due 15 Dec 2026; D6, D7 and
D8 with round 2 due 15 Jan 2027; F12 (hind knees). Renders are due 8 Dec.

**Reading.** The project has a careful, well-recorded simulation and an adopted model, and no hardware evidence at
all. Since the port, effort has gone to certifying a stand that the plant already has and that would not transfer to
the robot if certified. The readiness review of 27 Nov had the position about right ("supported partly: straight
flat walking in simulation"); what has changed since is that this review found the walking margin better, and the
stance route worse, than recorded.

---

## 3. Standing

**The adopted model stands, statically and robustly** *(sim, reproduced by two independent scripts)*.

| Quantity | Value |
|---|---|
| Mass; centre of mass at home | 12.751 kg; 24 mm ahead of mid-wheelbase, 285 mm high |
| Support rectangle | 521 mm wheelbase by 281 mm track; front share 54.6 % |
| Tip-over angles | 26 deg sideways, 40 deg forward, 45 deg rearward (simulated slope limits 24 / 38 / 43 deg) |
| Holding torque at home | fore elbow 3.1 N m (26 % of 12), hind knee 3.26 N m (44 % of 7.5), roll 1.1, pitch 0.5-1.0 N m |
| Shove tolerance holding still | sideways 1.1 m/s-equivalent (14 N s over 0.1 s), falls at 1.2; fore-aft never tips to 3 m/s (slides) |
| Floor friction, servo gain | stands at friction 0.05 and at gain x0.02 |
| One servo dead | stays up |
| Stand-up from the power-off rest pose | succeeds with a 2 s ramp, peak 7-16 N m |

Sideways is the weak axis: the track (281 mm) is narrower than the centre of mass is high (285 mm).

**What will not carry over to hardware as it stands:**

- **STAND-1 (high). The four-point stand is statically indeterminate on stiff position servos.** At the model's
  gain, 1 mm of leg-length error moves 7 N between the diagonals on the simulator's creeping floor and 11-15 N on a
  floor that grips. A joint-zero error of 0.25-0.5 deg takes the lightest foot below the certificate's 17 % share;
  1 deg leaves the robot on three feet with a hind knee at 6.7 N m, which is 99 % of the build's own joint-side
  rating. The stand is bounded (worst case is a diagonal stand, not a fall), but the "statue passes" result holds
  only because the simulated zeros are exact. The same is true horizontally, which the simulated floor hides: a
  10 mm mismatch between where a foot stands and where its servos aim it holds 6.4 N m in a hip pitch drive (85 %)
  on a grippy floor.
- **Remedies, each tested in simulation:** stand on a softer gain, about kp 150 N m/rad (transfer stiffness falls
  four times, same shove tolerance, 2 mm sag; walking needs the stiff gain, so the gains must switch); add a slow
  load-equalising trim driven by drive torque estimates (restores the lightest share to 0.19 with +-0.5 N m of
  torque error, no foot load cells needed; keep the integral gain at or below 4e-5 m/(N s) or it limit-cycles with
  40 ms of delay); calibrate joint zeros to 0.25-0.5 deg with a fixture and software offsets (rod-length adjustment
  on a 28 mm crank cannot do it: 0.25 mm is 0.5 deg). The standing mode must be an impedance mode with no integral
  action; a position loop with an integrator turns any 1 mm error into a three-foot stand.
- **STAND-6 (medium). A power cut drops the body 100-130 mm in 0.15 s onto the knee and elbow joint limits**, which
  do not exist as hardware. The stop torque depends on how soft the stop is: 19-29 N m with 4 deg of give, 73 N m
  with 0.8 deg, over 200 N m for a hard metal stop. Design the stops at the joints, with at least 4 deg of
  elastomer travel (about 5 J arrives at the four flexion stops), never on the crank or rod.
- **STAND-7.** Lifting a fore foot from the home stance is statically unstable (the centre of mass is 11-12 mm on
  the fore side of both diagonals), so any static gait needs a body shift first. The trot does not care.
- The passive ankle and capsule sole do nothing at the stand. The model damps the ankle with an armature a
  motorless joint will not have; specify a damping element (about 0.03 N m s/rad).

**Verdict: stands. Works with changes** (softer standing gain with trim, joint-zero calibration, joint stops).

---

## 4. Walking

### 4.1 The slow gait is a controller setting

The build's scripted trot (period 0.70 s, duty 0.55, stance pitch-correction gain `k_pitch` 0.6) drops into a slow,
nose-up gait with the hind knees over their rating after pushes, small slopes, payload or a small aft shift of the
centre of mass. Finding F26 records it; the heat failures of the form-factor study, the thin margin of the readiness
review and the hind-knee question F12 all lean on it. Three checkers, working separately, each removed it by
changing only controller settings *(sim)*:

| Change | Result |
|---|---|
| `k_pitch` 0.6 -> 0 (or 0.3) | 0 slow, 0 over rating, 0 falls in 374 episodes over 43 conditions, including IMU pitch errors of +-4 deg, 40 ms delay, every drive capped at its continuous rating, pushes of 0.5-1.0 m/s. The stock controller gave 76 slow in the matching 140. |
| Duty 0.55 -> 0.65, period 0.70 -> 0.80 s | 0 slow in 90 disturbed episodes against 27 of 45; survives a finer physics step, 3 kg payload, 25-40 ms delay, gain x0.5 |
| Period 0.70 -> 0.85 s only | 17 of 17 clean on the flat; 3 of 3 at 15 kg; climbs 5 deg at 0.24-0.25 m/s with the hind knee at 0.76-0.83 |

The mechanism is one rocking mode: with a 0.315 s swing a diagonal pair stands alone for 1.6-1.8 times the body's
toppling time constant, the fore feet touch down three times a stride (F17), and the pitch-correction term latches
the nose-up state. So the frozen trot's sensitivities to IMU pitch bias, to 30-40 ms of delay, to a 4 mm
centre-of-mass shift and to mass are mostly measurements of that controller, not of the robot. Section 10 reports
which combination is the most robust when all three are tested together.

### 4.2 What the corrected trot does *(sim, adopted model, flat floor)*

| Property | Result |
|---|---|
| Speed range | 0.075-0.30 m/s. Duty 0.70, period 1.0 s, neutral feet 16 mm forward for 0.075-0.15 m/s; duty 0.65, period 0.80-0.85 s for 0.25 m/s |
| Worst drive at 0.25 m/s | hind knee 0.61-0.74 of its 6.75 N m rating; hip pitch 0.6-0.76 of 7.5 N m |
| Top speed | The X4's 83 rpm cap binds first: peaks cross it at 0.35 m/s. Cap commands at 0.30 m/s |
| Slopes | 3 deg continuous, 5 deg short-term (hind knee 0.92); 8 deg is outside what the X4 hind knee supports |
| Sideways push while trotting | first falls at 1.25 m/s at the neutral track; at 1.75 m/s with the soles 40 mm further out per side |
| Fore-aft push | no falls at 1.0 and 1.5 m/s |
| Turning | follows 0.2-0.4 rad/s; 0.3 rad/s is the supported limit (elbow speed) |
| Stop and restart | no falls in 24; restarts overspeed (82-112 rpm) because the controller ramps only at first start. Ramp every command change |
| Slow walk | a lateral-sequence crawl with 30 mm body sway covers 0.05-0.11 m/s with hind knee 0.58-0.62 and 1.0-1.1 body-weight foot loads |
| Steps | 20 mm at the default 35 mm lift; 40 mm needs a 50 mm lift |
| Sensors needed | drive encoders and the IMU only; clock-gated stance replaces foot load sensing with no loss |

**The wide stance** (soles 40 mm further out per side by abduction) is the single most useful change for
robustness: it moves the sideways push limit from 1.25 to 1.75 m/s, gives the slope margin, and is what lets a
duty-0.70 trot pass main's walk gait clause as written (24 of 24 episodes; 0 of 18 at the neutral track). It needs
0.159 rad of fore abduction, more than main's roll action reach of +-0.150 rad, so main needs a reach near 0.20 rad
or a wide home pose. It costs 2.4-2.6 N m of standing roll torque (a third of the roll drives' rating).

### 4.3 What is not established

- **No learned policy exists that could run on the robot.** The build stack's four policies read 11 of 68 inputs the
  robot will not have; main's reads 15 of 59. The own-sensors training sheet is a draft. Main's walk scout at 300k
  steps does not follow commands (its motion is a command-independent drift under exploration noise).
- **Nothing turns at zero speed**, no steering policy exists, and no gait transition (crawl to trot) has been tested.
- **All walking numbers depend on the physics step and on contact softness.** Torque ratios fall 15-20 % and power
  up to 33 % when the 1 ms step is refined; single-sample peaks (foot load, gear torque) are not converged at 1 ms.
- **The hind knees reach their 18.9 N m limit about once a stride and the fore pitch drives reach 21 N m five or six
  times a second** in the ordinary trot, so there is no peak-torque headroom at the modelled mass.
- The lowest leg parts (ankle hubs 5 mm and limb covers 17 mm above the floor) have no collision shapes.

**Verdict: walks in simulation. Works with changes** (corrected timing, wide stance, command ramp, 0.30 m/s cap);
the hardware claim waits for the bench and an own-sensors controller.

---

## 5. Mechanics: actuation, power and heat

**Drive loading in the normal trot at 12.75 kg** *(sim, 13 flat runs)*: hind knee 4.1-5.6 N m RMS (0.60-0.83 of
6.75), hip pitch 5.1-5.5 N m (0.68-0.73 of 7.5), fore elbow 0.4-0.7 of its stand-in rating, roll 0.25. The hind knee
is "at or over rating" only in the slow gait, on a one-diagonal static hold (6.7 N m, 99 %), above 5 deg uphill, or
with payload on a slope. The hind legs' X4 drives are the binding ones; the X6 fore elbow never is.

| Finding | What it means |
|---|---|
| **The yardstick itself spans 5.1-8.6 N m.** | The X4's continuous torque is 7.5 N m on the maker's 83 rpm row, 8.0-8.5 N m at the 0-30 rpm the legs actually run, and about 5.1-6.6 N m on a mount that does not conduct heat (a bare housing sheds only 0.2 W/K). The 0.90 "pushrod efficiency" behind 6.75 N m has no source; a parallelogram is 1:1 and pin joints lose a few percent. The same 4.65 N m knee torque is 0.54 of rating on an aluminium mount at 27 C and 0.91 on a plastic one at 45 C. Mount every drive on aluminium tied to the structure and measure it. |
| **Rotor inertia is probably 12-33 times the model's** *(unverified datasheet reading)*. | The model uses 0.00324 kg m2 per X4 joint; the reseller figure reflects to 0.039 and the maker's listed figure to 0.106. The trot still walks at either, but pitch and knee RMS rise to 0.8-0.97 of rating at the high end, power rises 25 %, and gear torque at foot strike peaks at 30-49 N m on the fore pitch drives against the X4's 30 N m peak rating *(sim; the size depends on the inertia level, contact softness and physics step)*. Measure it on the first drive. |
| **The X6-60's 12 N m continuous figure is a stand-in**, and the X4's 10.5 N m "rated" torque is an intermittent rating that reaches 100 C in 5-12 minutes. | Ask for the X6 equilibrium table or measure it. |
| **The model's servo exceeds what the drive documents.** | kp 598.5 against a documented 0-500 (one paragraph says 0-1000), and damping 11.5 / 24.5 N m s/rad against 0-5 on older firmware. See section 7. |
| **Run time is about an hour, not 84-96 minutes.** | Central estimate 57-61 min of continuous trotting on 110-117 Wh usable (46-70 min band); the records' figure needs a draw below my low case. Budget 45-50 min per pack. |
| **Heat in the trunk is a battery and computer problem.** | The trunk shell is 0.21-0.35 m2 and holds 34-53 W (electronics and four roll drives); sealed it settles 22-67 K above the room, past the packs' 60 C class limit. 6-10 CFM of through-flow holds +10 K. The leg drives sit outside the trunk and need conduction paths or vented covers, not trunk airflow. In the model the packs sit 8 mm from a hind roll drive. |
| **Only 4.6-5.8 V separate a full pack from the drives' 55 V limit**, and the ideal diodes block regeneration. | A powered knock-over returns 3-4 J at up to 550 W. Fit about 13 mF at the distribution point or a clamp rated by peak power (5 ohm or less), set the drives' over-voltage trip near 54 V, and drop servo gains on a tilt trigger. |
| **A 100 A main fuse on a 10-12 AWG trunk** leaves 40-100 A unprotected. | All twelve drives stalled draw 40 A; use a 50-60 A fuse and 15-20 A leg fuses, and give the limb power connector a rating. |
| **A knock-over drives X4 joints to 150-310 rpm** against the 83 rpm cap. | Neither simulator models the cap or a torque-speed curve. Ask the maker what the drive does above rated speed at 48 V. |

**Hardware changes that were tested and do not help by themselves:** X6 drives on the hind knees (+0.92 kg) with the
untuned trot (slow gait in 3 of 4 runs); a straighter hind leg (worse); direct-drive knees for torque (no gain at
matched centre of mass: 4.94 against 4.95 N m at 16 kg; they do remove the rod load and about 20 parts); a 1.3:1
knee crank if the maker's inertia figure is right (the reflected inertia cancels the gain). Section 10 tests them
again with a retuned gait and a pessimistic build.

**Verdict: workable with changes.** The drive set is adequate for a flat-floor walker at 0.15-0.30 m/s if the mounts
conduct, the gait is the corrected one and the built mass stays near the model's. Whether it stays adequate at a
heavier build is the subject of section 10.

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
m/s). It still needs the frame members redrawn, the range-sensor mount moved and 1.2 mm off the tail base. Moving
the leg plane 45 mm outboard, the other option tested, costs 60 % more roll torque, 15 % more hind-knee torque and
90 mm of width, and is not needed.

| Finding | Status | What to do |
|---|---|---|
| **Overhung 28 mm crank loads the knee and elbow drive bearings.** Rod force is 1,500-1,640 N at the X6's limit in the range the trot uses and 675-750 N at the hind knee's limit, which the trot reaches about 3,300 times an hour. | Loads confirmed; the ratio to a bearing rating is unknown (the one listing found gives 1.3 kN radial, 1.0 kN axial for the X4, *unverified*) | Make the clevis the link itself: two side plates with both cranks and the rod between them in the leg plane, so the drive output carries torque only. Longer cranks do not fix it (holding the load to half the listed figure needs 83-106 mm) |
| **Roll and pitch outputs carry the leg's bending moment**: 15-36 N m peak in the trot. Three quarters of it is intrinsic to a serial roll-pitch hip. | Loads confirmed by a second method; rating unknown | A support bearing opposite each drive (fork or cradle): 30 N m over 60 mm is 500 N per bearing. Ask the maker for the moment rating |
| **A sideways tip-over lands on bare drives, the frill and a horn**: 1.8-2.0 kN on a fore X6, 1.1-1.2 kN on a hind X4, 165-300 N m through a fore roll flange. A 0.02 s knock of 10-12 N s tips the standing robot. | Confirmed (order of magnitude; contact-stiffness dependent) | Bumpers help (flange moment down to 61-158 N m) but do not bring it inside ratings; breakaway frill, horn and tail mounts; an overhead tether for all early walking is the only reliable protection |
| **Joint end stops do not exist**, yet the power-off rest pose and the stand-up rely on them. | Confirmed | Section 3: stops at the joints, sized by energy |
| **The ladder chassis is torsionally soft**: 800 N m/rad, 3.1 mm of twist across the track in a diagonal stance, about as much again as the leg servos give. | Confirmed (calc) | A closed section is 29 times stiffer for the same mass, but the bay's electronics do not fit inside an 80 x 60 mm box; a 160 x 80 x 1.0 mm box that encloses the bay gives 66,000 N m/rad at 0.67 kg if its covers are structural. This is decision D5 |
| **Placeholder leg parts fail hand stress checks at the drive limits**: 583 MPa in the 3 x 12 mm strap, 259-380 MPa in the 12.8 mm axle. | Confirmed (calc) | They are placeholders; a realistic estimate for frame, links, joints, feet and fasteners is 2.6-3.8 kg against the ledger's 1.84 kg |
| **Built mass will exceed 12.75 kg.** 47 % of the mass is estimated; the shell in the model covers only an arch over the bay (0.15 m2 of about 1.1 m2); the harness is 0.23 kg for twelve 48 V drives. One reviewer's estimate is 15.5 kg. | The estimate is judgement and cannot be checked without CAD | Track mass per part from CAD and hold the fore-aft centre of mass, which matters as much as the total (below) |
| **Fore-aft centre of mass is a first-order design variable.** With the frozen trot, moving the 1.01 kg battery 50 mm aft takes the hind knee from 0.63 to 0.92 of rating; 50-100 mm forward gives 0.60. | Confirmed for the frozen trot; section 10 retests with the corrected one | Put a centre-of-mass window in the packaging rules; randomise it +-10 mm in training |
| **The fore cranks and rod sit 18-28 mm outside the limb cover** at child height, carrying 0.7-1.6 kN. | Seen in passing | Guard or gaiter; with the side-plate link above it moves inboard |
| Bay blocks 0-2.5 mm apart; head and tail hang on servo outputs with no bearing or stop; leg-to-leg clash region (1 % of poses, outside the walking range) | Recorded already or minor | Lay out the bay in CAD; carry head and tail on their own bearings with hard stops; coupled software limit on fore-aft pitch |

Remaining mechanical design before a full build: about 80-125 person-days *(judgement, not checked)*.

**Verdict: does not work as designed, but nothing found requires a different robot.** The joint axes, link lengths,
drive set and track can all stay. What is missing is the design.

---

## 7. Simulation fidelity and sensing

The model audit, the agreement between the build's and main's environments and the derivation check all hold.
What does not match a buildable robot:

| Gap | Size | Action |
|---|---|---|
| **Servo model** | kp 598.5 N m/rad, kd 11.5 (pitch, flexion) and 24.5 (roll) N m s/rad on all twelve leg drives; the drive's motion mode documents kp 0-500 and kd 0-5 *(unverified, units unconfirmed)* | Re-base at kp 500, kd 5 and say the loop runs inside the drive. The corrected trot walks on it (0 of 10 slow, worst drive 0.73). With inertia x12 the joints become underdamped (damping ratio 0.5) and the delay budget is 20 ms: 30 ms gives 3 of 10 slow |
| **Sensors** | 15 of main's 59 inputs and 11 of the build's 68 have no sensor on the parts list (body velocity, four foot loads, ankle angles and rates) | Minimum set: 12 drive encoders plus IMU gyro and gravity direction, all already bought. Train the actor on those plus history; keep the rest for the critic |
| **Randomisation** | Friction, mass, kp and force limit are randomised. kd, rotor inertia, dry friction (zero on every joint), backlash, joint zeros, IMU bias and ground height are not | Add: inertia x1-x15, friction 0-1 N m, kd 3-5, kp x0.7-1.1, joint zeros +-1 deg, delay 0-30 ms, centre of mass +-10 mm |
| **Backlash** | 10-15 arcmin per drive plus rod-end lash gives 1.8-2.8 mm of fore-aft foot play, more than the stance gate's 0.8 mm drift bar | Re-state stance bars for hardware to include the dead band |
| **Control stack** | Drive mode, loop placement, bus layout and estimator are undefined (D3 open) | Policy at 50 Hz on the Jetson; one Teensy with three CAN buses of four drives at 500 Hz (44-54 % bus load; 250 Hz as fallback) doing interpolation, IMU, leg odometry and the safety monitor; PD in the drives; the hardware stop chain independent of the Teensy |
| **Main's observation omits the action-filter state** | The build's carries it | Use the build's layout |
| **Physics step** | Peaks and power are not converged at 1 ms | Report headline cells at 0.5 ms as a second reading |

Two "sensor risks" raised in the first pass were downgraded on checking: the IMU pitch-bias sensitivity and the
30-40 ms delay degradation both disappear when `k_pitch` is 0, so neither is evidence that a better IMU is needed.

**Verdict: works with changes.** The simulation is good enough to design against once the servo is re-based and the
five drive unknowns are measured; it is not yet evidence about hardware.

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

Both policies march in place; neither falls. The reward gap between marching and standing still is 0.05 %, and
training made both seeds worse after 0.6-0.8M steps.

### 8.2 Why it fails *(sim; reproduced on a second seed with independent training and metric code)*

- **The action scale is 20-40 times too coarse for the tight bars.** One unit of action moves a foot 77-118 mm
  against a leg that is 52-96 N/mm stiff. White action noise of 0.005 of full scale passes; 0.01 breaks the 1.23
  body-weight bar; 0.02 breaks the 0.8 mm bar; PPO starts exploring at 0.2.
- **The reward cannot see it.** At round-2 weights, noise that fails both bars costs 0.96 of 1500 (0.064 %). The
  D67 change adds about 0.8 % of one batch's gradient noise. Smoothness x50 is nearly inert (it prices the action
  after the filter); the change is in effect spin x10.
- **The policy's own gain grows with training** (about steps^0.55): sensor noise through that gain becomes foot
  chatter, then stepping by about 50k steps. A second channel is a slow drift of the mean pose (0.5-0.7 deg of joint
  offset), which alone unloads a foot. 94 % of the noise-driven jitter enters through two assumed noise figures
  (gravity direction 1.15 deg white, joint position 0.29 deg white) that nobody has measured.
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
   This needs an owner decision (it runs against D-D70 and D67) and either a zero-policy checkpoint or a manifest
   change, because the walk declares `warm_start_from = "stance"`. Common practice has no stance stage: standing is
   a zero command inside the walking policy, with a fraction of standing episodes and a stand-still posture term.
2. **Stand on hardware by switching to a servo hold** when the command is zero and the body has settled, on the
   soft standing gain of section 3. Feedback at the stand is possible if it is slow: gain-1 joint feedback through a
   0.4 Hz low-pass is 8 of 8 clean.
3. **If a trained stance is kept**, re-base the bars on what a quiet closed loop can do (drift 3 mm, settle peak 2.0
   body weights, as D60 allows) and add a direct load-share or force-ripple term; shrinking the action range alone
   still fails the settle bar by 200k steps.
4. **Put a 200k-step scout with deterministic gate metrics in front of every long run.** Every stance question in
   this review was answered in about 7 minutes of CPU that way.
5. **Train the hardware walk on the build stack** (692-878 steps/s on Colab against main's 137-140) with the robot's
   own sensors, and add a zero-command row (touchdown rate, support, load share) to its report: no build-stack
   policy has ever been checked for quiet standing.
6. **Main's trainer is slow for a known reason and an unknown one.** Two `np.isin` scans cost 28 % of each
   environment step (a lookup table is bit-identical and 1.3 times faster); subprocess environments give another
   1.4 times. Colab is still 2.7-3.8 times slower than this review's 4-core sandbox, and the first thing to check is
   whether the L4 runtime puts a 256 x 256 MLP with four environments on the GPU.

**Verdict: the stance stage does not work as designed and does not need to.**

---

## 9. Cost, schedule and safety

**Cost.** The parts table sums to $17,316 and lands at $20,751-$23,635 on the project's own counting, so the $20k
all-in ceiling (D12) is missed by $0.75k-$3.6k. The 18 Nov accounting that fits inside $20k moves about $2.2k of
bench gear and spares elsewhere without removing it. An independent estimate: the robot's own parts $17.2k (P50);
the D12 scope $23.7k; through a first demo with a road case, barriers and event cover $26.0k (P90 $29.0k). Left out
or under-priced: the frame has no drawing and no quote; duty is applied to the drives only; the M8 steel linkage is
not re-priced; labour is not counted. Priced scope cuts total about $1.95k and do not close the gap. Plan on
$26k-$27k all-in with $30k as the cap, or hold $20k for the robot's own parts with a separate line of $8k-$10k.

**Schedule.** 42 weeks remain to 30 Sep 2027 against 37.5 weeks of likely durations on the critical path (decisions,
leg CAD, one-leg article and bench, four-leg order, lead time, assembly, bring-up, walking, steering, sign-off):
about five weeks of float. The chance of readiness by then is somewhere between 5 % and 60 % depending on
assumptions and cannot be narrowed until one hardware task has a measured duration; a four-week later start cuts it
by a factor of 1.5 to 12 in every variant. Long-lead parts the records already know (main fuse 16-23 weeks, 48 V
supply about 12 weeks, foot load cells 21-23 weeks) are in neither the schedule nor a first order. The T. rex
restart (latest 1 Mar 2027 if D6 keeps it) takes the same people and cash from March. Decide a fallback showing now:
if the four-leg order is not placed by mid-April, Q3 2027 becomes a tethered walk under a catch line or a standing
animatronic with simulation video.

**Safety** *(sim and calc)*.

| Hazard | Finding | Action |
|---|---|---|
| Runaway | A periodic controller fault (targets alternating between extremes at 4 Hz) runs the robot upright at 1.6 m/s: 3.2 m in 2.5 s, tilt under 14 deg, controller alive. The planned watchdog (heartbeat, bus voltage, tilt) does not see it | Add an over-speed trip independent of the main controller: cutting 0.1 s after body speed passes 0.6-0.8 m/s holds every tested fault to 1.1-1.25 m. Set barrier distance from that |
| Stop | A fast power cut is a 0.13 m collapse at up to 0.9 m/s | A belly skid or sit pads in the chassis CAD; a second contactor with monitored contacts; name and bench-test the radio stop |
| Pinch | 205-756 N at the fore leg, 1.4-3.1 kN in the rod, against a 140 N finger limit for collaborative robots; still over at half torque | Guard the cranks and knee gaps; "stop pressed and contactor open" before any hand enters a leg |
| Tip | 4.1 J tips it sideways; 35 N at 0.55 m does it slowly | Rigid low barrier, two people per demo, soft horn tips |
| Battery | 2 x 6S soft-pouch packs, 146.5 Wh, 198 A capability behind a 100 A fuse; the cut-off (D47) is in no wiring design; packs 8 mm from a drive housing | Fix the pack position and a thermal barrier in CAD; wire a cut-off temperature input to the pack face; ask the actual venue for its charging rule |

**Verdict: the programme does not work as planned** on cost and on the order of work; the safety concept needs the
over-speed trip, stops and guards designed in before the chassis CAD is frozen.

---

## 10. Proposed configurations

*Pending.* Three whole-robot configurations are being tested and then independently attacked as this draft is
committed: the corrected 60 cm (same drives and geometry, settings and layout only), a margin-hardware study for a
heavy build, and a smaller or simpler robot. This section is filled in by the next commit.

---

## 11. Corrections to the records

Statements in the records that this review found stale or wrong, for one tidy-up pass:

- "about 12 kg" (build README, main `docs/hardware/README.md`, `SIZES.md`) against 12.751 kg adopted and 13.053 kg
  with the cut-off; "$20.1k-$23.0k" against $20,752-$23,635 after D47.
- "its trot passed every rule at 10 ms" (main `docs/hardware/README.md`, `LESSONS_LEARNED.md`) is true of the
  superseded 188 mm roll-ankle model, not of the adopted one.
- "round 1 declined, so all decisions are open" and "T20 (recommended; decision D1 open)" against D1, D2 and D4
  adopted on 18 Nov.
- The slow gait's cause ("not investigated", walk report next step 1): the stance pitch-correction gain and the
  swing time (section 4.1).
- The heat study (`rl/analysis/REPORT_HEAT_35C.md`) is an open-air result; it has been quoted as if it included a
  shell.
- `sim/data/drives.json`: the servo block lists the 75 cm design's servos; the X4's 10.5 N m should be labelled
  intermittent; `transmission_efficiency` 0.90 has no source.
- The form-factor study's size comparison was judged with the frozen trot and inherits its slow gait (section 10).
- `bench/BENCH_PLAN_FORELEG.md` is the 75 cm foreleg's plan.

---

## 12. Limits of this review

- Simulation and desk work only, on one model, sharing its contact, servo and inertia assumptions with the records
  it checks. Agreement between two scripts on the same model is not hardware evidence.
- No learned trike60 policy was available to test (the Drive checkpoints were too large to pull through the
  connector), so nothing here measures a learned policy's sensitivity; the walking results are for the scripted trot.
- The training probes are short (at most 300k of 11M steps, one seed each); the round-2 prediction rests on them and
  on the round-1 record.
- Maker datasheet values (motion-mode gain ranges, rotor inertia, bearing ratings, X6 variant) could not be read at
  source. Each is flagged where used and is on the bench list.
- Not checked: neck and tail servo loads in a tip-over, the 15.5 kg mass estimate line by line, CAN latency, the BMS,
  insurance and certified-stop prices, the person-day estimate, shell clearance at 9 deg of abduction.
- Sensor-noise seeds give near-identical trajectories on a nominal model, so sample sizes are counts of distinct
  conditions, not of seeds.

---

## Appendix A. Finding register

Status: C confirmed by the independent checker; P confirmed with corrections (the text above carries the corrected
claim); U could not be checked; N not re-checked.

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
| KNEE-1 | medium | Two hind-knee fixes tested: a straighter hind leg makes it worse; a 1.2:1 crank helps only at moderate mass | P |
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

## Appendix B. Reproducing the results that matter

All on the build branch at `24e79822` with its pinned environment (`rl/requirements-colab.txt`), unless noted.

- **Slow gait is a controller setting (4.1).** In `walk/walk60.py` set `WalkParams.k_pitch` to 0 (or `duty` 0.65
  with `period_s` 0.80-0.85) and re-run the judged conditions of `walk/fore128_walk60.py`; count episodes whose
  10-20 s speed is under 0.9 of the command and whose hind-knee RMS exceeds 6.75 N m.
- **Wide stance (4.2).** Offset the neutral foot targets 40 mm outward per side and repeat the side-push sweep at
  0.75-1.75 m/s-equivalent over four stride phases and both directions.
- **Static indeterminacy (3).** Load the adopted model, hold the home keyframe, raise a 1-5 mm plate under one sole
  or add +-0.25-1 deg to the joint targets, and read the four sole contact forces after 10 s; repeat with
  `impratio` 10 or noslip iterations, and with kp x0.25.
- **Round-2 prediction (8.2).** On main at `15738acc`, train the robot's stance stage for 200k steps with the
  committed weights and evaluate each checkpoint deterministically on the gate's per-episode measures at heading 0;
  compare with the zero action and with a policy after one update.
- **Realisable servo (7).** Set every leg actuator to kp 500, kv 5, joint armature x12 and frictionloss 0.6 N m,
  delay 20 ms, and repeat the walk conditions.
- **Hip layout (6).** Move each roll drive body 63 mm along its own axis and each pitch drive 41.7 mm inboard in a
  copy of the model, sweep the joint ranges for housing overlap with `mj_geomDistance`, and re-run the trot.
- **Runaway (9).** Alternate all leg targets between the two range extremes at 4 Hz from a stand and log centre-of-mass
  travel and tilt for 2.5 s.
