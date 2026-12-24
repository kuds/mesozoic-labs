# Triceratops robot · hold and locomote pilots

Follow the [notebook setup](README.md#train-the-60-cm-robot-in-colab) to train the 15.5 kg revision 2
robot. This port of [the hardware study](https://github.com/mesozoic-labs/mesozoic-labs/pull/733) keeps the 59-input,
12-action interface. Begin with a new hold. Save its normalization statistics and policy together.

> **The guided walk changed on 22 and 23 December 2026.** [Today's walk](#the-0275-ms-walk) comes first: up to 0.275 m/s
> with a 0.90 s stride. [Its start changed](#setting-off-with-every-foot-down) later on 23 December. Use commit `329b6bbd`
> to reproduce the earlier start. [The walk before it](#the-025-ms-walk) went up to 0.25 m/s with a 1.04 s stride, and
> [its starts and turns were revised](#starting-and-turning-with-less-scrubbing) on 23 December. Use commit `5a1151f4`
> to reproduce the revised one and `5c510ca8` for its first results. The revision 2 and revision 1 results after them
> used the earlier 1.10 s guide at 0.075–0.15 m/s. Use commit `36f0ffb8` to reproduce those for revision 2.

## What PPO controls

The twelve leg servos still receive position targets through the same action filter and delay.
The hold policy can correct the powered home pose by 2 mrad per axis. During locomote its four
pitch outputs jointly control stride amplitude. The remaining differences trim individual legs.
On transfer the actor starts with an added 0.70 pitch bias for each leg. This puts the nominal gait
within reach of the inherited policy immediately. A zero action produces no steps. A stationary
request keeps a standing robot still and brings a walking one to a stop, even with a positive drive. The [controller](robot/reference.py)
calculates nominal leg trajectories for a 0.90 s stride. PPO does not have to discover footfall order.

Each 20-second episode contains one fixed heading and speed, or a stationary request. The test
uses the normal command distribution with cruise speeds between 0.1375 and 0.275 m/s and an initial
heading offset of up to 0.26 rad. The live controller corrects deviations. Command changes,
expressive cues and following a sequence of directions are outside this experiment.

## The 0.275 m/s walk

Since 23 December 2026 the walk goes up to 0.275 m/s with a 0.90 s stride. The step pattern and body motion follow the
same rules as before. So did the starts and stops behind the first results here.
[The part below](#setting-off-with-every-foot-down) describes the start it has now. The 0.375 m/s speed scale and every
gate threshold stay. The tracking average still covers one stride. The gate adds that time to the settling allowance of
an episode's first request, which therefore gets 0.14 s less than before. The shorter average also clears sooner after a
stop, so a restart counts as settled about 0.08 s earlier with the same allowance. All results here are simulation of
the fixed guide.

It passed the official Follow panel (reset seeds 3042–3061) on 20 of 20 episodes. On Locomote episodes from seeds
3042–3075 it passed 31 of 31 cruises and 3 of 3 stands. Nothing fell.

| 80 matched Follow episodes (seeds 80000–80079) | 0.25 m/s walk | 0.275 m/s walk |
|---|---:|---:|
| Passed the follow gate | 76 | 77 |
| Mean speed, with slower requests, starts and stops | 0.177 m/s | 0.192 m/s |
| Slip | 2.5 mm/s | 2.4 mm/s |
| Left-right alternation index | 0.963 | 0.988 |
| Mean roll range | 5.2° | 4.6° |
| Episodes with a drive over its continuous rating for 1 s | 6 | 1 |
| Mean load of the hottest drive over the episode | 0.62 | 0.68 |

The three misses are restarts after a stop that settle too slowly. Loads are RMS torque against the provisional
continuous rating. **The quicker walk costs motor heat.** The hottest drive, a hind knee, averaged 0.78 in the worst
episode. Resistive heating grows with the square of the load, so it is about 19% higher. Heating over minutes is still
untested.

It tolerates wrong joint zeros better than the walk before it. The 24 episodes and errors match the first table
[below](#what-the-walk-tolerates):

| Zero error in every joint | 0.25 m/s walk passed | 0.275 m/s walk passed |
|---|---:|---:|
| Up to 0.25° | 21 | 22 |
| Up to 0.5° | 17 | 22 |
| Up to 1° | 14 | 19 |

Twelve episodes in each of ten other conditions below (seeds 83000–83011) gave the same picture as before: within one
pass of the earlier walk each time, and no falls. They were friction 0.25 and 1.2, a 50 ms delay, a 70% force limit, 60%
stiffness, both push strengths, the 2 kg payload, the raised rotor inertia and the combined bad build. The payload took
the hottest drive's mean load to 0.79.

It also repeated the uneven-floor walks below at 0.275 m/s (seeds 85000–85011, 12 on each floor). Nothing fell, on bumps
up to 20 mm or on rolling ground with spots as steep as 6°. It covered 7–9% more ground than the earlier walk on every
floor. On the 20 mm bumps the body rolled through 10.6° on average, against 9.9° before, and it finished at most 3.3° off
its heading, against 1.2°.

### Setting off with every foot down

The walk used to start part-way through a stride, with the hind right foot in mid-swing. The robot was still standing on
that foot, and it sped up slowly, so it balanced on two feet for about a third of a second before it was moving, tipped
back, and lurched when the other two landed. Most straight restarts were late. Keeping that foot down is not enough on
its own: the quicker speed-up below is needed too.

Since later on 23 December 2026 a foot that the start finds in mid-swing stays down until its next swing. The walk also:

* speeds up at 0.45 m/s² instead of 0.30, and eases its legs in over 0.12 s instead of 0.25 s
* fades the square stance into the walking one in 0.45 s instead of 0.90 s
* eases into a turn at 0.40 rad/s² instead of 0.60, which also applies while it walks
* leads with the fore foot on the inside of a turn, so a left start mirrors a right one
* brakes at 0.40 m/s² instead of 0.60 when it is told to stop within 0.9 s of setting off
* finishes the last step of a stop, in up to 0.3 s, before it sets off again

The steady walk and a straight stop from it are unchanged. A stop out of a turn turns about 1° further. These are paired
simulations of the fixed guide:

| | Earlier start | Every foot down |
|---|---:|---:|
| Passed the follow gate, seeds 80000–80079 | 77/80 | 80/80 |
| Passed the follow gate, seeds 86000–86039 | 37/40 | 40/40 |
| Restarts that settled in time in those 120 episodes | 34/45 | 43/45 |
| Those episodes with a drive over its continuous rating for 1 s | 3 | 0 |

The next table covers 60 restarts after a stop that were not used to choose this start: seeds 98400–98419, each straight
ahead and with a 14–29° turn to the left and to the right, at 0.16–0.27 m/s.

| Mean of 60 restarts | Earlier start | Every foot down |
|---|---:|---:|
| Settled in time | 38 | 49 |
| Time to 80% of the requested speed | 0.73 s | 0.51 s |
| Speed lost on the way there | 28 mm/s | 3 mm/s |
| Roll range in the first 1.5 s | 4.3° | 2.3° |
| Pitch range in the first 1.5 s | 2.6° | 1.3° |
| Slide of the loaded feet, all four added | 28 mm | 18 mm |
| Highest load on one foot (10 ms mean) | 1.15 body weights | 0.89 body weights |
| Highest 1 s load of a drive | 0.85 | 0.79 |
| Highest sideways speed of the body in the first 0.3 s | 59 mm/s | 149 mm/s |

The official panels still pass in full: 20 of 20 Follow episodes, 31 of 31 cruises and 3 of 3 stands. The Follow
policies of seeds 50, 54 and 58 that were trained on the 0.275 m/s walk with its earlier start were also run with this
one, on 24 episodes each (seeds 80000–80023). Each passed 24, against 22 before. The guide alone passed 21 of those 24
episodes with an error of up to 1° in every joint zero, against 19. Under light pushes it passed 42 of 48 either way
(seeds 83100–83147).

The uneven floors and the ten other conditions above were repeated with this start on the same seeds. The robot covered
1–2% more ground on every floor and rolled and pitched about as much as before. Of the 120 episodes in the ten
conditions 108 passed, against 104. The weaker push was the only condition with fewer passes, 9 of 12 against 10.
Nothing fell in any run with this start.

Some limits remain:

* **Sideways shift:** the body moves over its standing feet much faster than before, and a little faster than in the
  steady walk, which reaches about 140 mm/s. Easing that shift in over 0.15–0.30 s made the robot tip more and land
  harder.
* **Fast straight restarts:** 9 of the 20 straight ones above settled in time, all of them at 0.21 m/s or slower. The 11
  from 0.22 m/s up were late. With the earlier start all 20 were late. The gate gives them 1 s.
* **Interrupted starts:** in 32 runs of two starts and two stops, each cut off after 0.1–1.2 s, the sharpest
  acceleration was about the same as before (1.39 against 1.31 m/s²) and the body rocked less. The robot travels about
  25 mm further after an early stop (64 against 39 mm in 16 stops), because it is already moving faster and brakes more
  gently.
* **Reach:** on a straight start above about 0.22 m/s the pitch target of the waiting hind foot passes the servo range,
  by up to 16%, for up to 0.1 s around liftoff. The guide clips it there.
* **Hardware:** none of this has been tried on a robot.

## The 0.25 m/s walk

These checks ran on 22 December 2026 with the same panels as the pilots below, 20 cruises and five stands from reset
seed 3042. They are simulation only.

| Controller | Final cruises | Final stands | Speed error | Gate |
|---|---:|---:|---:|---|
| Fixed guide | 20/20 | 5/5 | 4.4 mm/s | Pass |
| PPO 42 | 20/20 | 5/5 | 6.1 mm/s | Pass |

PPO 42 trained for 8,192 hold steps and 16,384 locomote steps. Its hold was not scored on the hold gate. The run
shows that the trainer can start from the new guide. It does not show a learned improvement.

Three wider checks drove the fixed guide on fresh reset seeds:

* **Cruising at 0.25 m/s:** 40 of 40 cruises passed the walk gate at a mean of 0.244 m/s. The hottest drive averaged
  0.63 of its provisional continuous rating and reached 0.72 in the worst run. X4 joints peaked at 50 rpm against the
  83 rpm rating. In 2 of the 40 runs a drive briefly wanted more torque than its simulated limit.
* **Following directions:** 18 of 20 episodes passed the follow gate. The two misses missed the turn check. The section
  below shows that the usual cause is a slow restart, not the turn.
* **Stopping from 0.25 m/s:** the robot was still 0.84–0.94 s after the request in eight trials spread over the stride.

No run fell. The X4's rotor inertia and its continuous rating on the real mount are still unmeasured.

### Starting and turning with less scrubbing

Each time the walk changed speed or turn, it recalculated where every foot should be, including feet already on the
ground. While it sped up, planted feet ahead of their mid-stance point were pushed forward and those behind it back. The
feet scrubbed against each other through the floor. Since 23 December 2026 a planted foot stays where it landed. This version
of the walk sped up at 0.30 m/s² instead of 0.18.

| 100 follow episodes, fixed guide | 22 December walk | Revised 23 December |
|---|---:|---:|
| Passed the follow gate, official 20 | 19 | 20 |
| Passed the follow gate, fresh 80 | 74 | 76 |
| Restarts after a stop that settled in time | 20/34 | 27/34 |
| Mean time to settle at the start of an episode | 1.53 s | 1.26 s |
| Episodes with a drive over its continuous rating for 1 s | 27 | 6 |
| Slip | 3.0 mm/s | 2.5 mm/s |
| Mean pitch range | 3.3° | 2.9° |
| Mean roll range | 5.8° | 5.1° |
| Walking steps with a leg target beyond the servo range | 0.3% | 1.1% |

The fixed guide drove the official follow panel (reset seeds 3042–3061) and 80 fresh seeds (80000–80079) in simulation.
Load is the highest 1 s RMS torque against the provisional continuous rating. Slip is the mean slide speed of all four
feet while walking, counting a lifted foot as still. The fixed guide also passed 28 of 28 walk episodes from seed 3042
under both walks, and nothing fell.

Some limits remain:

* **Load:** the highest 1 s load barely moved, from 1.21 to 1.19 times the rating. The two worst episodes now reach it at
  a hip pitch drive after a stop. Seeds 80000 and 80031 went over the rating for the first time.
* **First quarter-second of a start:** the feet still slide while the legs ease from the standing pose into the walk.
* **Reach:** when the robot speeds up and turns at once, a front leg target can pass the servo range just before liftoff.
  In simulation the foot still slid less than about 2 mm.

The remaining follow misses are all restarts that go almost straight ahead. The gate gives a moving request 1 s to
settle plus time for the heading change. The first request of an episode also gets the time the speed average takes
to fill: 1.04 s for this walk and 0.90 s for the 0.275 m/s one. A restart after a stop has the same average to fill and
gets no extra time. This walk needs about 1.2–1.5 s, so it cannot make a straight restart within 1 s without lunging.

### What short training changes

Measured on 23 December 2026, in simulation only. Seeds 50 and 58 were trained for 100,000 Locomote and 100,000 Follow
steps from the seed 58 Hold. Both passed the official gates: 20 of 20 walks, 5 of 5 stands and 20 of 20 Follow episodes.
The Follow checkpoints that the gate selected, after 32,768 of those steps, were then run on 80 fresh Follow episodes
(seeds 80000–80079), paired with the fixed guide. Both were still slightly worse than the guide alone:

| 80 fresh follow episodes | Fixed guide | Seed 58 | Seed 50 |
|---|---:|---:|---:|
| Passed the follow gate | 76 | 74 | 75 |
| Mean speed | 0.177 m/s | 0.170 m/s | 0.171 m/s |
| Slip | 2.5 mm/s | 3.4 mm/s | 3.3 mm/s |
| Left-right alternation index | 0.963 | 0.902 | 0.909 |

Speed was lower and slip higher in all 80 episodes, for both seeds. Nothing fell.

The cause was the stride size. The guide divides the mean pitch output by `reference_drive` and clamps it at a full
stride. A new policy started exactly there, so training noise could only shorten the stride, by 8% on average, and
training learned to shorten it: the selected and the final policies walked at about 0.98 of a full stride. On the first 40
of those episodes, holding the selected policies at a full stride brought them back to the guide on speed, slip,
alternation and restart time. Zeroing their trims instead did not.

A new policy now starts at a mean pitch output of 0.70 instead of 0.50, where the same noise shortens the stride by 0.2%.
Two runs trained with that start. Their final checkpoints, after all 100,000 Follow steps, are compared here on the same 40
episodes with the final checkpoints trained from 0.50:

| Difference from the fixed guide | Start 0.50, seeds 58 / 50 | Start 0.70, seeds 58 / 50 |
|---|---:|---:|
| Mean speed | −0.009 / −0.009 m/s | +0.000 / +0.000 m/s |
| Slip | +1.1 / +1.1 mm/s | −0.1 / −0.0 mm/s |
| Left-right alternation index | −0.07 / −0.06 | −0.00 / +0.00 |
| Restart after a stop | +0.04 / +0.04 s | −0.01 / +0.00 s |

On Follow these short runs now walk like the guide and do not beat it. The number of passes did not change: 36 and 37 of
40 from either start, against 37 for the guide. On 40 fresh straight walks (Locomote, seeds from 81000) their final
Locomote checkpoints were slightly better than the guide: about 0.001 m/s faster, with 8–9% less slip (1.9 against
2.0 mm/s). All of them passed, against 38 and 39 of 40 from the 0.50 start. The task is unchanged, so earlier checkpoints
stay valid.

As a last check, seeds 50, 54 and 58 were trained from the new start with the full notebook recipe. All three passed the
official gates: 20 of 20 walks, 5 of 5 stands and 20 of 20 Follow episodes. On 40 Follow episodes kept unused until then
(seeds 82000–82039), the checkpoints the gate selected passed 39 each and the guide 38. They were 0.0005–0.0008 m/s
faster than the guide and slipped 3–4% less, so in practice they walk the same.

Training up to 400,000 Locomote steps did not help. With the speed ramp and the warm-up limits switched off, seed 58's final
Locomote checkpoint passed 40 of 40 straight walks after 100,000 steps and 37 of 40 after 400,000. The longer run's steps
were less even (left-right alternation index 0.92 against 1.00) and slipped more. Two more 400,000-step runs, trained
with joint-zero errors (see below), passed 40 of 40 with an index of 0.96 and 0.99. The reward does not price evenness, so
judge longer runs by the gate, not by their reward.

The core robot lacks 15 of the 59 inputs. The selected policies from the 0.50 start were run on the same 40 episodes with
the commanded speed standing in for the measured forward speed and constants for the other 14. They had no falls and
passed about as many as with the real values. The same held after adding a 2° pitch tilt, a 1° roll tilt and a 0.02 rad/s
bias to the IMU and one control step of sensor delay. These policies depend little on their inputs, so this says little
about one trained for longer.

### What the walk tolerates

Measured on 23 December 2026 with the 0.25 m/s walk, in simulation only. Unless noted, this is the fixed guide on Follow
episodes. The guide
ignores its sensors, so these results do not carry over to a policy that reacts to them. No episode in any of these tests
ended in a fall.

**Joint zeros matter most of the build errors tested.** Each leg joint's zero was set wrong by a random amount up to the
limit shown, unseen by its encoder. Every row uses the same 24 episodes (seeds 80000–80023):

| Zero error | Passed | Left-right alternation index |
|---|---:|---:|
| None | 21 | 0.96 |
| Up to 0.25° in every joint | 21 | 0.94 |
| Up to 0.5° in every joint | 17 | 0.89 |
| Up to 1° in every joint | 14 | 0.82 |
| Up to 1° in the four hip-pitch joints only | 21 | 0.94 |
| Up to 1° in the four hip-roll joints only | 20 | 0.90 |
| Up to 1° in the four knees only | 17 | 0.86 |

Three episodes miss in every row, also without an error, because a restart after a stop settles too slowly. Every added
miss is uneven left-right steps. The knees looked worst and the hip roll next, but 24 episodes do not separate those
two. Hip pitch hardly mattered. Calibrate the joint zeros to about 0.25°, the knees and hip roll first.

Training absorbs little of a zero error so far. Two policies trained for 400,000 Locomote steps with errors of up to 1°
drawn afresh each episode passed 16 of these 24 each (seeds 50 and 58). That is not clearly different from the guide's 14.
The two short runs passed 13 each, and one 400,000-step run without such errors passed 11.

**Other conditions**, 12 episodes each (seeds 83000–83011). Normal here is a 10 ms servo delay, friction 0.6–1.0, servo
stiffness 90–110% and a force limit of 85–100%:

| Condition | Passed | Over the provisional continuous rating for 1 s |
|---|---:|---:|
| Normal | 12 | 1 |
| Friction 0.25 / 0.4 / 1.2 | 12 / 12 / 11 | 1 / 0 / 0 |
| Servo delay 30 / 50 ms in total | 11 / 11 | 1 / 1 |
| Servo force limit at 70% | 12 | 1 |
| Servo stiffness at 60% | 11 | 0 |
| 2 kg payload | 11 | 8 |
| 2.7 times the rotor inertia in all but the fore knees | 12 | 3 |
| That inertia, zero errors up to 1° and friction 1.2 | 8 | 7 |
| Pushes at 0.5 / 1.0 of the capture speed, every 5 s | 10 / 5 | 5 / 12 |

**Uneven floors.** The guide walked straight ahead at 0.25 m/s for 12 s, 12 times on each floor (seeds 85000–85011). The
first 0.8 m was flat. After that came smooth bumps up to 5, 10 or 20 mm high, or gently rolling ground whose steepest spots
were 3° or 6°, typically about 1° and 2°. It covered 2.7–2.8 m on average and finished at most 7 cm to the side and 1.5°
off its heading. On the 20 mm bumps the body rolled through 9.9° on average, against 4.2° on a flat floor. A steady ramp
and obstacles with edges, such as cables and thresholds, were not tested.

**Faster or livelier walks**, 24 fresh episodes each (seeds 84100–84123), with the guide alone. The 0.275 m/s walk with a
0.90 s stride was then adopted:

| Walk | Passed | Mean speed | Slip | Body roll, standard deviation |
|---|---:|---:|---:|---:|
| Before: 1.04 s stride, 0.25 m/s | 24 | 0.179 m/s | 2.7 mm/s | 0.64° |
| 0.90 s stride, 0.275 m/s | 24 | 0.194 m/s | 2.5 mm/s | 0.69° |
| 0.85 s stride, 0.30 m/s | 24 | 0.203 m/s | 3.5 mm/s | 0.98° |
| 0.25 m/s with 1.4 times the sway and 3 times the heave | 24 | 0.177 m/s | 2.9 mm/s | 0.89° |
| 0.275 m/s with the same extra body motion | 23 | 0.180 m/s | 4.7 mm/s | 1.33° |

Mean speed includes slower commands, starts and stops. No policy had been trained on these options when this was measured. The two short-run policies
from the 0.70 start, trained on the 0.25 m/s walk, also passed all 24 episodes of each of the first three options. They
slipped about 0.2 mm/s more than the guide at 0.275 m/s and 0.6 mm/s more at 0.30 m/s. A 0.80 s stride at 0.30 m/s passed 14 of 16 in a first look (seeds
84000–84015) and slipped 5.9 mm/s, against 2.6 mm/s for the 0.25 m/s walk. Not tested: motor heating over minutes, gear
backlash and cable drag.

## Revision 2 at 15.5 kg, earlier walk

[Measurements, gate identifiers and checkpoint hashes](data/robot_ppo_pilot_r2.json)

Each PPO seed trained for 8,192 hold steps, then 16,384 locomote steps from its own hold checkpoint and
normalization statistics. The walkers trained while hold scoring continued. These short CPU pilots use
the notebook trainer and the registered gates. They do not establish the success rate of full Colab
runs or certify a checkpoint for reuse in the notebook.

### Hold

| PPO seed | Clean seeds | Clean episodes | 95% lower bound | Worst displacement | Lowest foot share | Gate |
|---|---:|---:|---:|---:|---:|---|
| 42 | 38/40 | 228/240 | 0.851 | 1.158 mm | 16.87% | Pass |
| 43 | 38/40 | 228/240 | 0.851 | 1.161 mm | 16.88% | Pass |

The same 40 randomized resets are scored at six headings. A seed has to pass at every heading.
The 0.80 lower bound requires 37 clean seeds. The displacement cap remains 0.8 mm and the minimum
foot share remains 17%. At 0° the separate zero-action baseline stood for all 40 episodes. It passed
38, missed the displacement cap once and the foot share once. Its mean reward was 1499.819.
The training collapse detector uses 1499.8. The minimum reward for passing stays at 900.

### Locomote

| Controller | Selection cruises | Final cruises | Final stands | Speed error | Gate |
|---|---:|---:|---:|---:|---|
| Fixed guide | — | 17/20 | 5/5 | 1.70 mm/s | Pass |
| PPO 42 | 17/20 | 18/20 | 5/5 | 1.53 mm/s | Pass |
| PPO 43 | 18/20 | 17/20 | 5/5 | 1.75 mm/s | Pass |

Selection starts at reset seed 2042 and the final panel at 3042. Speed error is the mean absolute
difference between requested and measured speed along the heading across all 20 final cruises.
Zero action failed all 20 cruise requests. The fixed guide alone passes the gate, so these tests
show how well the combined controller walks. They offer little evidence of a learned improvement.

Both policies tracked every cruise after settling with no measured flight. The five misses were
all front-foot alternation scores below 0.75 at 0.133–0.142 m/s. Both missed resets 3049 and 3050.
Seed 43 also missed 3059. Its 17 successes are the minimum needed to pass the cruise gate.
At transfer, all 12 episodes of a small exploration scan on seed 42 reached 20 s. The scan used
reset seeds 3042, 3043 and 3052 with mean actions, inherited noise and log standard deviations −1.6 and −1.0.

### Drive limits

A deterministic replay sampled all twelve leg torques every millisecond against each episode's
randomized limits. At least one drive reached its limit in 8 of 20 cruises per policy. Seed 42 spent
384 of 400,000 physics steps at a limit and seed 43 spent 471. The highest single-drive RMS torque
over any 20 s cruise was 5.60 N·m. All five gait misses included brief saturation, as did eleven
successful cruises. The data cannot establish causation, continuous thermal capacity or hardware safety.

## Earlier 12.75 kg robot (revision 1)

The results below came from [#734](https://github.com/mesozoic-labs/mesozoic-labs/pull/734).
Use commit `64e46dac` to reproduce these runs.

[Measurements and checkpoint hashes](data/robot_ppo_pilot.json)

| Hold PPO seed and budget | Clean over all headings | Clean episodes | Lower bound | Worst window displacement |
|---|---:|---:|---:|---:|
| 42, 8,192 steps | 40/40 | 240/240 | 0.928 | 0.198 mm |
| 43, 8,192 steps | 40/40 | 240/240 | 0.928 | 0.203 mm |

Both policies maintained four-foot support throughout the scoring window. The lightest foot carried
at least 21.5% of the floor load, above the 17% requirement. The displacement limit was 0.8 mm.

The hold test uses 40 reset seeds, each turned to −90°, −45°, 0°, 45°, 90° and 180°. For the gate,
a seed counts only if it is clean in all six orientations. The one-sided 95% lower bound on that
fraction must reach 0.80. This statistic describes reset robustness within a trained policy. It cannot
estimate how often a new training run will succeed.

| Locomote controller | Successful cruises | Successful stands | Mean absolute speed error |
|---|---:|---:|---:|
| Fixed 0.50 pitch drive and no learned corrections | 20/20 | 5/5 | 4.24 mm/s |
| PPO seed 42, 16,384 steps | 20/20 | 5/5 | 3.47 mm/s |
| PPO seed 43, 16,384 steps | 20/20 | 5/5 | 3.63 mm/s |

For each trained policy the cruise survival and success lower bounds were 0.861, over the respective
0.80 and 0.60 requirements. Every cruise met the tracking tolerances after settling and had zero
measured flight. All 40 cruises had a fore and hind pair alternation score of 1.0. Mean stance slip
was about 16 mm/s. Speed error compares mean velocity along the requested heading to requested speed.
These tests support assisted walking. The guide accounts for most of the performance.

### Additional checks on revision 1

* A separate seed 42 hold trained for 98,304 steps produced 40/40 clean trials on seeds 4042–4081 at
  0°. This is a single-heading diagnostic.
* A separate 98,304-step locomote run initialized from the **8,192-step** seed 42 hold passed all
  20 cruise and five stand cases on a fresh panel beginning at 4042. Mean speed error was 3.39 mm/s.
* The warm-start noise scan on the original seed 42 hold reached the horizon in 12/12 trials. We
  used three seeds (3042, 3043, 3052) and one stream at each of mean, inherited noise, log standard
  deviation −1.6 and −1.0. The small scan cannot establish a safe noise ceiling.

## Scope and reproduction

These local CPU tests used the notebook's shared trainer, four environments, MuJoCo 3.10.0,
Gymnasium 1.3.0 and SB3 2.9.0. The first hold and locomote runs used two and four PPO updates.
The walking runs started from the saved hold pairs while the hold evaluations were running.
We evaluated the trained final pairs with the registered scoring functions and checked report
binding against each selected checkpoint. These are local experiments without published notebook
certificates. The normal notebook selects among candidate checkpoints and requires a certified parent.

The standard 11-million-step hold and 10-million-step locomote budgets are unchanged. Even the longer
revision 1 pilots finish inside the 100,000-step warm-up of locomote. The 2-million-step speed ramp starts at
25% of the target range in training. Evaluation uses the full range. Full-length training, Colab
runtime and actual hardware performance remain unverified.

From the repository root, install the training packages with the repository constraints. Use only
trusted checkpoints. The hold and walking gates take substantially longer than the short training runs.

```sh
python -m pip install -c constraints.txt -e ".[train]"
for seed in 42 43
do
  python -m environments.triceratops_horridus.scripts.hold_pilot --seed "$seed" --out "/tmp/hold-$seed" &&
  python -m environments.triceratops_horridus.scripts.locomote_pilot --seed "$seed" --hold "/tmp/hold-$seed" --out "/tmp/walk-$seed"
done
python -m environments.triceratops_horridus.scripts.locomote_pilot --guide --out /tmp/guide
python -m environments.triceratops_horridus.scripts.locomote_pilot --seed 42 --hold /tmp/hold-42 --steps 98304 --panel-seed 4042 --out /tmp/extra-walk
python -m environments.shared.scripts.warm_start_noise_scan --species triceratops_horridus --embodiment robot --model /tmp/hold-42/models/stage1_final.zip --vecnorm /tmp/hold-42/models/stage1_final_vecnorm.pkl --out-dir /tmp/scan --seeds 3042,3043,3052 --streams 1 --log-std -1.6 -1.0
```
