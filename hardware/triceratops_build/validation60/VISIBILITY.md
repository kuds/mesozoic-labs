# Camera sightlines during scripted head movement

**The neck cradle blocks the centre of the current chest camera in all 117 poses.**
For the expressive study, try the OAK-D Lite low between the front drive supports on a fixed bracket.
The suggested position clears the sampled rays in the open frame. The gaze sequence is scripted.
The camera stays with the chassis when the head turns.

| MuJoCo geometry check | Repacked layout | Proposed camera only |
|---|---:|---:|
| Camera box centre, chassis X/Y/Z in mm | 201.6 / 0 / 56.8 | 366 / 0 / −95 |
| Forward optical test origin, mm | 217 / 0 / 56.8 | 382 / 0 / −95 |
| Neutral frame rays blocked | 1,972 of 2,700 (73.0%) | 0 of 2,700 |
| Fraction blocked over sampled poses | 69.8–76.3% | 0% |
| Central ray at neutral | Neck cradle at 50.9 mm | Clear of the robot |
| Nearest opaque part to camera housing | Rib at 3.60 mm | ToF support arm at 22.13 mm |

The 61 g camera case measures 30 × 96 × 28 mm in the model. The proposed lens sits 225 mm above the floor at
neutral. Its upper frame edge reaches about 1.24 m high at 2 m ahead. A point at 1.7 m height enters the frame
about 2.9 m away. Check the actual viewing distance and tilt on a mock-up. Both simulated downward rangefinders
read 318.3 mm at neutral in both placements.

Run `python validation60/visibility.py` from the build directory with MuJoCo 3.10.0 and NumPy. The script uses
an in-memory copy of [the repacked model](layout.py). With legs at neutral, it tests neck pitch from −10° to
+14° every 2° and yaw from −23° to +23° every 5.75°. For each pose it casts a 60 × 45 grid plus the optical
axis through a 4:3 frame at the XML camera's 54° vertical field of view. The original camera point lies 0.6 mm
inside its box, so the baseline rays begin 1 mm forward of that point. The floor, camera case, old USB cable,
transparent collision proxies and translucent covers are excluded from the sightline check. Even the opaque
neck cradle alone blocks 692 neutral rays. The separate housing proximity check searches within 40 mm.

## Sightlines during simulated movement

We sampled the four nominal [expressive simulations](expression.py) at 20 Hz from start through stop. The
`follow` script requests 0.055 m/s forward, 0.12 rad/s left and 33 mm sway. Both camera positions were checked
against the same 15.5 kg trajectories. The script transfers the simulated base pose and joint angles to each
optical model by joint name. It omits the visual skin and the invisible jaw and eyelid inertia proxies.

| Movement | Poses | Existing frame blocked | Proposed frame blocked |
|---|---:|---:|---:|
| Notice | 161 | 70.4–74.7% | 0% |
| Amble | 233 | 73.0–75.1% | 0% |
| Follow | 233 | 72.6–74.2% | 0% |
| Purposeful | 229 | 73.0–75.0% | 0% |

The neck cradle blocked the existing centre ray in every pose. All 2,311,200 sampled image rays and 856 centre
rays cleared the robot at the proposed position. No moving leg was the first obstacle in either view.
Neither housing touched another opaque part. Minimum gaps stayed at 3.60 mm and 22.13 mm respectively.
For boxes aligned with the chassis, the check uses exact local box distances because the general MuJoCo
distance query sometimes reported zero after the whole assembly turned. No claim covers the intervals between
samples, the finished skin or unmodelled parts.

This proposal has no effect on the reported motion trials. Before moving the camera, design the mount, impact
guard and USB routing, check both stereo lenses through the full leg and head sweeps with the final shell,
and retest mass distribution, balance and sensor alignment. The test measures geometry only. It establishes
neither tracking performance nor personnel detection.
