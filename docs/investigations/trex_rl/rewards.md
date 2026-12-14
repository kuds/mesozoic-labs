# What each T. rex step pays

The source of the effective values is `config.load_stage_config` over
`TyrannosaurusRexEnv.__init__`, then `BaseDinoEnv._stand_block` around the
entire step. The 26 stand overrides swap coefficients. They leave the
Locomote action source, height formula, fall charge and termination tests
in force. The stock command tracking term is also live on a stop.

These are **signed coefficients per control step**. Zero means inactive.
For a positive coefficient the number is the upper bound. A bounded cost
can cost up to its magnitude and earns at most zero. Drift and impact
have no explicit cap. The independent bounds need not be simultaneously
attainable. G(x,s) means exp(−(x/s)²). The position and speed units are
metres and metres per second, angular units radians unless marked otherwise.

| Component | Hold | Stop | Moving | Scale and conditions |
|---|---:|---:|---:|---|
| Alive | 1 | 1 | 0.5 | Hold/stop multiply by 0.5 + 0.5 × bilateral quality |
| Bilateral support | 0.6 | 0.6 | 0 | Weaker foot's minimum touch over five substeps, saturated at 350 N |
| Load imbalance | −0.3 | −0.3 | 0 | Absolute difference / sum, maximal if combined support ≤42 N |
| Further unsupported charge | −0.3 | 0 | 0 | Same 42 N test |
| Leg pose | 1 | 1 | 0 | Mean of 75% G(error,0.05) + 25% G(error,0.30) about settled legs |
| Sole flatness | 0.15 | 0.15 | 0 | Mean G(tilt,3°), each foot needs ≥168 N minimum touch |
| Stance width | 0.1 | 0.1 | 0 | G(planar width error,0.05), both feet ≥168 N, after width capture |
| Lateral lean | 0.25 | 0.25 | 0 | G(COM offset,0.015), both feet ≥168 N, after settle |
| Foot stagger | −0.3 | −0.3 | 0 | 1 − G(fore-aft separation,0.045), after settle |
| Pressure band | −0.3 | −0.3 | 0 | After settle, mean loss of guarded G(max excess,0.357). Whole foot [−0.6,0.4], pad [−0.65,0.65] in half-spans. Guard ramps from zero to one at 25–35% load share |
| Impact | −2 | −2 | 0 | Excess peak summed foot touch over 1.4 body weights, including reset transient |
| Airborne | −1 | −1 | 0 | Fraction of substeps with both touch readings ≤0.1 N |
| Tail pose | 0.25 | 0.25 | 0 | Mean G(home error,0.05) |
| Head clearance | 0.35 | 0.35 | 0 | Smoothstep from 0.75 to 0.90 m |
| Neck posture | 0.2 | 0.2 | 0 | Mean G(settled error,0.35) |
| Height | 0.6 | 0.6 | 0.3 | Hold G(z−0.926,0.06). Both Locomote modes ramp linearly from 0.70 to 0.926 and clip |
| Posture | −1.5 | −1.5 | −0.2 | Tilt / 1.047, clipped and squared |
| Nosedive | −1.5 | −1.5 | −0.5 | Positive part of −sin(0.012) minus forward Z, ≤0.9881 |
| Tail motion | −0.15 | −0.15 | −0.05 | Tip angular speed capped at 10 rad/s |
| Pelvic spin | −0.1 | −0.1 | 0 | Angular speed capped at 10 rad/s |
| Drift | −0.3 | −0.3 | 0 | Squared horizontal displacement / 4 from spawn or current command event |
| Excess speed | −0.3 | −0.3 | 0 | Speed above 0.10, capped at 1.0 excess |
| Energy proxy | −0.075 | −0.075 | −0.002 | Mean squared filtered residual |
| Smoothness | −2 | −2 | −0.05 | Mean squared first difference / 4 |
| Jerk | −3 | −3 | 0 | Mean squared second difference / 16 |
| Saturation | −0.5 | −0.5 | 0 | Mean linear excess in the last 0.1 of action magnitude |
| Tracking | 0 | 2.5 | 2.5 | G(planar velocity error,0.25) × G(yaw-rate error,0.15) |
| Failure | −100 | −150 | −150 | Once on unsuccessful termination, zero on timeout |
| Forward, backward, heading, lateral, idle, gait symmetry | 0 | 0 | 0 | Forward cap 8 / 2.5 / 2.5 is inert. The legacy foot-contact bonus and gate are unused by SB3 |

Width is captured on step 200, and width, lean, stagger and pressure
terms start on step 201. The resulting positive ceilings are **4.15 → 4.50**
for Hold, **6.65 → 7.00** for a Locomote stop and **3.30** throughout
moving Locomote. That is 4430, 6930 and 3300 over 1000 steps. A separate
command event resets the drift anchor and tracking dwell but keeps the
episode clock, settled width and stride history. A whole-episode stop can
outscore even excellent walking. Measure each command family separately.

Smoothness, jerk and saturation use clipped raw residuals for Hold and
Recover. Locomote uses the applied action even at zero speed. The first
sample initializes the 10 Hz filter. Subsequent samples use a blend of
0.386 at 100 Hz. The Hold gate instead counts the most saturated actuator's
fraction of raw commands at magnitude ≥0.99. See [contact probes](hold.md)
and [scalar reconciliation](logging.md). The two-step delay in jerk here
only initializes its history.

## Moving-only experiment

The 1.12 s trailing window smooths a 1.04 s stride. A zero command is
scored instantly. At a straight 1.05 m/s request, closing the first tenth
of the error gives less than 0.000002 extra tracking reward. The
[reference rollouts](movement.md) also found an initiation deficit against
zero action. A velocity-only score cannot tell a loaded step from a skid.

The T. rex option `locomote.env.tracking_progress_fraction` defaults to
zero. With fraction f, a moving step earns

```text
2.5 × [(1−f) × Gaussian + f × max(0, 1 − e / c) × G(yaw error, 0.30)]
```

Here e is the norm of the windowed **vector** velocity error and c the
window's mean emitted forward request, including turn slowdown. A
stationary, backward or purely lateral motion earns no added progress
credit. Twice the requested speed also earns none. The broader yaw scale
is the capped turn rate on this task. The trial assigns a quarter of the
existing budget to this component. At top speed a tenth of the request
then earns about 0.0625 more than rest, enough in principle to cover the
observed early gap of about 0.04 per step. The actual scripted start spends
part of this interval settling. This fraction is an experimental choice.

The mix has the same 2.5 ceiling and the exact stop formula, including
the first braking step. It leaves tracking metrics, the gait clause and
the 5% flight cap unchanged. It gives no protection against a skid at the
right velocity. The gate rejects absent alternation and excessive flight,
but skidding between alternating lifts remains a risk. Compare policies
under the stock reward and inspect slip directly before any adoption.
