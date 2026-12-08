_Written in a session scratch directory on 2026-12-07/08 and moved here on 2026-12-08. File paths that point to files kept in this folder were rewritten to their repository paths (see README.md, "Where the files came from"). Paths that were not rewritten point into that scratch directory: the files or folders they name were not kept, or were split up (README.md lists what was left out). Remarks in square brackets that begin "Move note" were added at the move._

# Validation of the two added-mass implementations, and why B was chosen

Three sources, joined here without changes to their numbers:

1. **Reconciliation** (the step that compared both implementations and chose B; its scripts and outputs are in `validation/reconcile/`).
2. **Implementation A's build report** (`added_mass_lagged.py`; checks in `validation/implA/`, outputs in `validation/implA/out/`). The build agent was not allowed to write a REPORT.md, so its approach, validation table and caveats are copied from its structured result.
3. **Implementation B's build report** (`added_mass_exact.py`; checks in `validation/implB/`, outputs in `validation/implB/out/`), the same way.

In the two build reports, `out/...` means that implementation's `validation/impl*/out/` folder.
Hashes quoted below (for example sha256 9280a3c7… of the frozen implementation B) are of the scratch files; the copies in this folder differ from them by the path edits and ruff formatting listed in README.md.

## 1. Reconciliation

SUMMARY

Chosen module: docs/investigations/swimmer_hold_2026_12/full_am.py. It wraps implementation B (the stateless projected solve), frozen unchanged as /tmp/claude-0/s/614504503704/scratchpad/marine_nb/hold_full/_amB_frozen.py, sha256 9280a3c7…. [Move note: that scratch file, byte-identical to implB/amB.py, is kept as docs/investigations/swimmer_hold_2026_12/added_mass_exact.py, whose sha256 differs by the move's MODEL_PATH edit and ruff formatting.] It exposes make(delta, fins, gains, added_mass), step(m, d, ctx), step_n and new_data. With added_mass=False it gives today's model exactly: straight run 2.4061339838992946 m, the same as validation.json.

Why B:
- A and B agree closely on strokes: 0.2-4 mm of CoM over 40 s.
- B is correct from the first step. A's lag gives an isotropic +2932 kg on the first step.
- B keeps no state. A needs reset() after qvel is set by hand.
- B leaves d.subtree_com at the dry centre of mass, so jh.py's metrics and the controllers' features need no change. A's subtree_com includes 2936 kg of water.
- Both cost the same.

Cost: one 120 s episode with the published stroke takes 9.69 s best and 9.73 s median, against 7.13 s for today's model (+36%) and 9.74 s for A. Source: docs/investigations/swimmer_hold_2026_12/validation/reconcile/out/r6_timing.json.

My re-runs (all in docs/investigations/swimmer_hold_2026_12/validation/reconcile/out/):
- S2 push, settled 0.1-0.2 s: A and B both give surge +641.5, sway +1842, heave +2877 kg. Rotation ratios are 1.22, 0.90 and 0.73 (targets 1.23, 0.91, 0.73).
- S4 at 0.5 ms: straight 2.1969 (A) and 2.1970 m (B), -8.2%. Turns ±13.40°. Vertical excursion 0.097 to 0.050 m. With scaled gains the turns are ±15.17°.
- 120 s stability at 4 ms: all runs finite with no warnings.

Welded lift under the complete model (S7 fins, scaled gains, A and B within 1 N):
- No pattern reaches 139 N (δ = 0.5%). The best is flap 1 plus flap bias, at +40.5 N (0.15%). Today's model gives 234-685 N for the lift patterns.
- With shipped gains, the flap-bias patterns push down: -41 to -71 N.
- On the free body at δ = 0, no pattern rises in 10 s (-0.01 to -0.50 m).
- Thrust survives: 449 N against 456 N today.
- The double-frequency feather couple survives: +166 N m. The feather-bias couple disappears: -3.6 against +142.5 N m.
- Expect holding in place at δ = 0.5% to fail.

Problems for the hold study:
1. Not trustworthy at 4 ms under violent chatter (A8 random ±1 every 0.1 s). Both implementations show it, and it converges as the step shrinks.
   - Seed 3, compared with 0.5 ms: 2.04 m at 4 ms, 0.36 m at 2 ms, 0.045 m at 1 ms. Seeds 1-2: 0.21-0.44 m at 4 ms. Today's model: 0.06-0.12 m.
   - Turning joint limits off cuts it to 0.46 m.
   - Latched A4 is fine: 0.03-0.04 m, against 0.02-0.03 m today.
   - Recheck any controller that chatters at 1 ms (about 39 s per episode).
2. Two S4 targets are not reproduced, identically in A and B.
   - Power: +29.1% on the straight is in range, but the turns are +37.4%, above +29-34%.
   - Flap peak on the straight: 75.7%, below the 77% end of the 77-86% range.
3. Only the published stroke at 4 ms with the shipped fins, and the stroke cases in the 4 ms vs 0.5 ms comparison, are converged. Within the hold study, the static/stroke settings converge; violent chatter does not.

RECONCILE.md was not written: my instructions forbid report .md files, and the harness blocked the same write for both implementers. Its tables follow.

TABLES

A vs B, identical 40 s runs (4 ms, S7, scaled, δ 0.5%). Columns: largest |ΔCoM| / largest Δrotation / largest Δhinge; source docs/investigations/swimmer_hold_2026_12/validation/reconcile/out/r4_compare.json.
- Straight: 4.2 mm / 0.015° / 0.0005 rad. Today's model vs B: 1.53 m.
- Left turn: 3.2 mm / 0.038° / 0.0007 rad. Today vs B: 4.78 m.
- Statue: 0.2 mm / 0.0004° / 0. Today vs B: 0.47 m.
- Chatter: 0.104 m / 1.57° / 0.094 rad. At 1 ms the gap is 0.032 m.
- 120 s runs: stroke 16 mm; A4 flip 0.12 m; chatter 0.24 m.

S4 (docs/investigations/swimmer_hold_2026_12/validation/reconcile/out/r2_s4.out). Columns: today / A / B.
- 4 ms straight (m): 2.4061 / 2.2106 / 2.2118.
- 4 ms turn: 20.53 / 13.435 / 13.415°.
- 4 ms turn, scaled gains: — / 15.21 / 15.18°.
- 0.5 ms flap peak, straight and turn: 54.9% and 57.8% / 75.7% and 80.3% / 75.7% and 80.3%.

Probe, scaled gains (docs/investigations/swimmer_hold_2026_12/validation/reconcile/out/r5_probe_all.json). Columns: today / proxy / complete (B).
- A4 flap a=+S: Fz 685 / -0.1 / +5.5 N.
- Flap 0.8 + flap bias: Fz 271 / 1.7 / 7.3 N.
- Flap 1 + flap bias: Fz 278 / 4.9 / 40.5 N.
- Flap 1 + flap bias + feather bias: Fz 258 / 4.9 / 35.3 N.
- Stroke a=0.8: Fx 456 / 462 / 449 N.
- Today's model and the proxy with shipped gains reproduce am_probe.out exactly.

Other caveats:
- Lamb coefficients are upper-end values for independent ellipsoids.
- Shipped gains overshoot under the complete model (flap ±0.90 rad against 0.76 commanded). Use scaled gains.

## 2. Implementation A (real water mass plus lagged correction)

Module: `docs/investigations/swimmer_hold_2026_12/added_mass_lagged.py`

Cost: 318 µs per 4 ms step; stable at 4 ms: True.

### Approach

The module is "real water mass plus a lagged anisotropic correction", the scheme in KNOWN_ISSUES and review S4's first implementation. It reproduces that implementation's S4 numbers to every printed digit, and every requested check passes or has its gap explained.

Engine convention (read from engine_passive.c, MuJoCo 3.10): for each hydro geom, MuJoCo applies force (m_A∘v)×ω and torque (m_A∘v)×v + (I_A∘ω)×ω at the geom centre, in the geom frame. Here m_A = coef·ρ·geom_fluid[6:9], I_A = coef·ρ·geom_fluid[9:12], and (ω, v) is the geom-frame twist from mj_objectVelocity(flg_local=1). It passes local_accels = NULL, so -m_A∘dv/dt and -I_A∘dω/dt are missing.

What make() changes:
- Water mass: each of the 36 hydro geoms (mantle, head, fins and arms) gets a real point mass m_iso = max(m_A) at its centre. That is 2936 kg in total: mantle 1212 kg, each fin 396 kg.
- Water inertia: each geom also gets its geom-aligned I_A about its centre as real rotational inertia. Both are merged into the body inertial (parallel-axis theorem, diagonalised). body_sameframe is cleared, because mj_setConst does not refresh it, then mj_setConst runs.
- Net weight: every gravity-compensated body gets gravcomp = 1 - delta·M_dry,b/M_b, so each body's net weight is delta × its dry weight. delta = 0 is exactly weightless.
- Centre of mass: only the mantle's moves (12.8 mm forward, 0.12 mm up in its own frame). step() adds a couple that puts the mantle's net weight back at its dry centre of mass; the couple is zero when delta = 0. Metrics use the dry centre of mass (amA.dry_com).
- Gains: "scaled" sets the flap actuators to kp 26800, kv 1133 and the pitch (feather) actuators to kp 5560, kv 262, chosen by joint name.
- No joint armature is used.

What step() does: mj_step1, then an explicit wrench at each geom centre through xfrc_applied, then mj_step2. The caller's own xfrc_applied is restored afterwards. The wrench is force (m_iso - m_A)∘a_lag + m_iso(ω×v) and torque ω×(I_A∘ω), where a_lag is the backward difference of the geom-frame velocity over the previous step. Added to the real-mass inertia and MuJoCo's own velocity terms, this gives the full Kirchhoff force.
- Only (m_iso - m_A)∘dv/dt is lagged, by one step. That matrix is positive semi-definite and smaller than the implicit m_iso, so the lag contracts.
- The rotational part has no lag.
- The velocity terms are unchanged by the added mass: qfrc_fluid differs from today's model by at most 1.1e-15 (relative) at 40 random states.

API: make(delta, fins, gains, added_mass, timestep=None) -> (m, ctx); step(m, d, ctx); describe(ctx) (per-geom m_A, I_A and m_iso, per-body water mass and centre-of-mass shift, totals); reset(ctx); dry_com(d, ctx).

Main results, shipped fins and gains unless stated:
- Item 1: added_mass=False matches today's model bit for bit (qpos and centre-of-mass traces on all five validator trials, at 4 ms and 0.5 ms; metrics equal validation.json exactly).
- Item 3 (S4 at 0.5 ms): straight 2.197 m, turns ±13.40°, vertical excursion 0.097 to 0.050 m. With scaled gains, turns are ±15.18°.
- Item 4 (ideal flow): today's model drifts -0.220 m; the complete model swims +0.579 m.
- Item 5: 120 s at 4 ms is stable for the stroke and three chattering actions.
- Item 6: torque about the dry centre of mass is about 1e-12 N m at a held 10° roll.

New finding: with S7 fins and the complete model, the open-loop turns are only ±9.9° with scaled gains and ±10.5° with shipped gains. That is far below the validator's 15° check, and scaling the gains does not restore it as it does for the shipped fins.

Scripts are v0-v9*.py in the implA folder, with outputs in implA/out/*.out and *.json; run_all.sh re-runs everything with the final module.

### Validation table

| # | Check | Target | Measured | Pass |
|---|---|---|---|---|
| 1 | 1. added_mass=False reproduces today's model (validator trials locked/straight/left/right/fluid_off, 4 ms and 0.5 ms) | bit-for-bit | All model arrays are identical. qpos and centre-of-mass traces are bitwise equal on all 5 trials at both timesteps, and the metrics equal validation.json exactly (docs/investigations/swimmer_hold_2026_12/validation/implA/out/v1_bitwise.out, docs/investigations/swimmer_hold_2026_12/validation/implA/out/v0_checks.out). | yes |
| 2 | 1b. Velocity-only terms unchanged by the real water mass | qfrc_fluid identical | Largest relative difference 1.1e-15 over 40 random states, shipped and S7 fins (docs/investigations/swimmer_hold_2026_12/validation/implA/out/v0_checks.out). | yes |
| 3 | 2a. Whole animal pushed from rest, joints locked, effective added mass and inertia about the dry centre of mass. Settled over 0.1-0.2 s of the push, minus the dry model's drag baseline. | surge +642, sway +1844, heave +2880 kg; roll 1.23x, pitch 0.91x, yaw 0.73x dry inertia | Surge +641, sway +1842, heave +2877 kg; roll 1.221x, pitch 0.903x, yaw 0.730x. All within 0.5% of the Lamb sum (642.3/1843.8/2879.6 kg; 1461.7/6677.8/5514.4 kg m^2), at both 4 ms and 0.5 ms (docs/investigations/swimmer_hold_2026_12/validation/implA/out/v2_push.out). | yes |
| 4 | 2b. Same push, measured over the whole 0.2 s from rest | as 2a | At 4 ms surge reads +691 kg (+7.5%) and yaw +0.9%; the others are within 0.4%. At 0.5 ms surge reads +650 kg (+1.2%). The excess is the start-up transient of the one-step lag (docs/investigations/swimmer_hold_2026_12/validation/implA/out/v2_push.out). | yes |
| 5 | 2c. Fin hinge effective inertia (root held, servos off, drag off) | flap 23.6 + 98.0 kg m^2; pitch 4.44 + 10.1 kg m^2 | Flap 23.60 -> 121.63 (+98.03); pitch 4.44 -> 14.53 (+10.09), at 4 ms and 0.5 ms (docs/investigations/swimmer_hold_2026_12/validation/implA/out/v2b_hinge.out). | yes |
| 6 | 3a. S4 straight trial at 0.5 ms | about 2.21 m (-8%) | 2.197 m, -8.2% against today's 2.393 at 0.5 ms. At 4 ms: 2.211 m against 2.406 (docs/investigations/swimmer_hold_2026_12/validation/implA/out/v3_shipped_half.out, docs/investigations/swimmer_hold_2026_12/validation/implA/out/v3_s7_and_4ms.out). | yes |
| 7 | 3b. S4 turns at 0.5 ms | +-13.3-13.4 deg | +-13.40 deg (4 ms: +-13.44) | yes |
| 8 | 3c. S4 vertical excursion | halves | 0.097 -> 0.050 m | yes |
| 9 | 3d. S4 actuator power | +29-34% | Straight: +29.1% (last 4 s), +31.7% (12 s mean). Turns: +37.4% / +40.0%, above the range. The review does not say which trial or window its range uses. | no |
| 10 | 3e. S4 flap peaks | 77-86% of 1800 N m | 75.7% (straight) and 80.3% (turn) at 0.5 ms; 76.5% and 81.0% at 4 ms; no saturation. The review's own projected-solve output at 0.5 ms gives 76-81%; its 86% is that solve at 4 ms. | no |
| 11 | 3f. S4 with scaled gains (flap kp 26800 kv 1133, pitch kp 5560 kv 262) | turns 15.0-15.2 deg | +-15.18 deg at 0.5 ms, +-15.21 deg at 4 ms; straight 2.018 / 2.025 m | yes |
| 12 | 4. S3 ideal flow (drag and lift coefficients 0, viscosity 0), 12 s straight | today's model -0.22 m, complete +0.58 m | Today's model -0.220 m (0.5 ms), -0.191 m (4 ms). Complete +0.579 m (0.5 ms), +0.584 m (4 ms) (docs/investigations/swimmer_hold_2026_12/validation/implA/out/v4_ideal.out). | yes |
| 13 | 4b. S3 fin force budget, 8-12 s means, 4 ms, along fixed world x | velocity-only +98 N of 288 N; complete about 0; turn +72 of 184 N m | +98.1 N of 288.1 N; complete +2.3 N. Turn yaw: velocity-only +69.9 of 180.5 N m (3% low); complete -7.5 N m (docs/investigations/swimmer_hold_2026_12/validation/implA/out/v8_budget.out). | yes |
| 14 | 5a. 120 s at 4 ms, S7 fins, scaled gains, delta 0 and 0.5%: published stroke, A4 sign flip every 0.1 s, A4 random signs, A8 random signs with biases | stable | All 8 runs finite with 0 MuJoCo warnings. Peak \|qvel\| 2.4 (stroke) to 6.6 (chatter). Fins reach the +-60 deg limit under random chatter (docs/investigations/swimmer_hold_2026_12/validation/implA/out/v5_stability.out). | yes |
| 15 | 5b. 4 ms vs 0.5 ms on the straight and turn trials, S7 fins, scaled gains, complete model | within a few percent | Straight 2.115 / 2.114 m; turn 9.90 / 9.93 deg; power 1468 / 1480 W; flap peak 991 / 953 N m (+4%). Shipped fins: 2.211 / 2.197 m, 13.44 / 13.40 deg. | yes |
| 16 | 5c. 12 s chatter, largest \|COM(4 ms) - COM(0.5 ms)\| | timestep error not worse than today's model | Complete: 1.9 / 17 / 36 / 44 mm. Today's model: 1.8 / 28 / 43 / 61 mm (stroke / A4 flip / A4 random / A8 random) (docs/investigations/swimmer_hold_2026_12/validation/implA/out/v5b_chatter_compare.out). | yes |
| 17 | 6. Neutral stability: delta 0.5% on every body, held 10 deg roll (also pitch and yaw) | about zero torque about the animal's centre of mass | Net force -139.41 N (= 0.005 M_dry g). Torque about the dry centre of mass is at most 8e-12 N m. About the root (mantle origin) it is 36.75 N m nose-up, independent of roll (139.4 N x 0.264 m lever). Without the module's couple: 1.05 N m (docs/investigations/swimmer_hold_2026_12/validation/implA/out/v6_roll.out). | yes |
| 18 | Extra: Kirchhoff invariants in ideal fluid (no gravity, damping or servos), 10 s free motion | energy including fluid, and impulse, conserved | Complete: energy to 2.3% (4 ms) and 0.24% (0.5 ms); impulse to 0.77% and 0.078%. Today's model: energy 67-91%, impulse about 100% (docs/investigations/swimmer_hold_2026_12/validation/implA/out/v7_invariants.out). | yes |

### Caveats

- REPORT.md was not written: the harness blocked the write. The table and notes are in this result instead.
- Per-step cost on this shared 4-core machine at 4 ms (docs/investigations/swimmer_hold_2026_12/validation/implA/out/v9_timing.out): today's model with mj_step 241 us; complete model 318 us at delta 0 (+32%) and 330 us at delta 0.5% (+37%). A 120 s episode takes about 9.5-9.9 s instead of 7.2 s.
- Gap, power: the review's +29-34% holds only on the straight trial (+29.1% last 4 s, +31.7% 12 s mean). The turns come out at +37-40%. Power here is the mean of actuator_force . actuator_velocity; the review does not say which trial or window it used.
- Gap, flap peaks: 75.7-80.3% of 1800 N m at 0.5 ms (76.5-81.0% at 4 ms), against the review's 77-86%. The review's own projected-solve output at 0.5 ms (exp/swim-added-mass-verify/v3b_converge.out) gives 76-81%; its 86% is that solve at 4 ms.
- Push from rest at 4 ms: over the whole 0.2 s push, surge reads 7.5% high. The lagged explicit term catches up over a few steps (contraction factor about 0.4); once settled it is within 0.5%. At 0.5 ms the whole push reads +1.2%.
- S3 fin budget: 'complete averages near zero' holds when projected on a fixed world axis (+2.3 N). Projected on the pitching mantle heading it averages -23 N, because the large heave impulse correlates with the body's pitch rate. Turn yaw: +69.9 of 180.5 N m, against the review's +72 of 184.
- Water mass is m_iso = max(m_A) per geom (2936 kg in total, matching S5's isotropic figure). Lamb coefficients are summed over independent ellipsoids with no shielding or overlap correction (S2 calls these upper-end values). All 36 hydro geoms are included, arms too, not only the fins.
- The fin bodies' new inertias (thin-plate I_A 21.4/10.1/0.11 kg m^2) fail MuJoCo's compile-time triangle check. They are set after compiling; the dynamics only need positive principal moments.
- The mantle's centre of mass moves 12.8 mm forward. step() adds a couple so the net weight acts at the dry centre of mass. The centre of mass including water (x = -0.198 vs dry -0.264 m) is not the animal's centre of mass: about it, a 10 deg roll gives 9.2 N m. Metrics must use amA.dry_com, not subtree_com.
- step() adds the correction to xfrc_applied only during the step and restores the caller's values. A separate mj_forward gives correct positions and velocities, but its qacc (and any acceleration sensor) leaves out the acceleration term. The lag resets itself when d.time jumps; after setting qvel by hand mid-episode, call amA.reset(ctx). Do not change m.opt.density after make(): the water mass would stay (the validator's fluid_off trial needs added_mass=False or a rebuilt model).
- Under random chatter the explicit force peaks at about 21 kN. Mostly this is the m_iso(w x v) term cancelling the real water mass's centripetal force on fast-moving fins; only 11 of the 133 steps above 3 kN had a joint limit active. The runs stay stable, and the 4 ms vs 0.5 ms error is smaller than in today's model.
- Finding with the primary S7 fins and the complete model: straight 2.115 m and turns +-9.90 deg with scaled gains (1468 W); turns +-10.51 deg with shipped gains (2.431 m). The S7 velocity-only model turns +-19.27 deg. So the validator's 15 deg turn check fails badly with S7 fins whichever gains are used (docs/investigations/swimmer_hold_2026_12/validation/implA/out/v3_s7_and_4ms.out, docs/investigations/swimmer_hold_2026_12/validation/implA/out/v3_s7_shipped_gains.out).
- Not measured: any hold controller (study A or B) on the complete model, the latched action variants, FinHeadingEnv, and the hold limit on delta. Nothing was dropped for compute; everything ran within budget on at most 2 workers.
- This is not a fully independent reimplementation: the design follows the review's first implementation (exp/swim-added-mass/am_lib.py), which I read. It reproduces that implementation's S4 numbers to every printed digit (2.211/2.197 m, 13.44/13.40 deg, 15.21/15.18 deg, 3253 W, flap peaks 1377/1363 N m). Independent cross-checks are the hinge probe, the 6x6 push, the Kirchhoff invariants, the ideal-flow and fin-budget numbers, and the projected-solve results quoted from the review's verify folder.

Report path given by the build agent: NOT WRITTEN: the harness blocked writing REPORT.md ("Subagents should return findings as text"). Its content (method, validation table, gaps, assumptions) is in this structured result. Intended path: /tmp/claude-0/s/614504503704/scratchpad/marine_nb/hold_full/implA/REPORT.md

## 3. Implementation B (exact projected solve)

Module: `docs/investigations/swimmer_hold_2026_12/added_mass_exact.py`

Cost: 315 µs per 4 ms step; stable at 4 ms: True.

### Approach

The module is docs/investigations/swimmer_hold_2026_12/added_mass_exact.py. It exposes make(delta, fins, gains, added_mass, timestep=None, refresh_every=1, variant="full"), step(m, d, ctx) and describe(ctx, m). I wrote it from engine_passive.c without reading or using implementation A's code. The repository is untouched (git status is clean).

WHICH GEOMS AND FRAMES (from engine_passive.c, MuJoCo 3.10.0):
- Bodies with mass below mjMINVAL are skipped.
- A body uses the ellipsoid model if any of its geoms has geom_fluid[0] > 0. Each of its geoms with geom_fluid[0] != 0 then gets forces scaled by geom_fluid[0].
- Velocity is mj_objectVelocity(geom, local): the geom centre, in geom axes.
- mj_addedMassForces orders 6-vectors [rot; lin] and multiplies virtual_inertia (geom_fluid[9:12]) and virtual_mass (geom_fluid[6:9]) by the density.
- Here all 36 hydro geoms on 35 bodies take part, so Lambda_g = rho * diag(geom_fluid[9:12], geom_fluid[6:9]). The fin is 8.98, 5.63 and 395.7 kg.

THE EQUATION:
- Lamb's acceleration term, which MuJoCo leaves out (local_accels = NULL), is -Lambda_g * d/dt(nu_g). Here d/dt is the derivative of the body-frame COMPONENTS of the geom velocity nu_g = J_g qvel.
- d/dt nu_g = J_g qacc + X_g (sum of cdof_dot_j qvel_j over the ancestor dofs). I checked this against central differences: error 3.6e-9; using J qacc alone misses by 15.4, on values up to 90.
- So the complete model is (M + A) qacc = f_MuJoCo - c_A, with A = sum J_g^T Lambda_g J_g and c_A = sum J_g^T Lambda_g X_g (cdof_dot qvel)_g.
- f_MuJoCo is MuJoCo's own total force, including its velocity-only added-mass terms, left as it is.
- J_g equals mj_jacGeom rotated into geom axes, to 1.8e-12.

HOW IT IS APPLIED:
- A has exactly the branch sparsity of MuJoCo's mass matrix (no entry outside it).
- Each step: mj_step1, add A into d.M and d.qM, then mj_factorM. In 3.10, mj_factorM, mj_fullM and the integrators read the CSR array d.M, not d.qM (I tested this).
- -c_A goes into qfrc_applied for that step only; the caller's value is restored afterwards. Then mj_step2.
- Everything downstream uses M + A: the explicit acceleration, the Newton constraint solver, and implicitfast's (M + A - h D) dv/h = f - c_A, where D is MuJoCo's own qDeriv.
- The realised one-step acceleration matches the dense solve of that equation to 7e-14 for implicitfast and 6e-14 for Euler (M + A + h B), on accelerations of 37-43.
- No joint armature, no real mass and no state between steps. The per-step path works on each geom's ancestor dofs only and scatters into the sparse arrays through a precomputed scipy matrix. It agrees with the dense reference to 3e-12 on matrix entries up to 6.6e3, and on the trials to about 1e-15 relative.

make() settings:
- gravcomp = 1 - delta on every gravity-compensated body. The net weight is exactly delta * 2842.127 kg * g, whatever the added mass (139.406 N at 0.5%).
- fins="S7" writes [0.5, 0.25, 0.5, 1, 0] into geom_fluid[1:6] of both blades. geom_fluid[6:12] depends only on shape, so this equals a recompiled model.
- gains="scaled" sets left/right_flap_target to kp 26800, kv 1133 and left/right_pitch_target (the feather joints) to kp 5560, kv 262.
- added_mass=False calls mj_step directly.

MAIN FINDING: the task's literal formula is not the complete model. Solving (M + A) qacc = f without c_A (variant="aonly") leaves out the velocity-product half of Lamb's d/dt nu. Without it:
- ideal-flow kinetic energy 1/2 v^T (M+A) v grows 16% in 2 s, against 5e-5 with c_A;
- turns are +-17.90 deg instead of 13.40;
- the straight trial is 2.245 m;
- the ideal-flow swim is 0.81 m instead of 0.58 m.
Only with c_A do the review's S3 and S4 numbers come out. A qfrc_applied version of the suggested recipe must include c_A too. Its "no hD" form, qacc_true = (M + A)^-1 M qacc0, gives turns of 12.65 deg at 4 ms (-5.7%), with power +4% and flap peaks +6%. With the previous step's qDeriv it matches the injection: 2.19709 vs 2.19705 m and 13.4016 vs 13.4016 deg at 0.5 ms.

REFRESH: rebuild A every physics step. Rebuilding once per 0.1 s decision shortens the straight trial by 15.4%, because the fin turns up to 0.24 rad in 0.1 s. Every 5 steps costs -2.4%; every 2 steps costs -0.6%. The stale matrix causes the error, not the stale c_A.

ALSO MEASURED: with the primary S7 fins and scaled gains, the complete model turns only +-9.93 deg (straight 2.115 m at 0.5 ms), against 19.3 deg in today's model.

The task asked for a REPORT.md; it was not written (see caveats). Measured numbers are in docs/investigations/swimmer_hold_2026_12/validation/implB/out/summary.json and the out/*.json and *.out files named in each row. Scripts are docs/investigations/swimmer_hold_2026_12/validation/implB/t0_check.py, docs/investigations/swimmer_hold_2026_12/validation/implB/t0b_bias_energy.py, docs/investigations/swimmer_hold_2026_12/validation/implB/t1_bitexact.py, docs/investigations/swimmer_hold_2026_12/validation/implB/t2_push.py, docs/investigations/swimmer_hold_2026_12/validation/implB/t3_trials.py, docs/investigations/swimmer_hold_2026_12/validation/implB/t5_long.py, docs/investigations/swimmer_hold_2026_12/validation/implB/t6_neutral.py, docs/investigations/swimmer_hold_2026_12/validation/implB/t7_timing.py, docs/investigations/swimmer_hold_2026_12/validation/implB/t8_applied_crosscheck.py, docs/investigations/swimmer_hold_2026_12/validation/implB/t10_compact_equiv.py and docs/investigations/swimmer_hold_2026_12/validation/implB/t11_summary.py, all in the implB folder.

### Validation table

| # | Check | Target | Measured | Pass |
|---|---|---|---|---|
| 1 | 1. added_mass=False reproduces today's model bit for bit (validator trials) | bit for bit | The qpos and CoM traces are bitwise equal to sample_swimmer, and every metric equals run_validation, for locked, straight, left and right at timestep_factor 1 and 0.125. The validator passes at both. The fluid_off trial was not compared separately, but it is the same mj_step call. (docs/investigations/swimmer_hold_2026_12/validation/implB/out/t1_bitexact.json) | yes |
| 2 | 2a. S2: rigid added mass/inertia at the whole-animal CoM, mantle axes (independent ellipsoids) | surge +642, sway +1844, heave +2880 kg; roll 1.23x, pitch 0.91x, yaw 0.73x dry | Surge 642.3, sway 1843.8, heave 2879.6 kg (dry 2842.1). Roll 1.227x, pitch 0.905x, yaw 0.732x (dry 1191, 7377, 7532 kg m^2). Off-diagonal couplings: sway-yaw -662, heave-pitch -386. (docs/investigations/swimmer_hold_2026_12/validation/implB/out/t2_push.json) | yes |
| 3 | 2b. Push from rest: 10 N or 10 N m on each mantle axis, one 4 ms step, rigid animal (hinges removed through make(spec_edit)) | dry 2842 kg (S1); complete = dry + S2 | Dry: 2842.1 kg on all three axes. Complete: surge 3484.5 kg (2842 + 642) and roll 2653 kg m^2 (1191 + 1462). Sway 4652, heave 5711, pitch 14029 and yaw 12952 are below dry + diagonal (4686, 5722, 14055, 13046) only by the couplings in the added 6x6, and match 1/compliance to within 0.1. (docs/investigations/swimmer_hold_2026_12/validation/implB/out/t2_push.out) | yes |
| 4 | 3a. S4 straight trial, 0.5 ms, shipped fins and gains | about 2.21 m (-8%) | 2.197 m against today's model at 2.393 m: -8.2%. At 4 ms: 2.212 m against 2.406 m, -8.1%. (docs/investigations/swimmer_hold_2026_12/validation/implB/out/t3_am_sh_sh_0p5.json, docs/investigations/swimmer_hold_2026_12/validation/implB/out/t3_base_sh_0p5.json) | yes |
| 5 | 3b. S4 turns, 0.5 ms | +-13.3-13.4 deg (today's model about 20.5; the validator's 15 deg check fails) | +-13.40 deg against today's +-20.51 deg. The 15 deg check fails, as S4 says. | yes |
| 6 | 3c. S4 turns with scaled gains, 0.5 ms | 15.0-15.2 deg | +-15.17 deg (straight 2.019 m). (docs/investigations/swimmer_hold_2026_12/validation/implB/out/t3_am_sh_sc_0p5.json) | yes |
| 7 | 3d. Vertical excursion | halves | x0.52 straight (0.097 to 0.050 m) and x0.56 in the turns. | yes |
| 8 | 3e. Actuator power, mean of sum(actuator_force * actuator_velocity) | +29-34% | Straight +31.7% (12 s mean; +29.1% over the last 2 s), inside the range. Turns +40.1% (+37.4% over the last 2 s), above it. I do not know the review's power definition; positive-only power gives the same numbers to 0.3%. | no |
| 9 | 3f. Flap peak torque | 77-86% of 1800 N m | 75.7% straight and 80.3% in the turns; nothing saturates. The straight peak is 1.3 points below the range; the turns are inside it. At 4 ms: 76.4% and 81.0%. | no |
| 10 | 3g. Integrator cross-check: Euler at 0.25 ms against implicitfast at 0.5 ms | agree | Straight -0.12%, turn -0.07% (shipped gains); -0.08% and -0.07% (scaled gains). (docs/investigations/swimmer_hold_2026_12/validation/implB/out/t3_am_sh_sh_eul0p25.json) | yes |
| 11 | 3h. Realised one-step acceleration against the dense complete-model solve | (M + A - hD) a = f - c_A (implicitfast); (M + A + hB) a = f - c_A (Euler) | Error 7e-14 (implicitfast) and 6e-14 (Euler) on accelerations of 37-43; the caller's qfrc_applied is restored. Explicit (M+A)^-1 f differs from the implicit realisation by 0.15 on a largest acceleration of 1.2 at 4 ms; this is MuJoCo's own implicit damping, which converges away. (docs/investigations/swimmer_hold_2026_12/validation/implB/out/t0b_bias_energy_final.out, docs/investigations/swimmer_hold_2026_12/validation/implB/out/t0_check.out) | yes |
| 12 | 4. S3 ideal flow (drag, lift and viscosity off), 12 s straight stroke | today's model drifts 0.22 m backward; complete swims about 0.58 m forward | At 0.5 ms: today's model -0.220 m, complete +0.582 m. At 4 ms: -0.191 m and +0.606 m. Without c_A: +0.812 m. (out/t3_ideal_*.json) | yes |
| 13 | 5a. 120 s at 4 ms, S7 fins, scaled gains: published stroke and chattering actions | stable | All 16 runs are finite with no MuJoCo warnings: stroke, A4 all-amplitude sign flip every 0.1 s, A8 random +-1 every 0.1 s, and bang-bang ctrl +-(1,-1,1,-1) every 0.1 s, at delta 0 and 0.5%, plus 1 ms and refresh-25 variants. Fin joint speed stays at most 6.6 rad/s and mantle rotation at most 1.24 rad/s. Joint limits were active in 1.6% of steps in the A8 run, without trouble. (out/t5_*.json) | yes |
| 14 | 5b. 4 ms against 0.5 ms on the straight and turn trials | within a few percent | S7 fins, scaled gains: +0.10% straight, -0.31% turn. Shipped fins and gains: +0.67% and +0.10%. Shipped fins, scaled gains: +0.37% and +0.05%. | yes |
| 15 | 5c. 120 s at delta 0.5%: 4 ms against 1 ms | consistent | CoM displacement (forward, vertical): published stroke (26.10, -13.06) against (26.13, -12.98) m; A4 flip (8.86, -13.32) against (9.02, -13.13); bang (4.44, -19.09) against (4.25, -19.22). Mean power is 12.5% (A4 flip) and 22% (bang) lower at 4 ms: the servo transients after 0.1 s command steps are under-resolved. Today's model with the same gains shows about 10%. (out/t5_*_1ms.json, out/t5_DRY_*.json) | yes |
| 16 | 6. Neutral stability: delta = 0.5% on every body, held 10 deg roll (and 10 deg pitch) | (near) zero torque about the CoM; also report the torque about the root | Torque about the CoM is at most 7e-12 N m; the net force is 139.406 N downward. About the mantle origin the torque is 36.75 N m about the pitch axis, because the CoM sits 0.264 m behind it. Added mass adds nothing at rest. Released with fins at 0 for 10 s, roll goes from 10.0 to 8.7 deg (7.2 deg in today's model): hydrodynamic moments while sinking, not a restoring moment. (docs/investigations/swimmer_hold_2026_12/validation/implB/out/t6_neutral.json) | yes |
| 17 | Extra: independent qfrc_applied formulation, using the previous step's qDeriv | same as the mass-matrix injection | At 0.5 ms: straight 2.19709 against 2.19705 m, turn 13.4016 against 13.4016 deg. At 4 ms: +0.09% and -0.006%. Dropping hD entirely (the task's suggested form) gives a 12.65 deg turn at 4 ms (-5.7%) and 13.31 deg at 0.5 ms (-0.7%). (docs/investigations/swimmer_hold_2026_12/validation/implB/out/t8_applied_crosscheck.json) | yes |
| 18 | Extra: refresh A once per 0.1 s decision instead of every step | small error? | Shipped fins and gains at 4 ms: -15.4% straight, -0.6% turn. S7 fins, scaled gains: -13.7% and -5.5%. Every 5 steps: -2.4% (shipped) and -2.1% / -1.3% (S7). Every 2 steps: -0.6%. Not acceptable; refresh every step. (out/t3_*_r*.json) | no |
| 19 | Extra: per-step cost at 4 ms (best of 3 runs of 3000 steps) | low (30,000 steps per 120 s episode) | 315 us per step with A rebuilt every step, against 233 us for mj_step (+35%): about 9.4 s against 7.0 s per episode. Refreshing per decision costs 262 us but is inaccurate. (docs/investigations/swimmer_hold_2026_12/validation/implB/out/t7_timing.json) | yes |
| 20 | Extra: the task's literal (M + A) qacc = f, without c_A | should be the complete model | It is not. Ideal-flow energy grows 16% in 2 s (5e-5 with c_A); turns 17.90 deg, straight 2.245 m, ideal flow 0.812 m; the review's S3 and S4 numbers are reproduced only with c_A. (docs/investigations/swimmer_hold_2026_12/validation/implB/out/t0b_bias_energy.out, out/t3_aonly_*.json) | no |

### Caveats

- REPORT.md was requested but the harness refused to let me write it. The report content (approach, table, gaps, assumptions) is in this result, and the numbers are in docs/investigations/swimmer_hold_2026_12/validation/implB/out/summary.json.
- The complete model needs the velocity-product term c_A = sum_g J_g^T Lambda_g X_g (cdof_dot qvel)_g as well as A qacc. The formula in the task, (M + A) qacc = f, leaves it out and is not energy-consistent. variant='aonly' keeps that form only for comparison.
- The module adds A into d.M/d.qM and refactors after mj_step1; the qfrc_applied form was implemented only as a cross-check. After step() returns, d.qM, d.M and d.qLD hold M + A until the next mj_step1 or mj_forward. Code that reads d.qM straight after a step sees M + A.
- c_A is applied explicitly. Its velocity derivative is not in implicitfast's D, in the same way implicitfast drops MuJoCo's own Coriolis derivatives. Every 4 ms run was stable, but it is not unconditionally proven.
- Assumes still water: opt.wind must be 0 (it is in still_seawater.xml); with wind, c_A would need the relative velocity. RK4 is not supported, because it cannot be split into mj_step1 and mj_step2.
- Joint-limit constraints use M + A in the Newton solver. efc_AR and R come from the position stage with M alone, which matters only for PGS or noslip; the model uses neither.
- Added mass is MuJoCo's own: independent Lamb ellipsoids with no shielding, so the overlapping mantle/head and the self-shielding arm crown make these upper-end values (as S2 says).
- Gaps against review S4: (a) power in the turns is +40.1% (+37.4% over the last 2 s), above the review's +29-34%; the straight trial is in range at +31.7%. (b) The straight flap peak is 75.7% of 1800 N m, against 77-86%; the turns are inside at 80.3%. The review's metric definitions are unknown to me. (c) Straight is 2.197 m at 0.5 ms against about 2.21 m (-0.6%); 2.212 m at 4 ms.
- Not measured: S3's fin force budget (+98 N of 288 N) and the S3 yaw-moment budget.
- For the hold study: with the primary S7 fins and scaled gains, the complete model turns only +-9.93 deg (straight 2.115 m) at 0.5 ms, against 19.3 deg in today's model.
- Chattering at 0.1 s is a strong exploit of today's model. With S7 fins, scaled gains and delta 0.5%, today's model swims 71-77 m forward on bang-bang commands and 17-20 m on the A4 sign flip in 120 s; the complete model swims 4.3-4.4 m and 8.9-9.0 m (out/t5_DRY_*.json against out/t5_bang_*.json and out/t5_A4flip_*.json).
- Mean power on chattering actions is 10-22% lower at 4 ms than at 1 ms, in both today's model and the complete one: the servo transients are under-resolved at the training timestep. The motion agrees within about 0.2 m over 120 s.
- Measurement caveats: in 2b, the dynamic push used a rigid variant built by deleting all hinge joints and actuators through make(spec_edit=...); the articulated model's push numbers are also in docs/investigations/swimmer_hold_2026_12/validation/implB/out/t2_push.out. Most trial and long-run JSONs were produced by the dense version of step(); the final compact path was re-run on the straight and left trials at 4 ms and 0.5 ms and matches to about 1e-15 relative (docs/investigations/swimmer_hold_2026_12/validation/implB/out/t10_compact_equiv.out).
- Timing was measured on a 4-core machine shared with another agent, so the absolute microseconds carry some noise. docs/investigations/swimmer_hold_2026_12/validation/implB/out/t1_bitexact_timing.json holds superseded timings from an early dense version; use docs/investigations/swimmer_hold_2026_12/validation/implB/out/t7_timing.json.

Report path given by the build agent: NOT WRITTEN: this environment refuses report .md files from subagents. The report content is in this structured result; the numbers are in docs/investigations/swimmer_hold_2026_12/validation/implB/out/summary.json
