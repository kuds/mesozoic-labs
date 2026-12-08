_Written in a session scratch directory on 2026-12-07/08 and moved here on 2026-12-08. File paths that point to files kept in this folder were rewritten to their repository paths (see README.md, "Where the files came from"). Paths that were not rewritten point into that scratch directory: the files or folders they name were not kept, or were split up (README.md lists what was left out). Remarks in square brackets that begin "Move note" were added at the move._

Critic report on docs/investigations/swimmer_hold_2026_12/REPORT.md

I wrote nothing in the repository. My files are in /tmp/claude-0/s/614504503704/scratchpad/marine_nb/hold_full/critic/:
- run.py: calls the judge's jj.run_tasks without changing it.
- docs/investigations/swimmer_hold_2026_12/results/critic_w1.jsonl and docs/investigations/swimmer_hold_2026_12/results/critic_w2.jsonl: the task lists.
- docs/investigations/swimmer_hold_2026_12/results/critic_r1.jsonl and docs/investigations/swimmer_hold_2026_12/results/critic_r2.jsonl: the 36 new episodes.
- docs/investigations/swimmer_hold_2026_12/results/critic_w1.log and docs/investigations/swimmer_hold_2026_12/results/critic_w2.log: the run logs.

I used 2 worker processes and the same seeds as the judge: fresh 9001–9008, hard 8001–8006, 120 s, S7 fins, scaled gains. Not run: A8-latched at 0.05% at 1 ms on the hard starts, and on implementation A.

FINDINGS (most severe first)

1. HIGH. The recommended deficit (0.05%) is argued from A8 and A8-latched results, but the recommended action is A4. A4 is no more robust at 0.05% than at 0.1%.
- Location: §4 "Deficit: δ = 0.05%" (first two bullets); §6 decision 1(a); §1 per-design table.
- What is wrong:
  - The case for 0.05% rests on "half of the robust A4 limit" plus m2's A8 controller (13/14, 14/14 at 1 ms, 12/14 on implementation A) and A8-latched (14/14).
  - §6 decision 6(a) recommends A4 and says A8 brings no measured gain.
  - The A4 results at 0.05% are:
    - Judge's own cell `H_A4_0.05` (m1's `s_A4_loiter_r_d0.0005`, 4 ms): loiter 7/8 fresh + 6/6 hard; in place 4/8 + 4/6.
    - Cell `M_A4_0.05_ctl0.1` (m1's 0.1% controller at 0.05%): in place 2/8, loiter 6/8.
- My re-runs of `s_A4_loiter_r_d0.0005` at 0.05% (docs/investigations/swimmer_hold_2026_12/results/critic_r1.jsonl, docs/investigations/swimmer_hold_2026_12/results/critic_r2.jsonl):

| Run | Loiter | In place | Failures |
|---|---|---|---|
| Implementation B, 1 ms | 8/8 + 5/6 = 13/14 | 6/8 + 2/6 = 8/14 | 8006 tilts 20.6° at 21.7 s |
| Implementation A, 4 ms | 6/8 + 5/6 = 11/14 | 5/8 + 3/6 = 8/14 | 9001 tilts 27.7°, drift 5.81 m; 9008 tilts 24.2°, drift 5.74 m; 8006 tilts 21.7° at 23.9 s |

- For comparison, A4 at 0.1% loiters on 14/14 (4 ms), 14/14 (1 ms) and 13/14 (implementation A).
- So for A4, no controller has yet shown that halving δ buys any margin.
- Suggested replacement: "For A4 at 0.05%, the best controller loiters on 13/14 starts at 4 ms, 13/14 at 1 ms and 11/14 on implementation A (in place 8/14 in each). That is less robust than A4's own 0.1% controller. The 'margin of two' is a margin in lift, not a demonstrated margin for any A4 controller. Only m2's A8 controller (in place 13/14 / 14/14 / 12/14) and A8-latched (loiter 14/14 at 4 ms; 8/8 fresh at 1 ms, see finding 6) are measured to hold 0.05% robustly." Then either:
  - recommend A8 for the hold, or
  - state that the 0.05% recommendation rests on lift headroom and on A8, not on any A4 controller.

2. HIGH/MEDIUM. Table 2b wrongly says m1 did not run the off-design check, and the report omits that every controller works only at the deficit it was tuned for.
- Location: Table 2b row `M_A4_0.05_ctl0.1`, column "Agent's claim: not run"; §4 and §5 (missing); §6 (missing decision).
- Evidence:
  - m1 did run it: `docs/investigations/swimmer_hold_2026_12/results/m1_check_r_low.out` and `docs/investigations/swimmer_hold_2026_12/results/m1_confirm_A4_inplace_r_low.jsonl` (label `A4_inplace_r@low`). The 0.1% A4 controller gives:
    - at 0.05%: in place 1/8, loiter 6/8;
    - at 0.03%: 0/8;
    - at 0.02%: 0/8.
    At the two lowest deficits every start rises out of the band (+0.5 to +2.9 m at 120 s) and drifts 9–15 m.
  - m2's 0.5% cruise controller holds only 4/8 at 0%, 0.05% and 0.1% (docs/investigations/swimmer_hold_2026_12/MEASURE_A8_CRUISE.md §5b, `xdelta` rows). Its A8 0.05% controller is 7/8 at 0.07% (§4).
- Why it matters: the animal's density is unmeasured (literature 0–1%). Whether training fixes δ or randomises it is a missing decision, and these results say randomising it makes the hold harder.
- Suggested fix:
  - Correct the cell to "m1: in place 1/8, loiter 6/8 (also 0/8 at 0.02% and 0.03%)".
  - Add a caveat that the controllers are specific to their deficit.
  - Add a decision: "δ fixed at one value in training, or randomised over a range (state the range)".

3. MEDIUM/HIGH. The report does not say that the complete model at 4 ms is not converged under chattering control, although it recommends a chattering A4.
- Location: §2 "Disagreements" item 3, §5 and §6 (missing).
- Evidence. The reconcile ran 40 s of A8 chatter at δ = 0.5%:
  - Complete model (implementation B), CoM difference between 4 ms and 1 ms: 0.44, 0.21 and 2.00 m on seeds 1–3 (`docs/investigations/swimmer_hold_2026_12/validation/reconcile/out/r7c_dt_B.out`).
  - Seed 3 against 0.5 ms: 2.04 m at 4 ms, 0.36 m at 2 ms, 0.045 m at 1 ms (`docs/investigations/swimmer_hold_2026_12/validation/reconcile/out/r7d_seed3.out`).
  - Today's model on the same test: only 0.06–0.12 m (`docs/investigations/swimmer_hold_2026_12/validation/reconcile/out/r7c_dt_base.out`).
  - Cost: the complete model is about 36% slower per 4 ms step (`docs/investigations/swimmer_hold_2026_12/validation/reconcile/out/r6_timing.out`: 9.7 s against 7.1 s per 120 s episode).
- The judge's 1 ms counts for A4 at 0.1% do hold up. But a PPO policy trained on the 4 ms plant could exploit the 4 ms error, and the recommended controllers sit at the force limit 95–99% of the time.
- Suggested fix:
  - Add these numbers to §5.
  - Add a decision: "the plant timestep for training under the complete model (4 ms as shipped, 2 ms, or 1 ms at 2–4× cost), or an action-rate or effort penalty, with 1 ms re-checks of any certified policy".

4. MEDIUM. The effect of a deficit on the locomote stage is incomplete; the §6 decision list misses it.
- Location: §4 "For locomote", §6 decision 9.
- What is missing:
  - (a) The plan calibrates the swim profile on the statue, "which passes hover and fails cruise" (`docs/MARINE_TRAINING_PLAN_2026_12.md` §4.4). Locomote episodes are 40 s (§4.1). At δ = 0.05% the statue leaves the band at 20.6–23.2 s (`S_0.05`). So the planned hover statistic and its statue calibration break at any δ > 0. The report raises `zero_action_baseline` only for the hold gate.
  - (b) Locomote samples speeds of 0.135–0.27 m/s (plan §4.1). Only 0.27 m/s (and one search at 0.25 m/s) was measured. Slow swimming with a deficit was not measured, yet m2 reads cruise lift as coming from forward speed. The report never says this was not measured.
  - (c) At the recommended δ = 0.05%, cruise tracks only 7/8 fresh and 3/6 hard (`C_crC_V0.27_d0.0005`), with a δ = 0 controller (m2 §5b). Decision 9's "cruise works at 0.1–0.5%" skips the recommended deficit.
  - (d) The complete model with S7 fins turns only ±9.90° in the scripted 12 s turn, against 19.3° today. Both implementations agree (`docs/investigations/swimmer_hold_2026_12/validation/implA/out/v3_s7_and_4ms.out`; `docs/investigations/swimmer_hold_2026_12/validation/implB/out/t3_am_s7_sc_4.json`: ±9.896°). Heading commands under a deficit were not tested.
- Suggested fix: add a decision on the locomote hover check and calibration at δ > 0, and list (b)–(d) as not measured.

5. MEDIUM. A4-latched's "holds" at 4 ms are slow sinks that the 120 s horizon cuts off.
- Location: §1 (bullet "A4-latched held 0.02% and 0.03% on 8/8"); per-design table, A4-latched row; Table 2b rows `H_A4L_0.02` and `H_A4L_0.03`.
- Evidence (`docs/investigations/swimmer_hold_2026_12/results/summary.json`, depth at 120 s and fitted sink rate over the last 20 s), on every start:
  - `H_A4L_0.02`: −0.12 to −0.27 m fresh (to −0.43 m hard), sinking 0.10–0.19 cm/s.
  - `H_A4L_0.03`: −0.25 to −0.32 m fresh (to −0.49 m hard), sinking 0.20–0.26 cm/s.
  - The free A4 at 0.1% ends at −0.05 to +0.06 m, with rates of both signs.
  - m1 noted the same (docs/investigations/swimmer_hold_2026_12/MEASURE_A4.md §0: "sinks 0.14–0.26 m in 120 s at 4 ms").
- Suggested replacement: "A4-latched stays in the band for 120 s at 0.02–0.03% at 4 ms, but every start is still sinking at 0.1–0.26 cm/s and would leave within a few more minutes. It has no steady hold even at 4 ms."

6. MEDIUM. "Both latched designs depend on the 4 ms timestep" is too broad: A8-latched at 0.05% loiters at 1 ms.
- Location: §1 ("Both latched designs therefore depend on the 4 ms timestep and cannot be trusted"); per-design table, A8-latched row; §5 "Not run: A8-latched at 1 ms at 0.05%"; §6 decision 6(d).
- Evidence. I ran m2's `docs/investigations/swimmer_hold_2026_12/controllers/A8L_in_d0.0005.json` at 0.05%, implementation B, 1 ms, on 8 fresh starts (docs/investigations/swimmer_hold_2026_12/results/critic_r2.jsonl, label `CR_A8L_0.05_1ms`):
  - held at 0.5 m 8/8, loiter 8/8, in place 6/8 (drifts 2.28 m and 2.09 m);
  - worst |dz| 0.246 m, worst tilt 14.4°;
  - depth at 120 s −0.17 to +0.06 m, so a steady hold.
  - Hard starts and implementation A were not run.
- Suggested replacement: "A4-latched fails at 1 ms at every deficit tried. A8-latched fails at 1 ms at 0.1% (4/8 fresh) but loiters at 0.05% at 1 ms (8/8 fresh; hard starts not run)." Decision 6(d) then becomes "loiters at 0.05% at 4 ms and 1 ms".

7. MEDIUM/LOW. "Most failures are a late tilt" overstates it.
- Location: the sentence after Table 2b; §5 "The tilt bound decides most failures"; §4 tilt row ("binding bound for most failures").
- Evidence (my count from `docs/investigations/swimmer_hold_2026_12/results/r*.jsonl`):
  - Table 2b cells at δ ≤ 0.1%: 42 band failures. 11 are tilt only (8 of them after 90 s), 13 depth only, 18 both.
  - All hold cells at δ ≤ 0.1%, including 1 ms and implementation A: 70 failures. 21 tilt only (14 after 90 s), 29 depth only, 20 both.
  - Every 1 ms failure of the latched designs is depth.
- Suggested replacement: "In the cells that nearly pass (A4 0.1%, A8 0.05%, A8-latched 0.1% at 4 ms and on implementation A), most failures are tilts of 15–20° late in the episode. Elsewhere, failures are mostly sinks or sinks with tilt."

8. MEDIUM/LOW. "0.5% cannot be held" goes beyond what was measured.
- Location: §4 "Why not 0.5%"; §6 decision 1(e).
- What is wrong:
  - No hold controller was searched at 0.3% or 0.5% under the complete model. "Every controller found" at 0.5% is only the prior study's today's-model controller (`P_A4_0.5_full`).
  - Swimming to hold depth (circling) was not searched (§5 lists it as not run), while cruise carries 0.5% at 0.27 m/s for 40 s.
- Suggested replacement: "Not held by any controller tried. Hovering searches failed at 0.2%, and the best simple welded lift is 38.6 N (0.14%) against 139 N needed. Neither hovering nor slow circling was searched at 0.3–0.5%."

9. MEDIUM/LOW (completeness; the conclusions stand). The complete model was validated against review S1–S4, but the report never states it.
- Location: §2 Table 2f "Gap" bullet; §5 ("the S4 trials (taken from the reconcile's docs/investigations/swimmer_hold_2026_12/validation/reconcile/out/r2_s4.out)").
- Evidence, from `docs/investigations/swimmer_hold_2026_12/validation/reconcile/out/r2_s4.out` (shipped fins, shipped gains, 4 ms, implementation A / B):

| Item | Reconcile | Review target |
|---|---|---|
| Straight trial | 2.2106 / 2.2118 m | 2.21 m |
| Turns | ±13.435° / ±13.415° | ±13.3–13.4° |
| Vertical excursion | 0.097 m → 0.049–0.050 m | halves |
| Power | +31% (mean), +29% (last 4 s) | +29–34% |
| Flap peak | 76.4–81.0% (75.7–80.3% at 0.5 ms) | 77–86% (upper end not reproduced) |
| Turns, scaled gains | ±15.18–15.21° | 15.0–15.2° |

  - S2, from `docs/investigations/swimmer_hold_2026_12/validation/reconcile/out/r1_push.out`: added surge 641.6, sway 1842, heave 2877 kg (target 642/1844/2880); rotation ratios 1.208/0.899/0.727 (target 1.23/0.91/0.73; the analytic values in `docs/investigations/swimmer_hold_2026_12/validation/implB/out/t2_push.out` are 1.227/0.905/0.732).
  - S3 ideal flow, from `docs/investigations/swimmer_hold_2026_12/validation/implA/out/v4_ideal.out`: −0.220 m and +0.579 m (target −0.22 / +0.58).
  - With S7 fins there is no review target. The two implementations agree there: 2.115 m and ±9.90°.
- Suggested fix: replace the "Gap" bullet with this table. Name the flap-peak shortfall (81% against 86%) as the one target not reproduced. It does not affect the hold results.

10. MEDIUM/LOW. How much the at-rest lift depends on the servo gains is understated.
- Location: Table 2f, §3, §5.
- Evidence: in the reconcile probe the complete model with SHIPPED gains gives downward lift for every bias pattern (`docs/investigations/swimmer_hold_2026_12/validation/reconcile/out/r5_probe.out` lines 21–32):
  - flap 1 + flap bias +1: −70.8 N (B), −69.9 N (A);
  - flap 0.8 + flap bias +1: −41.0 N (B).
  - With scaled gains the same patterns give +40.5 N and +7.3 N.
  - The report gives only m2's 4/8 at 0.05% with shipped gains.
- Suggested fix: add this to §5, and to decision 2, as: "the hold limit depends on the scaled servo gains and the 1800 N·m limit; any change to kp, kv or forcerange in the physics PR voids δ".

11. LOW. The per-design table mixes counts that do not meet its own test.
- A8 loiter cites m2's 0.1% loiter controller (8/8 fresh, 4/6 hard). It should cite the containment result: A4's controller run as an A8 loiters 14/14 at 4 ms and 1 ms.
- The A8 in-place cell says m2's controller "holds 0.05%: 7/8 fresh". 7/8 is not a hold by the table's own 8/8 test.
- A4-latched in place "0.03%: 8/8 fresh, 3/6 hard" is listed as held (see also finding 5).

12. LOW. Table 2c says the free designs "keep their results at 1 ms and on the other implementation, to within a start or two". A4 at 0.1% in place on implementation A drops from 5/6 to 2/6 hard starts, a change of three (`X_A4_0.1`). Say "to within one to three starts".

13. LOW. The §1 statement on A4 at 0.15% omits a failure at 4 ms: hard start 8002 tilts to 85.4° at 17.0 s (`M_A4_0.15` hard: 5/6). The 1 ms check covered only the fresh starts. Add both facts.

14. LOW. §3: "removes about 86% of the best at-rest lift" compares the same pattern (277 → 38.6 N). Today's best at-rest lift is 687 N (flap a = +sin φ), so best against best is a 94% loss. Also, "seven-fold" holds for A4 only; for A8 the fall is 1.0% → 0.1%, ten-fold.

15. LOW. The Terms section says implementation B is "docs/investigations/swimmer_hold_2026_12/full_am.py, a frozen copy of implB/amB.py; the two files have the same sha256". docs/investigations/swimmer_hold_2026_12/full_am.py is a wrapper. The file with the same sha256 as amB.py (9280a3c7…, which I checked) is hold_full/_amB_frozen.py. [Move note: `implB/amB.py` and `hold_full/_amB_frozen.py` are scratch names. The two were byte-identical and are kept once, as docs/investigations/swimmer_hold_2026_12/added_mass_exact.py, which differs from them by the move's MODEL_PATH edit and ruff formatting, so its sha256 is not 9280a3c7… (README.md, "Where the files came from").]

16. LOW. Decision 38 says "Pitch torque about the root at any attitude: 3.68 N·m". That is the value at level attitude. I computed (dry model, mj_forward):
- 3.675 N·m at 0.05% and 7.351 N·m at 0.1% when level;
- at a 10° roll: 0.0126 N·m about x (the report's 0.013 is right), 3.62 N·m about body y and 0.64 N·m about z.
Write "at level attitude".

17. LOW. §3's "today's model (prior study)" column quotes the statue `S_0_today`, which ran with scaled gains. The prior study used shipped gains. Label it.

18. LOW. Missing decision: whether the hold stage's termination bounds stay at the plan's ±2 m depth / 60° tilt (plan §4.5) while the gate uses 0.5 m / 15°. A process note, not a result: the judge ran 3 worker processes; my brief allows at most 2, and I do not know the judge's limit.

CLAIMS I CHECKED AND FOUND CORRECT
- Episode count: 758, no duplicate (label, seed) pairs.
- The docs/investigations/swimmer_hold_2026_12/harness.py harness matches the report:
  - plants B, A and today's model;
  - metrics read from a separate dry measurement model;
  - latching at decisions 0, 20, 40 …;
  - share at the force limit per physics step, any actuator ≥ 1800 N·m;
  - fresh_start identical to jh.py's.
- Every count and range in Tables 2a, 2b (except the `M_A4_0.05_ctl0.1` claim, finding 2), 2c, 2d and 2e matches `docs/investigations/swimmer_hold_2026_12/results/summary.txt` and `docs/investigations/swimmer_hold_2026_12/results/summary.json`. That covers:
  - held .5, in place and loiter counts;
  - worst |dz|, worst tilt and drift ranges;
  - force-limit shares;
  - first-exit times;
  - speed ratios and track counts;
  - the cruise 1 ms, implementation A and 120 s checks;
  - the open-loop speeds 0.288–0.289 and 0.232–0.233 m/s.
- Statue:
  - depth at 120 s and sink rates for δ = 0.02–1%;
  - δ = 0 failures: fresh 9001 and 9002 tilt; hard 8003 and 8005 on depth, 8006 on both;
  - implementation A matches B to 1.2e-4 m in final depth and 0.003° in tilt; seed 9002 at 1% gives −25.05438 against −25.05450 m;
  - 1 ms matches 4 ms to 1.4e-4 m.
- A4 at 0.1% flips an amplitude's sign on 50–54% of decisions and sits at the force limit in 98–99% of steps.
- A4-as-A8 (`E_A4asA8_0.1`) is bit-identical to `H_A4_0.1` on seeds 9001 and 9002.
- Reproduction on m1's starts (`docs/investigations/swimmer_hold_2026_12/results/repro_m1_7001_7005.json` against `docs/investigations/swimmer_hold_2026_12/results/m1_confirm_A4_inplace_r.jsonl`): 7005 at 0.1027 m / 13.42° in both; 7001 at 0.0755 / 10.67° against 0.0746 / 9.50°; drift on 7005 1.20 against 1.60 m. m1 defines drift the same way.
- Welded-lift probe (`docs/investigations/swimmer_hold_2026_12/results/probe.out`) matches the reconcile's scaled-gain rows to within 3.8 N; A and B agree to within 0.4 N; 38.6 N is 0.138% of the weight.
- The agents' claims quoted in Tables 2b, 2c and 2e match docs/investigations/swimmer_hold_2026_12/MEASURE_A4.md and docs/investigations/swimmer_hold_2026_12/MEASURE_A8_CRUISE.md (apart from finding 2).
- The disagreements with m1 and m2 (statue 8/8 within 0.37 m; A8-latched loiter 8/8; cruise 0.3% and 0.5% cells) are quoted correctly.
- Prior-study figures match docs/investigations/swimmer_hold_2026_12/PRIOR_STUDY.md: A4 0.75% and A8 1.0% held 120 s; proxy 0.3% held 40 s only; cruise at 1.0%.
- The reconcile's open-loop latched test agreed between 4 ms and 1 ms to 0.029–0.042 m (`docs/investigations/swimmer_hold_2026_12/validation/reconcile/out/r8_latched_dt_B.out`).
- Decision 38 numbers: CoM 0.2636 m behind and 0.0052 m above the root; 3.68 and 7.35 N·m at level; 0.0126 N·m roll torque.
- The frozen copy's sha256 matches implB/amB.py. [Move note: scratch names, see item 15; the repository copy docs/investigations/swimmer_hold_2026_12/added_mass_exact.py has a different sha256.]
- All cited files exist, and `reconcile/RECONCILE.md` is indeed missing.
