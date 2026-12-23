# Swimmer hold under the complete added-mass model (December 2026)

Can the *Nanaimoteuthis* swimmer hold station while slightly heavier than water once MuJoCo's missing
added-mass term is put in? This folder keeps the code, controllers, raw results and reports of that
investigation. It was run in a session scratch directory on 2026-12-07/08 and moved here on 2026-12-08;
nothing in it is imported by the rest of the repository.

*Note, 2026-12-23:* every number here belongs to the body of commit `5394b859`. The scripts load the current model, whose [proportions changed](../../reviews/NANAIMOTEUTHIS_PROPORTIONS_2026_12.md) that day, so check out that commit to repeat them. On the new body three of the five tests in `test_added_mass.py` fail. All three compare with values of the old body. In addition the lagged solver (`added_mass_lagged.py`) takes wrong axes for the water forces on the new fins. It gives 1,074 kg of added mass in surge where the exact solver gives 535 kg. Do not use it with the new body.

**Short answer** (from [REPORT.md](REPORT.md), section 1): only barely. With complete added mass the swimmer
holds up to a deficit of about δ = 0.1 % (28 N) with the free four-value action A4, loitering; nothing held
0.2 %, and the literature's central 0.5 % is five times the limit. The controllers that hold do it by
bang-bang reshaping of the stroke (98 % of physics steps at a fin torque limit), and the latched-amplitude
designs that hold at 4 ms fail at 1 ms. Cruising at 0.27 m/s survives 0.1–0.5 %, less firmly than first
reported. Read REPORT.md together with [REVIEW.md](REVIEW.md), the independent review of it.

## The physics change

MuJoCo 3.10's ellipsoid fluid model applies only the velocity part of the added-mass force (it calls
`mj_ellipsoidFluidModel` with no accelerations). Two implementations of the missing acceleration part were
written independently and compared:

- **`added_mass_exact.py`** (implementation B, chosen): solves (M + A)·qacc = f − c_A exactly. A is added to
  MuJoCo's mass matrix after `mj_step1` and refactored; −c_A goes into `qfrc_applied` for that step. Stateless.
  `full_am.py` is the thin wrapper every experiment uses (`make(delta, fins, gains, added_mass)`, `step`).
- **`added_mass_lagged.py`** (implementation A, the cross-check): adds the isotropic part as real water mass
  and the anisotropic rest as a force lagged one step through `xfrc_applied`; needs `reset()` after state
  is set by hand.

Both reproduce today's model bit for bit with `added_mass=False`, and agree to millimetres on strokes
(see [VALIDATION.md](VALIDATION.md)). All experiments: gravcomp = 1 − δ on every body, S7 fin coefficients,
scaled servo gains (flap kp/kv 26800/1133, pitch 5560/262), decisions every 0.1 s (25 steps of 4 ms).

## What is here

| Path | What it is |
|---|---|
| [REPORT.md](REPORT.md) | The judgement: confirmed hold limits per action design, cruise, lift probe, recommendation, decisions (scratch name `HOLD_FULL.md`) |
| [REVIEW.md](REVIEW.md) | Independent review of REPORT.md with its own 36 re-run episodes (scratch name `CRITIC.md`) |
| [VALIDATION.md](VALIDATION.md) | Validation of both implementations and why B was chosen: the reconcile report plus the two build agents' validation tables and caveats |
| [MEASURE_A4.md](MEASURE_A4.md) | Measurement run m1: A4 and A4-latched hold limits |
| [MEASURE_A8_CRUISE.md](MEASURE_A8_CRUISE.md) | Measurement run m2: A8 / A8-latched hold limits, cruise controllers |
| [PRIOR_STUDY.md](PRIOR_STUDY.md) | The earlier hold study under today's (velocity-only) model; most files it cites were not kept |
| [LITERATURE.md](LITERATURE.md) | Literature on cephalopod density relative to seawater |
| `added_mass_exact.py`, `added_mass_lagged.py`, `full_am.py` | The two implementations and the wrapper |
| `hold_core.py`, `cma_es.py` | Study B's controller definition (`Policy`, `features`, `actions_to_ctrl`) and CMA-ES, unchanged |
| `harness.py` | The judge's episode harness (plants B, A, today's model; dry-model measurement; latching; `#noxf`) |
| `tasks.py` | Writes the main task queues `results/q0–q2.jsonl` |
| `analyze.py` | Aggregates `results/r*.jsonl` (758 episodes) into `results/summary.json` / `summary.txt` |
| `probe.py` | Lift with the mantle welded to the world (`results/probe.out`, `probe.json`) |
| `test_added_mass.py` | Five quick checks of the two implementations (below) |
| `controllers/` | The controllers the task queues and searches load, and those the reports name: m1's `s_*`, m2's `A8*`/`cr*`/`init_ff093`, the judge's `A4asA8_d0.001`, study B's `A4_d*`/`A8_d*`/`long120_*`, the prior judge's `cruise_A8_d0.01` |
| `results/` | Judge: queues `q*.jsonl`, episodes `r*.jsonl`, summaries, probe. Review: `critic_*`. m1: `m1_*` (confirmation episodes, statue, waveforms, chain records, checks). m2: `m2_*.jsonl` (raw episode lines) and `m2_runlogs/` |
| `validation/reconcile/` | The reconcile step's scripts (`rc.py`, `trial.py`, `r1`–`r8`) and outputs `out/` |
| `validation/implA/`, `validation/implB/` | Each build agent's validation scripts and outputs `out/` |
| `search/` | The controller searches: m1 (`mh.py`, `searchf.py`, `chain.py`, and `wave.py` for the waveform statistics in `results/m1_wave.*`) and m2 (`mcore.py`, `msearch.py`, `mcruise.py`, `mcr2.py`, `mcheck.py`) |
| `SHA256SUMS` | sha256 of every other file in this folder (`sha256sum -c SHA256SUMS` from this folder) |

`validation/` keeps three subfolders instead of one flat folder because the three script sets each import
their own helper by a short name (`rc`/`trial`, `trials`, `lib`) and write to their own `out/`; keeping them
apart keeps those names and the reports' citations one to one.

`search/wave.py` was added to the planned search scripts because it defines the waveform statistics that
MEASURE_A4.md section 4 quotes from `results/m1_wave.*` (the phase-binned mean stroke and `sign_flip_share`, the
share of decisions where an amplitude changes sign); without it those numbers have no definition here.

## Running it

Everything runs from the repository root with the repository on `PYTHONPATH`. Single-threaded BLAS keeps
the timing comparable with the reports:

```bash
export PYTHONPATH=. OMP_NUM_THREADS=1
D=docs/investigations/swimmer_hold_2026_12
```

| Task | Command |
|---|---|
| Tests (about 7 s) | `python -m pytest -o addopts='' -q $D/test_added_mass.py` |
| Run episodes | `python $D/harness.py <tasks.jsonl> <out.jsonl>`; a task line is `episode()`'s keyword arguments plus `label`, as in `results/q*.jsonl`; controller paths are repo-relative, so run from the root |
| Rewrite the main queues | `python $D/tasks.py [out_dir]` (default `results/`; creates `out_dir` if needed; it writes the same `q0–q2.jsonl` that are saved) |
| Aggregate episodes | `python $D/analyze.py [in_dir] [out.json] > summary.txt` (defaults `results/`, `results/summary.json`) |
| Lift probe | `python $D/probe.py [out.json] > probe.out` (default `results/probe.json`) |
| Validation scripts | the exact command, arguments and saved output of each are under [Validation invocations](#validation-invocations) below; several take arguments and fail without them; **they overwrite the saved files in their `out/` folder**; restore the saved files afterwards (for example from version control) |
| Searches | set `SWIMMER_HOLD_OUT` to an output folder outside the repository (for m2's scripts it needs `ctl/`, `logs/`, `raw/` inside), then run `search/searchf.py`, `search/chain.py`, `search/msearch.py`, ... as in MEASURE_A4.md / MEASURE_A8_CRUISE.md |

`searchf.py` takes its output stem from `--out` and does not need `SWIMMER_HOLD_OUT`. `chain.py` writes its
searches, confirmation lines and chain summary to `$SWIMMER_HOLD_OUT` and reads `--extra-init-tag` controllers
from there. Study B's warm starts come from `controllers/`.

`mcr2.py sens2` reads the controller it tests from `$SWIMMER_HOLD_OUT/ctl/A8_in_d0.0005.json`, as the original read
it from the m2 run's own `ctl/` folder, where `msearch.py` writes; to re-check the saved controller, copy
`controllers/A8_in_d0.0005.json` there first. `mcr2.py cells` warm-starts from `controllers/cruise_A8_d0.01.json`.
`wave.py` reads m1's controllers from `controllers/`; this is the run that wrote `results/m1_wave.json` and
`results/m1_wave.out` (about 40 s):

```bash
OUT=$(mktemp -d)
python $D/search/wave.py $OUT/wave.json A4_inplace_r:0.001 A4_inplace_r:0.0005 A4L_inplace:0.0005 A4_loiter:0.002 > $OUT/wave.out
```

Smoke tests used when the folder was made (outputs in a temporary folder outside the repository):

```bash
OUT=$(mktemp -d)
python $D/search/searchf.py --design A4 --delta 0.001 --obj inplace --gens 1 --pop 4 --T 2 --starts 101 --procs 1 --out $OUT/smoke
python $D/search/searchf.py --design A4 --delta 0.001 --obj inplace --init $D/controllers/s_A4_inplace_r_d0.001.json \
    --with-zero --gens 1 --pop 4 --T 2 --starts 101 --procs 1 --out $OUT/smoke_init
mkdir -p $OUT/m2/ctl $OUT/m2/logs $OUT/m2/raw
SWIMMER_HOLD_OUT=$OUT/m2 python $D/search/msearch.py chain --tag smoke --grid 0.001 --no-low --gens 1 --pop 4 --T 2 --starts 7101
```

The first two take about a second each. The `msearch.py` one takes about 80 s, because its confirmation
step always runs 8 starts for 120 s.

### Validation invocations

Every validation script writes its JSON into its own `out/` folder; the `.out` files are its stdout. The
implementation A and B commands are copied from the build agents' launch scripts (`implA/run_all.sh`,
`implB/run_t3_a.sh`, `run_t3_b.sh`, `run_t3_c.sh`, `run_t5.sh`, `run_t5_dry.sh`; not kept, because they hold
scratch paths), with the scratch paths replaced. Lines marked *inferred* had no launcher: their arguments were
read back from the saved outputs (file names, line order, recorded configuration). The reconcile step had no
launcher at all. Lines marked *checked* were re-run on 2026-12-08 (see the checks table below).

Reconcile step:

```bash
V=$D/validation/reconcile
python $V/r1_push.py > $V/out/r1_push.out                  # out/r1_push.json; checked
python $V/r2_s4.py > $V/out/r2_s4.out                      # out/r2_s4.json; checked
python $V/r4_compare.py > $V/out/r4_compare.out            # out/r4_compare.json, out/r4_*.npz (not kept)
python $V/r4_compare.py stab120 > $V/out/r3_stab120.out    # out/r3_stab120.json: any argument other than "compare"
                                                           # runs the 120 s set (the word used was not recorded)
python $V/r5_probe.py base,proxy,A,B shipped,scaled all > $V/out/r5_probe.out   # out/r5_probe_all.json; inferred, checked
python $V/r6_timing.py > $V/out/r6_timing.out              # out/r6_timing.json
python $V/r7_chatter_dt.py > $V/out/r7_chatter_dt.out      # out/r7_chatter_dt.json
python $V/r7b_base_dt.py > $V/out/r7b_base_dt.out          # out/r7b_base_dt.json
python $V/r7c_dt_seeds.py B > $V/out/r7c_dt_B.out          # out/r7c_dt_B.json; inferred
python $V/r7c_dt_seeds.py base > $V/out/r7c_dt_base.out    # out/r7c_dt_base.json; inferred, checked
python $V/r7d_seed3.py > $V/out/r7d_seed3.out              # out/r7d_seed3.json
(python $V/r7e_diag.py nolim; python $V/r7e_diag.py noforce) > $V/out/r7e_diag_1.out   # out/r7e_diag_nolim.json,
                                                           # out/r7e_diag_noforce.json; inferred, checked
python $V/r7e_diag.py both > $V/out/r7e_diag_2.out         # out/r7e_diag_both.json; inferred, checked
python $V/r8_latched_dt.py B > $V/out/r8_latched_dt_B.out          # out/r8_latched_dt_B.json; inferred, checked
python $V/r8_latched_dt.py base > $V/out/r8_latched_dt_base.out    # out/r8_latched_dt_base.json; inferred
```

`rc.py` and `trial.py` are helpers that the scripts import.

Implementation A (`trials.py` is the helper; usage of `v3_trials.py`: `tag fins:gains:added_mass:dt ...`):

```bash
V=$D/validation/implA
for s in v0_checks v1_bitwise v2_push v2b_hinge v4_ideal v6_roll v7_invariants v8_budget v5_stability v5b_chatter_compare; do
    python $V/$s.py > $V/out/$s.out 2>&1                   # and out/$s.json
done
python $V/v3_trials.py shipped_half shipped:shipped:0:0.0005 shipped:shipped:1:0.0005 shipped:scaled:1:0.0005 \
    > $V/out/v3_shipped_half.out 2>&1
python $V/v3_trials.py s7_and_4ms shipped:shipped:0:0.004 shipped:shipped:1:0.004 shipped:scaled:1:0.004 \
    S7:scaled:1:0.004 S7:scaled:1:0.0005 S7:shipped:0:0.004 S7:scaled:0:0.004 S7:shipped:0:0.0005 \
    > $V/out/v3_s7_and_4ms.out 2>&1
python $V/v3_trials.py s7_shipped_gains S7:shipped:1:0.004 S7:shipped:1:0.0005 > $V/out/v3_s7_shipped_gains.out   # inferred, checked
python $V/v9_timing.py > $V/out/v9_timing.out              # not in run_all.sh
```

Implementation B (`lib.py` is the helper). `t3_trials.py OUTNAME fins gains added_mass dt_ms integrator
refresh_every [trials...]` writes `out/t3_OUTNAME.json`; the environment variables `VARIANT` (default `full`) and
`FRESH_BIAS` (default `0`) select the variants. `t5_long.py OUTNAME dt_ms delta action [seconds] [refresh_every]`
writes `out/t5_OUTNAME.json`; `DRY=1` turns added mass off. Their stdout went to logs that were not kept. Most of
these outputs were made by the earlier dense version of `amB.py` (see "What changed in the move").

```bash
V=$D/validation/implB
# run_t3_a.sh
python $V/t0b_bias_energy.py > $V/out/t0b_bias_energy.out 2>&1   # out/t0b_bias_energy.json; t0b_bias_energy_final.out
                                                                 # is a later run of the same script
python $V/t3_trials.py base_sh_0p5 shipped shipped 0 0.5 implicitfast 1
python $V/t3_trials.py am_sh_sh_0p5 shipped shipped 1 0.5 implicitfast 1
python $V/t3_trials.py am_sh_sc_0p5 shipped scaled 1 0.5 implicitfast 1
python $V/t3_trials.py am_s7_sc_0p5 S7 scaled 1 0.5 implicitfast 1
python $V/t3_trials.py base_s7_0p5 S7 shipped 0 0.5 implicitfast 1
python $V/t3_trials.py ideal_base_4 shipped shipped 0 4 implicitfast 1 ideal
python $V/t3_trials.py ideal_am_4 shipped shipped 1 4 implicitfast 1 ideal
python $V/t3_trials.py ideal_base_0p5 shipped shipped 0 0.5 implicitfast 1 ideal
python $V/t3_trials.py ideal_am_0p5 shipped shipped 1 0.5 implicitfast 1 ideal
VARIANT=aonly python $V/t3_trials.py aonly_sh_sh_0p5 shipped shipped 1 0.5 implicitfast 1 straight left right
VARIANT=aonly python $V/t3_trials.py aonly_ideal_0p5 shipped shipped 1 0.5 implicitfast 1 ideal
# run_t3_b.sh
python $V/t3_trials.py base_sh_4 shipped shipped 0 4 implicitfast 1
python $V/t3_trials.py am_sh_sh_4 shipped shipped 1 4 implicitfast 1
python $V/t3_trials.py am_sh_sc_4 shipped scaled 1 4 implicitfast 1
python $V/t3_trials.py am_s7_sc_4 S7 scaled 1 4 implicitfast 1
python $V/t3_trials.py base_s7_4 S7 shipped 0 4 implicitfast 1
python $V/t3_trials.py am_sh_sh_4_r25 shipped shipped 1 4 implicitfast 25
python $V/t3_trials.py am_s7_sc_4_r25 S7 scaled 1 4 implicitfast 25
python $V/t3_trials.py am_sh_sh_eul0p25 shipped shipped 1 0.25 euler 1 straight left right
python $V/t3_trials.py am_sh_sc_eul0p25 shipped scaled 1 0.25 euler 1 straight left right
# run_t3_c.sh
python $V/t3_trials.py am_sh_sh_4_r2 shipped shipped 1 4 implicitfast 2 straight left
python $V/t3_trials.py am_sh_sh_4_r5 shipped shipped 1 4 implicitfast 5 straight left
FRESH_BIAS=1 python $V/t3_trials.py am_sh_sh_4_r25_freshbias shipped shipped 1 4 implicitfast 25 straight left
python $V/t3_trials.py am_s7_sc_4_r5 S7 scaled 1 4 implicitfast 5 straight left
python $V/t2_push.py > $V/out/t2_push.out 2>&1             # out/t2_push.json
python $V/t6_neutral.py > $V/out/t6_neutral.out 2>&1       # out/t6_neutral.json
python $V/t1_bitexact.py                                   # out/t1_bitexact.json (stdout went to a log, not kept)
python $V/t8_applied_crosscheck.py > $V/out/t8_applied_crosscheck.out 2>&1   # out/t8_applied_crosscheck.json
# run_t5.sh
for a in stroke A4flip A8rand bang; do
    for dl in 0 0.005; do python $V/t5_long.py ${a}_d${dl}_4ms 4 $dl $a; done
done
for a in stroke A4flip A8rand bang; do python $V/t5_long.py ${a}_d0.005_1ms 1 0.005 $a; done
for a in stroke A4flip A8rand bang; do python $V/t5_long.py ${a}_d0.005_4ms_r25 4 0.005 $a 120 25; done
# run_t5_dry.sh (it ran these two at a time)
for dt in 4 1; do for a in A4flip bang; do DRY=1 python $V/t5_long.py DRY_${a}_d0.005_${dt}ms $dt 0.005 $a; done; done
python $V/t5_long.py smoke 4 0.005 bang 2                  # out/t5_smoke.json; inferred, checked
# no launcher recorded; no arguments
python $V/t0_check.py > $V/out/t0_check.out
python $V/t1_bitexact_timing.py                            # out/t1_bitexact_timing.json
python $V/t7_timing.py > $V/out/t7_timing.out              # out/t7_timing.json; the saved .out is an earlier
                                                           # run (no compact parts), the .json is the record
python $V/t10_compact_equiv.py > $V/out/t10_compact_equiv.out   # out/t10_compact_equiv.json; see below
python $V/t9_table.py                                      # prints the collected table (no saved output)
python $V/t11_summary.py                                   # out/summary.json; checked
```

`t10_compact_equiv.py` compares the current compact `added_mass_exact.py` with the saved
`out/t3_am_sh_sh_4.json` and `out/t3_am_sh_sh_0p5.json`, which the earlier dense version wrote. The `t3_trials.py`
lines above rewrite those two files with the current version, so run `t10_compact_equiv.py` before them (or after
putting the saved files back); run after them, it compares the compact version with itself and says nothing.

## Checks done when the folder was made (2026-12-08)

Run from the repository root with `PYTHONPATH=. OMP_NUM_THREADS=1`, at most two processes at a time. The test
row, the `tasks.py` row, the `mcr2.py` and `wave.py` rows and the rows from `r5_probe.py` on were (re)done after the folder's
review, the same day; the other rows are from when the folder was first put together.

| Check | Result |
|---|---|
| `python -m pytest -o addopts='' -q test_added_mass.py` | 5 passed in about 7 s (6.3–6.5 s in pytest, two runs): `added_mass=False` equals plain `mj_step` bit for bit (qpos, qvel) for both implementations; push-test added mass (surge/sway/heave) matches `validation/reconcile/out/r1_push.json` to rtol 1e-3; statue depth after 20 s at δ = 1 %: A −3.80288 m, B −3.80278 m (0.1 mm apart), today's model −3.83664 m; welded lift, B, flap 1 + bias +1: 38.6 N as in `results/probe.json`. The statue test pins B to −3.80278 m ± 1 mm and needs today's model more than 2 cm from B: with `added_mass` forced off in both implementations' `make` it fails (checked), where its first version (A–B agreement only) passed |
| `harness.py` on four saved tasks: `H_A4_0.1` seed 9001, `S_0.05` seed 9001, `X_A4_0.1` seed 9002, `C_crC_V0.27_d0.005` seed 9001 | `worst_dz`, `worst_tilt`, `drift_max`, `sat_share`, `exit_0.5` equal to `results/r0–r2.jsonl` exactly (every other field too, except `wall_s` and the `ctl` path) |
| `probe.py` | stdout byte-identical to `results/probe.out`; JSON equal to `results/probe.json` |
| `validation/reconcile/r1_push.py` | stdout identical to `out/r1_push.out`; `out/r1_push.json` rewritten byte-identical |
| `validation/reconcile/r2_s4.py` | stdout identical to `out/r2_s4.out` except the µs-per-step column; JSON equal except `us_per_step` and `wall_s` (the saved JSON was put back) |
| `tasks.py` into a temporary folder that did not exist yet | folder created; `q0–q2.jsonl` byte-identical to `results/` |
| `analyze.py` into a temporary folder | `summary.json` and `summary.txt` byte-identical to `results/` |
| `validation/implB/t11_summary.py`, `t9_table.py` | run; `out/summary.json` equal to the saved one (put back) |
| `search/searchf.py`, `search/msearch.py` smoke tests (above) | run to the end; `msearch.py` found study B's `A8_d0.001.json` as a warm start |
| `search/chain.py`, `mcruise.py`, `mcr2.py`, `mcheck.py` | imported only (not run): paths resolve to `controllers/`; every function in `mcr2.py` has the same AST as in the scratch original (`sens2` reads `$SWIMMER_HOLD_OUT/ctl/`) |
| `search/wave.py` with the four controllers above (40 s) | stdout byte-identical to `results/m1_wave.out`; JSON byte-identical to `results/m1_wave.json` |
| `validation/reconcile/r5_probe.py base,proxy,A,B shipped,scaled all` (95 s) | stdout identical to `out/r5_probe.out`; `out/r5_probe_all.json` rewritten byte-identical |
| `validation/reconcile/r7c_dt_seeds.py base`, `r8_latched_dt.py B`, `r7e_diag.py nolim` + `noforce`, `r7e_diag.py both` | stdout identical to `out/r7c_dt_base.out`, `out/r8_latched_dt_B.out`, `out/r7e_diag_1.out`, `out/r7e_diag_2.out`; the five JSON files rewritten byte-identical |
| `validation/implA/v3_trials.py s7_shipped_gains S7:shipped:1:0.004 S7:shipped:1:0.0005` | stdout identical to `out/v3_s7_shipped_gains.out` except the wall-time column; JSON equal except `wall_s` |
| `validation/implB/t5_long.py smoke 4 0.005 bang 2` | JSON equal to `out/t5_smoke.json` to about 1e-15 relative (`mean_power_W` 3832.732280309051 against …055) apart from `wall_s` and `us_per_step`: the saved file came from the earlier dense `amB.py`. The scratch `implB/amB.py` gives exactly the output of `added_mass_exact.py` here |
| After the validation re-runs | the saved files they overwrote were put back from a copy; `validation/` is identical to the copy |
| `ruff check`, `ruff format --check` (ruff 0.16.9, repository settings) | clean |

Not re-run: the other validation scripts (`r4`, `r6`, `r7`, `r7b`, `r7c B`, `r7d`, `r8 base`, the other `v*`,
`t0`–`t10` apart from the `t5` smoke), the full judge queues (758 episodes, about 2.4 CPU-hours) and the
searches at full size.

Runtime: Python 3.13.18, MuJoCo 3.10.0, NumPy 2.5.3, SciPy 1.18.1, pytest 9.1.1, Linux. The reports were
written against repository commit `c358118`; the checks above ran at `cf3154e`.

## What changed in the move

Code changes are limited to:

1. absolute paths replaced by paths resolved from `__file__` (model, `validation.json`, `out/` folders,
   controllers) or taken from arguments (`tasks.py`, `analyze.py`, `probe.py` output; `tasks.py` also creates its output
   folder if it is missing) or from `SWIMMER_HOLD_OUT` (search outputs);
2. imports renamed to the new module names (`amB` → `added_mass_exact as amB`, `amA` →
   `added_mass_lagged as amA`, `_amB_frozen` → `added_mass_exact`), and explicit `sys.path` inserts where
   the old ones pointed at scratch folders (`m1/orig`, `m2/prior` held copies of `hold_core.py` and
   `cma_es.py`, now one level up);
3. ruff: imports sorted and split, `ruff format`, two f-strings without placeholders made plain strings
   (`r1_push.py`), and `# noqa` comments for the rest (E402, E731, E741, F401, F841). Unused imports and
   variables were kept, not deleted.

No numerical logic, constant, default or random-number use was changed: apart from the edits listed per file
below, each file's AST equals its source's once imports are sorted and docstrings whitespace-normalised.
Docstrings and comments still use the scratch names (`amB.py`, `implA/`, `jj.py`, `jh.py`, ...); the table
below maps them.

Consequences:

- `added_mass_exact.py` no longer has the sha256 recorded in `validation/reconcile/out/r6_timing.json` and
  quoted in VALIDATION.md (`9280a3c7…`). That hash is of the scratch file `hold_full/implB/amB.py`
  (identical to `_amB_frozen.py`); the table below lists it. Re-running `r6_timing.py` hashes the file here.
- Result and controller JSON files are byte-identical copies. Some of their metadata fields (`ctl`,
  `controller`, `init`, `chosen_init`, ...) still hold the scratch paths they were made with; nothing here
  reads those fields. Only the task queues (`results/q*.jsonl`, `results/critic_w*.jsonl`) were rewritten,
  so that they run from here. A search of this folder for scratch paths therefore still finds them:
  the `ctl` field of every episode record in `results/r*.jsonl`, `results/critic_r*.jsonl`,
  `results/m1_confirm_*.jsonl` and `results/m2_*.jsonl` (30 files; `analyze.py` uses only the file name at the
  end of `ctl` and whether it contains `const`), metadata in `controllers/s_*.json`, `long120_*.json` and
  `cruise_A8_d0.01.json`, in `results/m1_chain_*.json` and `results/repro_m1_7001_7005.json`, and three logs in
  `results/m2_runlogs/`. The code, the task queues and this README hold no scratch paths. These files were
  not edited, because `SHA256SUMS` and the byte-identity claims above depend on their bytes.
- 153 of the JSON files end without a newline, as `json.dump` wrote them. The repository's pre-commit hooks
  `end-of-file-fixer` and `trailing-whitespace` apply to every path outside the `exclude` pattern in
  `.pre-commit-config.yaml`, which does not cover this folder. With the hooks installed, a commit (or
  `pre-commit run --all-files`) would append a newline to those files, and `sha256sum -c SHA256SUMS` would then
  fail. Commit this folder with `SKIP=end-of-file-fixer git commit ...`, or add
  `docs/investigations/swimmer_hold_2026_12/` to that `exclude` pattern (not done here: the file is outside this
  folder). CI does not run pre-commit.
- REPORT.md and REVIEW.md say `RECONCILE.md` is missing. It was written after them; it is section 1 of
  VALIDATION.md.
- Most of implementation B's `t3_*`/`t5_*` outputs were produced by an earlier dense version of `amB.py`;
  `t10_compact_equiv` shows the current compact path matches it to about 1e-15 (see VALIDATION.md). A re-run of
  `t3_trials.py` or `t5_long.py` with the kept code therefore agrees with the saved files to round-off, not byte
  for byte (the recheck found at most 5.5e-12 absolute in `t3`). Besides, 16 of the 24 saved `t3_*.json` files have
  no `config.fresh_bias` field, which the kept `t3_trials.py` always writes: they were written before
  `FRESH_BIAS` was added to the script.
- `out/t0_check.out` was written with the earlier `amB.py` and does not reproduce exactly: a re-run with the kept
  code gives values that differ at the percent level in places (`|a|max` 1.239 against 1.201), though its residual
  checks still hold at about 1e-14. `out/t7_timing.out` is an earlier run than `out/t7_timing.json` and lacks the
  compact parts. In both cases the JSON files and VALIDATION.md are the record.

In the reports, every path that names a kept file was rewritten to its repository path
(`docs/investigations/swimmer_hold_2026_12/...`). Paths left as they were name scratch files or folders
that were not kept (listed below) or files outside this investigation. Each report starts with a one-line
note saying so. The exception: four sentences in REPORT.md, REVIEW.md and VALIDATION.md state the sha256 of
`implB/amB.py` / `_amB_frozen.py` (9280a3c7…) or call the file frozen unchanged; they keep the scratch names,
because the repository copy `added_mass_exact.py` has a different hash, and each carries a bracketed "Move note"
saying so.

## Where the files came from

Sources are given relative to the session's scratch root, `marine_nb/`. `hold_full/` was this
investigation; `hold/` was the earlier study (PRIOR_STUDY.md).

Reports:

| File here | Source |
|---|---|
| `REPORT.md` | `hold_full/HOLD_FULL.md` |
| `REVIEW.md` | `hold_full/CRITIC.md` |
| `VALIDATION.md` | `hold_full/RECONCILE.md`, plus `result.builds[0]` and `[1]` (approach, validation table, caveats) of the workflow's structured result |
| `MEASURE_A4.md` | `hold_full/m1/MEASURE.md` |
| `MEASURE_A8_CRUISE.md` | `hold_full/m2/MEASURE.md` |
| `PRIOR_STUDY.md` | `hold/HOLD.md` |
| `LITERATURE.md` | `hold/LITERATURE.md` |

Code:

| File here | Source (under the scratch root `marine_nb/`) | sha256 of the source (first 16) | Edit besides ruff |
|---|---|---|---|
| `added_mass_exact.py` | `hold_full/implB/amB.py` | `9280a3c775560dc1` | MODEL_PATH from `__file__` |
| `added_mass_lagged.py` | `hold_full/implA/amA.py` | `6e174afc4a435529` | REPO from `__file__` |
| `full_am.py` | `hold_full/full_am.py` | `7972fdf417741652` | imports `added_mass_exact` (was `_amB_frozen`, a byte-identical copy of `implB/amB.py`) |
| `hold_core.py` | `hold/search/hold_core.py` | `96c332911d0126a9` | none (format only) |
| `cma_es.py` | `hold/search/cma_es.py` | `2078d60fae6f2878` | none (format only) |
| `harness.py` | `hold_full/judge/jj.py` | `afee273c7db284c7` | `sys.path` is this folder; `amA` imported from `added_mass_lagged` |
| `tasks.py` | `hold_full/judge/plan.py` | `4bf1d380c057ef8a` | controller paths point to `controllers/` (repo-relative; study B's `final/` level dropped); queues go to argv[1] (default `results/`, created if missing) |
| `analyze.py` | `hold_full/judge/analyze.py` | `fa26847369291cac` | reads argv[1] (default `results/`), writes argv[2] (default `<argv[1]>/summary.json`) |
| `probe.py` | `hold_full/judge/probe.py` | `956cb34c554da793` | `sys.path`, `amA` import, model path from `__file__`; JSON to argv[1] (default `results/probe.json`) |
| `validation/reconcile/rc.py` | `hold_full/reconcile/rc.py` | `2df8fda89739e9da` | `sys.path` is the top folder; `amA` from `added_mass_lagged`, `amB` from `added_mass_exact`; model path from `__file__` |
| `validation/reconcile/trial.py` | `hold_full/reconcile/trial.py` | `34b697071ed479bd` | none (format only) |
| `validation/reconcile/r1_push.py` | `hold_full/reconcile/r1_push.py` | `a02c72aaf80e3ccd` | `out/` from `__file__` (was relative to the working directory) |
| `validation/reconcile/r2_s4.py` | `hold_full/reconcile/r2_s4.py` | `1e43c6a39e657cde` | `out/` from `__file__` (was relative to the working directory) |
| `validation/reconcile/r4_compare.py` | `hold_full/reconcile/r4_compare.py` | `8af172dccb360db0` | `out/` from `__file__` (was relative to the working directory) |
| `validation/reconcile/r5_probe.py` | `hold_full/reconcile/r5_probe.py` | `1c44c8ac0d753320` | `out/` from `__file__` (was relative to the working directory) |
| `validation/reconcile/r6_timing.py` | `hold_full/reconcile/r6_timing.py` | `7f45c625fbc3364b` | `sys.path`; hashes `added_mass_exact.py` (was `_amB_frozen.py`); `out/` from `__file__` |
| `validation/reconcile/r7_chatter_dt.py` | `hold_full/reconcile/r7_chatter_dt.py` | `f50cbb10830d00b6` | `out/` from `__file__` (was relative to the working directory) |
| `validation/reconcile/r7b_base_dt.py` | `hold_full/reconcile/r7b_base_dt.py` | `1ead654ef822ecb8` | `out/` from `__file__` (was relative to the working directory) |
| `validation/reconcile/r7c_dt_seeds.py` | `hold_full/reconcile/r7c_dt_seeds.py` | `4508bd4d98e78ddf` | `out/` from `__file__` (was relative to the working directory) |
| `validation/reconcile/r7d_seed3.py` | `hold_full/reconcile/r7d_seed3.py` | `0505da0662b90009` | `out/` from `__file__` (was relative to the working directory) |
| `validation/reconcile/r7e_diag.py` | `hold_full/reconcile/r7e_diag.py` | `449d84ffc2258526` | `out/` from `__file__` (was relative to the working directory) |
| `validation/reconcile/r8_latched_dt.py` | `hold_full/reconcile/r8_latched_dt.py` | `52ba0646805fd683` | `out/` from `__file__` (was relative to the working directory) |
| `validation/implA/trials.py` | `hold_full/implA/trials.py` | `fef839577922dc04` | `sys.path` is the top folder; `amA` from `added_mass_lagged` |
| `validation/implA/v0_checks.py` | `hold_full/implA/v0_checks.py` | `d951e3e4337d33d7` | `sys.path` is the top folder; `amA` from `added_mass_lagged`; `out/` from `__file__` |
| `validation/implA/v1_bitwise.py` | `hold_full/implA/v1_bitwise.py` | `f8537cb8e502fc99` | `sys.path`, `amA` import, `out/` and `validation.json` paths from `__file__` |
| `validation/implA/v2_push.py` | `hold_full/implA/v2_push.py` | `6747593617886680` | `sys.path` is the top folder; `amA` from `added_mass_lagged`; `out/` from `__file__` |
| `validation/implA/v2b_hinge.py` | `hold_full/implA/v2b_hinge.py` | `8eeb42a4d9045b01` | `sys.path` is the top folder; `amA` from `added_mass_lagged`; `out/` from `__file__` |
| `validation/implA/v3_trials.py` | `hold_full/implA/v3_trials.py` | `1eb4ce40f28077e5` | `sys.path` is the top folder; `amA` from `added_mass_lagged`; `out/` from `__file__` |
| `validation/implA/v4_ideal.py` | `hold_full/implA/v4_ideal.py` | `ae11375177c819d2` | `sys.path` is the top folder; `amA` from `added_mass_lagged`; `out/` from `__file__` |
| `validation/implA/v5_stability.py` | `hold_full/implA/v5_stability.py` | `990f44718b0e0dff` | `sys.path` is the top folder; `amA` from `added_mass_lagged`; `out/` from `__file__` |
| `validation/implA/v5b_chatter_compare.py` | `hold_full/implA/v5b_chatter_compare.py` | `3a3e786700a0c893` | `sys.path` is the top folder; `amA` from `added_mass_lagged`; `out/` from `__file__` |
| `validation/implA/v6_roll.py` | `hold_full/implA/v6_roll.py` | `56ed5d39f6e62361` | `sys.path` is the top folder; `amA` from `added_mass_lagged`; `out/` from `__file__` |
| `validation/implA/v7_invariants.py` | `hold_full/implA/v7_invariants.py` | `53125f1c6477ee71` | `sys.path` is the top folder; `amA` from `added_mass_lagged`; `out/` from `__file__` |
| `validation/implA/v8_budget.py` | `hold_full/implA/v8_budget.py` | `bef9eadf6f9395f2` | `sys.path` is the top folder; `amA` from `added_mass_lagged`; `out/` from `__file__` |
| `validation/implA/v9_timing.py` | `hold_full/implA/v9_timing.py` | `5cd46dc90393d5bc` | `sys.path` is the top folder; `amA` from `added_mass_lagged`; `out/` from `__file__` |
| `validation/implB/lib.py` | `hold_full/implB/lib.py` | `a002c5888b1ecb6c` | `sys.path` is the top folder; `amB` from `added_mass_exact` |
| `validation/implB/t0_check.py` | `hold_full/implB/t0_check.py` | `19fa8faa0a934ead` | `sys.path` is the top folder; `amB` from `added_mass_exact` |
| `validation/implB/t0b_bias_energy.py` | `hold_full/implB/t0b_bias_energy.py` | `9bd86ed979ae815a` | `sys.path` is the top folder; `amB` from `added_mass_exact`; `out/` from `__file__` |
| `validation/implB/t10_compact_equiv.py` | `hold_full/implB/t10_compact_equiv.py` | `ea735865630deae4` | `sys.path` is the top folder; `amB` from `added_mass_exact`; `out/` from `__file__` |
| `validation/implB/t11_summary.py` | `hold_full/implB/t11_summary.py` | `26ac880a03ad76e5` | `out/` from `__file__` |
| `validation/implB/t1_bitexact.py` | `hold_full/implB/t1_bitexact.py` | `52d39d36c2ec4828` | `sys.path` is the top folder; `amB` from `added_mass_exact`; `out/` from `__file__` |
| `validation/implB/t1_bitexact_timing.py` | `hold_full/implB/t1_bitexact_timing.py` | `75bbbc84366ae831` | `sys.path` is the top folder; `amB` from `added_mass_exact`; `out/` from `__file__` |
| `validation/implB/t2_push.py` | `hold_full/implB/t2_push.py` | `706c482a0b344226` | `sys.path` is the top folder; `amB` from `added_mass_exact`; `out/` from `__file__` |
| `validation/implB/t3_trials.py` | `hold_full/implB/t3_trials.py` | `d03e3bddebd210fe` | `sys.path` is the top folder; `amB` from `added_mass_exact`; `out/` from `__file__` |
| `validation/implB/t5_long.py` | `hold_full/implB/t5_long.py` | `fad4e9279be045f4` | `sys.path` is the top folder; `amB` from `added_mass_exact`; `out/` from `__file__` |
| `validation/implB/t6_neutral.py` | `hold_full/implB/t6_neutral.py` | `7811fbf881c63f86` | `sys.path` is the top folder; `amB` from `added_mass_exact`; `out/` from `__file__` |
| `validation/implB/t7_timing.py` | `hold_full/implB/t7_timing.py` | `23dbc5272d656473` | `sys.path` is the top folder; `amB` from `added_mass_exact`; `out/` from `__file__` |
| `validation/implB/t8_applied_crosscheck.py` | `hold_full/implB/t8_applied_crosscheck.py` | `fc5af53c65440d02` | `sys.path` is the top folder; `amB` from `added_mass_exact`; `out/` from `__file__` |
| `validation/implB/t9_table.py` | `hold_full/implB/t9_table.py` | `28ec5bd76d77dfa4` | `out/` from `__file__` |
| `search/mh.py` | `hold_full/m1/mh.py` | `228e364c315e408c` | `sys.path` is the parent folder (was `m1/orig`); model path from `__file__` |
| `search/searchf.py` | `hold_full/m1/searchf.py` | `8cb45644324f0f11` | `sys.path`: this folder and the parent folder (was `m1`, `m1/orig`) |
| `search/chain.py` | `hold_full/m1/chain.py` | `3ce2980dd9bc4433` | outputs go to `$SWIMMER_HOLD_OUT`; study B warm starts from `controllers/`; calls `searchf.py` next to it |
| `search/mcore.py` | `hold_full/m2/mcore.py` | `e826d1e61a31af88` | outputs go to `$SWIMMER_HOLD_OUT` (needs `ctl/`, `logs/`, `raw/`); `sys.path` is the parent folder (was `hold_full`, `m2/prior`) |
| `search/msearch.py` | `hold_full/m2/msearch.py` | `a255b388bbd18b03` | parent folder added to `sys.path`; study B controllers from `controllers/` |
| `search/mcruise.py` | `hold_full/m2/mcruise.py` | `69e403ecc20daf30` | parent folder added to `sys.path` |
| `search/mcr2.py` | `hold_full/m2/mcr2.py` | `98ca9b0ec57dd8b1` | warm-start cruise controller `cruise_A8_d0.01.json` from `controllers/` (was the prior study's `hold/judge/`); outputs and the `sens2` controller `ctl/A8_in_d0.0005.json` stay under `M2`, now `$SWIMMER_HOLD_OUT` |
| `search/wave.py` | `hold_full/m1/wave.py` | `06489dd53905b0c3` | `sys.path` is this folder (was `m1`); m1's controllers from `controllers/` |
| `search/mcheck.py` | `hold_full/m2/mcheck.py` | `bcd2a35a05973d99` | none (format only) |

Task queues (the `ctlpath` field rewritten to `docs/investigations/swimmer_hold_2026_12/controllers/<name>`, `#noxf` kept; every other byte the same):

| File here | Source | sha256 of the source (first 16) |
|---|---|---|
| `results/q0.jsonl` | `hold_full/judge/q0.jsonl` | `736479bc01070fdf` |
| `results/q1.jsonl` | `hold_full/judge/q1.jsonl` | `79cea7427d86e9bc` |
| `results/q2.jsonl` | `hold_full/judge/q2.jsonl` | `e05145453c38dd12` |
| `results/q3a.jsonl` | `hold_full/judge/q3a.jsonl` | `6d99c80e83be5c68` |
| `results/q3b.jsonl` | `hold_full/judge/q3b.jsonl` | `5908906bf5b0fa8f` |
| `results/q3c.jsonl` | `hold_full/judge/q3c.jsonl` | `c4ddd6f79a9ae675` |
| `results/q4a.jsonl` | `hold_full/judge/q4a.jsonl` | `c71c8ec315eba5a9` |
| `results/q4b.jsonl` | `hold_full/judge/q4b.jsonl` | `10ecd7ddc623ad11` |
| `results/critic_w1.jsonl` | `hold_full/critic/w1.jsonl` | `e44be01b3e3d5c87` |
| `results/critic_w2.jsonl` | `hold_full/critic/w2.jsonl` | `b09fcbdc59bca803` |

Data, copied byte for byte (their sha256 values in `SHA256SUMS` are therefore also the sources'):

| Here | Source folder (under `marine_nb/`) | Files | Name change |
|---|---|---|---|
| `controllers/` | `hold_full/m1/` | 12 files (`.json`) | none |
| `controllers/` | `hold_full/m2/ctl/` | 16 files (`.json`) | none |
| `controllers/` | `hold_full/judge/ctl/` | `A4asA8_d0.001.json` | none |
| `controllers/` | `hold/search/results/final/` | 18 files (`.json`) | none |
| `controllers/` | `hold/search/results/` | `long120_A4_d0.005.json`, `long120_A4_d0.01.json` | none |
| `controllers/` | `hold/judge/` | `cruise_A8_d0.01.json` | none |
| `results/` | `hold_full/judge/out/` | 13 files (`.json`, `.jsonl`, `.out`, `.txt`) | none |
| `results/` | `hold_full/critic/` | `r1.jsonl`, `r2.jsonl`, `w1.log`, `w2.log` | prefix `critic_` |
| `results/` | `hold_full/m1/` | 38 files (`.json`, `.jsonl`, `.out`) | prefix `m1_` |
| `results/` | `hold_full/m2/raw/` | 9 files (`.jsonl`) | prefix `m2_` |
| `results/m2_runlogs/` | `hold_full/m2/logs/` | 37 files (`.log`, `.out`, `.txt`) | none |
| `validation/reconcile/out/` | `hold_full/reconcile/out/` | 31 files (`.json`, `.out`) | none |
| `validation/implA/out/` | `hold_full/implA/out/` | 28 files (`.json`, `.out`) | none |
| `validation/implB/out/` | `hold_full/implB/out/` | 62 files (`.json`, `.out`) | none |

## Left out

- `validation/reconcile/out/r4_*.npz` (four trace archives, 0.5–0.6 MB each; `*.npz` is git-ignored;
  `r4_compare.py` writes them again).
- Search checkpoints `*.partial.json`, m1's per-search `*.log` files, `m1/aborted/` (an interrupted run,
  superseded) and m1's `tmp` folder (trial runs of the search script), empty logs, and every `*.sh` launcher (one-off, with scratch paths).
- m1's table and helper scripts (`run.py`, `cells_*.py`, `fill.py`, `table2.py`, `mdtable.py`,
  `statue_table.py`) and their superseded outputs (`cells.json`, `statue_summary.json`,
  `statue_table.md`, `table2.out`, `chain_*.out`); m2's `mtable.py`, `mtable2.py`. Their outputs that the
  reports use are kept (`m1_cells2.json`, `m1_statue_summary2.json`, `m2_*`). m1's `wave.py` is kept, as
  `search/wave.py`.
- The judge's worker logs `q*.log`, `w*.log`, `*.done`, the launchers, and `q3.jsonl` (split into `q3a–c`
  before it ran). `critic/run.py` (three lines: it calls `harness.run_tasks`).
- `implA/out/amA_v1_backup.py`, `implA/out/run_all.log`, `implB/out/amB_dense_version.py.bak`,
  `implB/out/aonly_first_pass/`, `implB/out/*.log`.
- Duplicates: `hold_full/_amB_frozen.py` (= `implB/amB.py`), `hold_full/judge_result.txt` (= HOLD_FULL.md plus
  one line), `m1/orig/` and `m2/prior/` (copies of `hold_core.py` and `cma_es.py`, plus `search.py`,
  `cruise.py`, `evaluate.py` and `jh.py`, which nothing here imports).
- The earlier study's code and data (`hold/`), apart from the controllers in `controllers/`. PRIOR_STUDY.md
  cites them by their scratch names.

Kept outputs whose producing script was left out:

- m1's `run.py` (it maps `mh.run_one` over every cell × start of a `cells_*.py` list and writes one JSON line per
  episode) produced `results/m1_check_*.out` and the cell runs among the confirmation lines:
  `results/m1_confirm_A4_inplace_r_1ms.jsonl`, `m1_confirm_A4L_inplace_1ms.jsonl`, `m1_confirm_A4_r02_1ms.jsonl`,
  `m1_confirm_03_1ms.jsonl`, `m1_confirm_A4_inplace_r_low.jsonl`, `m1_confirm_after_L.jsonl` and
  `m1_confirm_tail.jsonl`; the statue cells (`cells_statue.py`) gave `results/m1_statue.*`. Every record carries
  its task (label, controller, δ, physics, T, start, timestep; latching is read from the controller file), so
  `search/mh.py`'s `run_one` re-runs any one of them once `ctl` is pointed at `controllers/` with the same file
  name (checked on the first 4 ms controller record of `m1_confirm_tail.jsonl`: every field equal). The other
  `m1_confirm_*.jsonl` files were written by `search/chain.py`.
- `results/m1_cells2.json` came from m1's `table2.py` (it groups the confirmation and statue lines by label, δ and
  timestep and adds behaviour statistics); `results/m1_statue_summary2.json` from `statue_table.py`.
- Most of `validation/implB/out/t3_*.json` and `t5_*.json` came from `implB/out/amB_dense_version.py.bak`, the
  earlier dense version of `amB.py`; `validation/implB/t10_compact_equiv.py` shows the kept compact version
  matches it to about 1e-15.
- The launch scripts: the validation commands they ran are recorded under "Validation invocations" above.
  m1's `run_slot*.sh` and m2's `run_p*.sh`/`run_q*.sh` ran the searches and confirmations; MEASURE_A4.md and
  MEASURE_A8_CRUISE.md describe those runs, and each controller and record carries its own settings.
