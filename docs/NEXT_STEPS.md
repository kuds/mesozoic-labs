# Next steps and program state (2026-10-05)

**December 13, 2026 update.** The [flat-ground Follow stage](TRAIN_DIRECTION_AND_TERRAIN.md#follow-direction-on-flat-ground)
is available for all registered land models. The dated notes below record earlier
plans and runs. The [catalog](SPECIES_CATALOG.md) lists current stages, gates and
published results. The legacy terrain pilots still require a command-free parent.

Read this first when starting a new session on the behavior-recipes program: what
is certified on Drive, which training sessions to run next, what the consolidation
has left, and which decisions bind. Drive facts date from the 2026-09-17 survey
([investigations/DRIVE_RUN_SURVEY_2026_09.md](investigations/DRIVE_RUN_SURVEY_2026_09.md))
plus the section 3 session results recorded since.
Companions: [BEHAVIOR_RECIPES_PLAN.md](BEHAVIOR_RECIPES_PLAN.md) (design of
record), [CONSOLIDATION_PLAN_2026_09.md](CONSOLIDATION_PLAN_2026_09.md) (per-PR
sequence, file lists, rationale), [KNOWN_ISSUES.md](KNOWN_ISSUES.md). Update this
file in place when the state changes; it is not a dated investigation.

---

## 1. Where things stand

Landing status (which PR landed, as what number, when, with what CI result) is
kept in two places only: the status table of
[CONSOLIDATION_PLAN_2026_09.md](CONSOLIDATION_PLAN_2026_09.md), whose "Cleanup
and backend retirement" row carries the cleanup's PRs, and each PR's entry in
[CHANGELOG.md](../CHANGELOG.md) (the one-landing-record rule of
[README.md](README.md#conventions), since cleanup CU-17). The cleanup plan's §3.1
keeps the cleanup's records up to CU-17 as its history. This section's landing
narrative and its "Landed on `main`" table (#528 .. #591, with the CI
measurements of most PRs from #546 on), as they stood before CU-17, are at
commit `ace8112`: `git show ace8112:docs/NEXT_STEPS.md`.

In order: 0.3.9 (`20ab100`) is the clean base release (D-D21), and
Stable-Baselines3 is the only training backend (D-D17); the deferred cleanup
(the cleanup plan's §3.1 item 5) comes before consolidation PR-8..PR-15
([section 4](#4-consolidation-the-remaining-prs)) and before the gait plan's
code PRs; the training sessions are [section 3](#3-recommended-training-sessions).

*2026-11-27, after #703 (its landing is recorded where the first paragraph
of this section says): #703's revision of all seven plants
(`configs/plant_versions.toml` note 24, decision D-D59; the notes of
2026-11-23 below) strands every checkpoint of every model, so section 2
lists no run on any model's current plant. Section 3's note of this date
gives each model's next sessions (decision D-D78), and the open choices
that the maintainer's decisions of 2026-11-26 left head
[section 7](#7-open-questions-and-risks).*

*2026-12-10 (decision D-D82, the rename's second change): the behaviors
took their role names. Type `BEHAVIOR = "hold"` (was `"stance"`),
`"recover"` (unchanged) or `"locomote"` (was `"walk"`); the stage ids are
`hold`, `recover` and `locomote` (were `stance`, `recovery` and
`locomotion`), the configs `hold.toml`, `recover.toml` and `locomote.toml`,
the run folders `01_hold`, `02_recover` and `03_locomote` (`02_locomote`
without a recover stage), and the gate kinds `hold_quality/v1`, `/v2`,
`hold_quality_heading/v1` and `recover_quality/v1`; the old names are
refused with a pointer to the new ones. Start a new run (`RUN_ID = ""`): a
run started before this change does not resume, re-enter or serve as
`TRUNK_FROM`, because its folders and `ancestors/` records are named with
retired ids, which no reader resolves (the notebook says why), a stage that
declared a renamed gate kind recorded it, and the recover stages' task
digests moved. Nothing on Drive is migrated or renamed. The sessions
running on 2026-12-07 had finished before the change (the maintainer,
2026-12-10). This file's current text uses the new names for the
behaviors, their stages and their gates; where sections 2 and 3 and the
dated notes record the old names and digests they give them as they were
then, and a file they name by its old name is at commit `d847cc7`, the
tree before the rename (`git show d847cc7:<path>`). Section 3's steps of
2026-11-27, all still to be carried out (the maintainer, 2026-12-10), use
the new names, and its note of this date names the digests that moved.*

*2026-12-10 (decision D-D82, the rename's third change): the hold reports
and their keys took the hold name. The reports are `hold_gate_report.*`,
`hold_heading_report.*`, `hold_panel_selected.csv`,
`hold_heading_panel_selected.csv`, `hold_gate_probe_*` and
`hold_heading_probe.*`, with the schema ids `mesozoic.hold-gate-report/v7`
(v1 and every probe), `/v6` (v2), `mesozoic.hold-heading-report/v3` and
`mesozoic.hold-heading-probe/v2`; the `[curriculum]` keys are
`min_clean_hold_lcb`, `hold_report_episodes` and `hold_probe_*` (were
`min_clean_stance_lcb`, `stance_report_episodes` and `stance_probe_*`),
values unchanged; the old names are refused with a pointer to the new ones.
Start a new run (`RUN_ID = ""`): a run started after the second change
(2026-12-10 17:19 UTC) and before this one holds its hold reports under the
old names and records the old keys, so it does not resume, re-enter or serve
as `TRUNK_FROM` (the notebook names each old file and key). Nothing on Drive
is migrated or renamed. No session started after the second change was still
running when this change was made (the maintainer, 2026-12-15). Where
sections 2 and 3 and the dated notes name `stance_gate_report.*`,
`stance_heading_report.*`, `stance_gate_probe_*` or the old keys, they give
them as they were then. The T. rex hold gate digest moved to `6ebb324c`
(section 3's notes on decision D-D82's third change).*

The gait audit of 2026-09-28
([investigations/GAIT_AUDIT_2026_09.md](investigations/GAIT_AUDIT_2026_09.md))
replayed every certified node on Drive: three of the five certified walkers
hop on both feet (trex `20260914_123816` and `20260925_033501`,
compsognathus_robot `20260924_031815`), and only compsognathus
`20260921_203149` walks and velociraptor `20260922_125248` runs; the
zero-action statue passes every hold gate; the robot's touch sensors count
sole-on-sole contact as floor support; and the in-progress dibothrosuchus
re-run `20260928_012318` is, at 4.3M, a three-legged skid its gate would pass.
No locomote gate read a foot contact then; since D-D61 and D-D62 (2026-11-23
and 2026-11-24) every locomote stage's `command_tracking/v1` gate judges each cruise
episode's floor-truth footfalls through its gait clause, at provisional bars.
[GAIT_QUALITY_PLAN_2026_09.md](GAIT_QUALITY_PLAN_2026_09.md) proposes the fix
(floor-truth gait measurement, per-episode gait gates, per-species reward
revisions) and puts all of its code after the 0.3.9 cut and, by the
maintainer's choice of 2026-10-02, after the deferred cleanup; every one of
its decisions (GQ-1..GQ-18) is open. The audit and the plan came with the plan's
docs-only PR-G0, outside D-D21's gate. *2026-10-06: the maintainer took GQ-6 (a)
and GQ-7 (a) for stance only, as D-D23: the floor-truth stance gate
`stance_quality/v2` is registered, with the stance part of the gait library,
and no stage declares it; the 2026-10 stance-hack audit
([investigations/STANCE_HACK_AUDIT_2026_10.md](investigations/STANCE_HACK_AUDIT_2026_10.md))
found no current stance node standing as its statue does, the T-Rex seed-42
stance included (the gait plan's §11).* *2026-10-06: the maintainer also took
D-D24: T-Rex physics r8 (the hip-roll servos sized for the plant's mass), a
revised T-Rex stance task and the T-Rex stance on `stance_quality/v2` (the gait
plan's §12), which strands every T-Rex checkpoint; section 2's T-Rex rows say
so, and the next T-Rex session is a fresh stance.* *2026-10-06: and D-D25:
velociraptor physics r3 (leg springs anchored at the stance, a flat-footed
keyframe with a gravity preload, the whole foot's touch sensors), its exit
from the frozen MJX core as SB3-only, a revised velociraptor stance task and
the velociraptor stance on `stance_quality/v2` (the gait plan's §13), which
strands every velociraptor checkpoint; section 2's velociraptor rows say so,
and the next velociraptor session is a fresh stance.* *2026-10-07: the first
two r8 T-Rex stances, `20261006_185343` (seed 42) and `20261006_185704` (seed
44), both fail `stance_quality/v2` (a two-foot micro-hop; a settle stomp with
a few-percent whole-episode hop mode), and the maintainer took D-D27: the
T-Rex stance follow-up on the unchanged plant (reward terms that price the
settle re-seat, impacts, flight and raw-command chatter, `log_std_init =
-1.5`, an opt-in hop watch, four gate keys and a report-only heading probe;
the gait plan's §14 and the stance-hack audit's §9); section 2 lists both
runs, and the next T-Rex session is again a fresh stance, on the D-D27
task. The same day D-D28 added a pad centre-of-pressure bar to the T-Rex
stance block (`max_sole_cop_fore_aft` 0.80), which refuses seed 44's left
foot on its pad's front edge; the task does not move, and the next T-Rex
stance waits for the heading-free observations the maintainer chose that day
(section 3's T-Rex status).* *2026-10-07: and D-D26 the same day: anatomical
compsognathus physics r2 (the tail's mass at one density, a metatarsus that
clears the floor, digit II medial on both feet, toe-joint armature against a
numerical heel chatter) with a soft-cubic leg interface (policy interface
r3), a revised compsognathus stance task and the compsognathus stance on
`stance_quality/v2` (the gait plan's §16), which strands every anatomical
compsognathus checkpoint, the walker `20260921_203149` included; section 2's
compsognathus rows say so, and the next compsognathus session is a fresh
stance. The robot is unchanged.* *2026-10-11: the maintainer took D-D29:
T-Rex physics r9 (an elliptic friction cone, so every world heading is
physically identical; the policy interface and visual layer are unchanged),
which strands every T-Rex physics-r8 checkpoint; section 2's two r8 T-Rex rows
say so, and the next T-Rex session is the first heading-free stance, on
physics r9.* *2026-10-11: and D-D30: the same elliptic cone on the
velociraptor (physics r4), the brachiosaurus (r5) and the dibothrosuchus
(r2), one friction model for every species (no policy interface or visual
layer moves), which strands every velociraptor physics-r3 checkpoint (the
6M stances `20261007_132051` and `20261009_155731`, the nine velociraptor
reward pilots of #608 and any velociraptor run in progress on r3) and every
dibothrosuchus physics-r1 checkpoint (`20260923_020654`'s statue-level
stance and the re-run `20260928_012318`); nothing trained on brachiosaurus
r4. Section 2's dibothrosuchus row and section 3's sessions 4 and 5 say so;
the next velociraptor session trains on r4.* *2026-10-11: and D-D31:
heading-free observations for the T-Rex (policy interface r14) and the
anatomical compsognathus (r4), `configs/plant_versions.toml` note 18, which
strands every T-Rex r13 and compsognathus r3 checkpoint; the next stance of
either species trains on them (section 3).* *2026-10-11: and D-D33: the
species are named by their binomial (`velociraptor_mongoliensis`,
`tyrannosaurus_rex`, `brachiosaurus_altithorax`, `dibothrosuchus_elaphros`,
`compsognathus_longipes`) and every model is the pair (species, embodiment),
`anatomical` or `robot`, so the robot is the `robot` embodiment of
`compsognathus_longipes` ([SPECIES_NAMING.md](SPECIES_NAMING.md)); the
notebook selects `SPECIES` and `EMBODIMENT`, and new runs write
`logs/<species>/<embodiment>/`. Its policy-interface revision +1 on all six
plants of that date (names only, `configs/plant_versions.toml` note 19; the
Allosaurus, the seventh model, came later, with #681) strands every
checkpoint, and runs recorded under the old IDs stop resolving, so the next
session of every model is a fresh stance; sections 2 and 3 keep each run's
Drive directory as recorded.* *2026-10-25: the maintainer took D-D44: T-Rex
physics r10 (the three tail pitch springs preloaded, so the passive tail holds
level; the policy interface and visual layer are unchanged), with the stance's
tail target re-centred on it, which strands every T-Rex physics-r9 checkpoint,
the stance screens' runs and walking pilot 2's parent included; the next T-Rex
session is a fresh stance on physics r10, under criteria the maintainer
approves first (section 3).* *2026-11-06: the maintainer decided to apply the T. rex's stance
lessons to the velociraptor (no decision id yet: the next records change numbers
it, as D-D67 on 2026-11-27). Its observation is heading-free (policy
interface r12 → r13, `configs/plant_versions.toml` note 21), its stance
certifies under the six-heading certificate with the T. rex's D-D27 rails and
`certification_seeds = 2`, it starts at action std 0.07 (its r4 statue's noise
cliff; std 1.0 before) with the entropy bonus decaying to 0 at 7M, and it
prices airborne substeps, capped floor impacts and its tail pose, with the hop
watch, a relative collapse floor and the checkpoint archive; its locomotion
stage gains a relative collapse floor and a 4M entropy anchor, its reward
unchanged. Nothing had trained on velociraptor physics r4, so no certified
checkpoint is stranded. The next velociraptor session is a fresh
`BEHAVIOR="stance"` on at least two seeds, each judged on its certificate and
re-judged on the fresh seeds 7042–7081 (`stance_gate_report.py --species
velociraptor_mongoliensis --embodiment anatomical --model … --vecnorm …
--seed 7042 --out-dir <a scratch directory>`), its final and archived
checkpoints judged as well as the handoff, before any velociraptor walk; the
order against the T. rex sessions is the maintainer's. A failed seed is
replaced by a new seed: a same-seed rerun on the same code and image
reproduced the T. rex's stance6 runs byte for byte (the phase-critic round's
OFF arm, 2026-11-02), so it is a replication check, not a second sample. The
velociraptor's evaluation runs no recorder (no box-soled foot), so no ledger
names a parked tail: trace the archived checkpoints offline
(`episode_trace_report.py --species velociraptor_mongoliensis --embodiment
anatomical --model … --vecnorm … --actuators tail`), whose per-actuator
command and `|a| >= 0.99` shares show a tail habit forming; the certificate
refuses a railed stance at judgement, as it refused the T. rex's stance6 s42
on its hop-or-fall rail. Before the first velociraptor walk, scan the trained
stance parent's noise tolerance in the locomotion env, as the T. rex's walking
pilot 3 did before choosing its log_std reset of −2.0 (a uniform `log_std` on a
grid around the parent's, seeds 3042–3081 with three noise streams, the
largest value at which 120/120 episodes stand; since 2026-11-26, D-D72,
`environments/shared/scripts/warm_start_noise_scan.py` runs this scan on a
two-pass default grid, on the walk's live command since D-D62, as a CPU
session of its own once the stance is certified and published, section 3's
note of 2026-11-27): the walk inherits
the stance's learned std, at most about 0.07 (on physics r4; about 0.10 on r5,
the 2026-11-09 note), and the T. rex's walking pilot 1 read STILL on 3/3 seeds
from a std-0.095 parent. Whether to set `[curriculum] warm_start_log_std` from
that scan is the maintainer's; never the T. rex's −2.0 here, where the r4
statue stands 0/40 at std 0.135.*
*2026-11-08: two new seeds certified the committed T-Rex stance (the
maintainer's stance-landing decision of 2026-11-06, D-D68) on `main`:
`trex_stance_r10_ltsb_s44` and `trex_stance_r10_ltsb_s43` both pass its
six-heading certificate and the fresh-seed audit, and the second's bundle
counts both (section 2). The sessions on that stance (`recover`, `walk`,
`hunt`) follow with `CRITIC_PHASE = False`; which comes first, and its trunk,
are the maintainer's (section 3).* *2026-11-09: the maintainer decided on
2026-11-08 to rebuild the velociraptor life size, of equivalent nature to the
T. rex (no decision id yet: the next records change numbers it, as D-D69 on
2026-11-27): physics r4 → r5, policy interface r13 → r14 (69 → 71 wide,
22 → 17 actions) and visual r4 → r5 (`configs/plant_versions.toml` note 22),
IGM 100/986's proportions on the T. rex's topology with a level trunk, a
separate neck and skull, welded passive arms, passive sprung toes and one
observation channel per foot touch site. Every velociraptor checkpoint is
refused and none can be widened, any r4 run of the 2026-11-06 recipe included,
and none had certified, so the velociraptor stance must be retrained on
physics r5. Its stance keeps today's terms with every statue-derived constant
re-measured on the r5 statue: it starts at action std 0.10 (`log_std_init`
−2.30, the r5 statue's noise cliff: 40/40 to σ 0.09, 38/40 at 0.10, 19/40 at
0.135), the new neck home-pose term is on, floor impacts are priced from 3.0
body weights, the statue reference is 3341.0 and `min_avg_reward` 2000, and
the walk gate is 2.1 m/s. The 2026-11-06 note's procedure stands: two seeds,
each judged on its certificate and re-judged on 7042–7081, final and archived
checkpoints judged too, offline tail traces, and the noise scan of the trained
stance in the locomotion env before the first walk (since 2026-11-26, D-D72,
the tool `warm_start_noise_scan.py`, run as a CPU session of its own once the
stance is certified and published, outside every training session; the walk
inherits a learned std of at most about 0.10 now; the T. rex's −2.0 reset, std
0.135, is one the r5 statue survives on 19/40). The next step after the body
is the port of the T. rex's LTSB stance recipe, which this change leaves out.
The velociraptor port plan of 2026-11-08 (scratch work, measured on the r4
handoffs, not committed) ranks its candidates: first, a per-site load
floor, the gate's own support statistic read as reward with load guards,
as the T. rex's centre-of-pressure band reads its gate's (on the r4
handoffs a digit-IV load-share floor separated clean from unclean episodes
at AUC 0.999, costing the statue 0.25 per episode); second, passive toes,
which r5 now builds into the plant (on r4, holding the four toe actions at
zero loaded every support geom on 40/40 and 39/40 seeds of two handoffs);
third, mirror-KL PPO, once a velociraptor mirror map is committed beside
the T. rex's (`configs/tyrannosaurus_rex/anatomical/mirror_map.json`; on r4
the mirror-symmetrised policies of two handoffs were clean on 4 and 6 more
seeds of 40, and on a third checkpoint on 3 fewer, and the plan judges that
it would not remove an offset both feet share). None of those figures is an
r5 one: each candidate is re-measured on the r5 statue first, and the order
is the maintainer's.* *2026-11-23: the maintainer took D-D59: the hunt is
removed. No manifest declares a `behavior` node now, so every chain ends at
walk, `BEHAVIOR = "hunt"` and `--target hunt` are refused naming `walk`, and
the sessions below that name a hunt (or `hunt` among a stance's sessions)
record the plan before that day; the four historical ladder summaries under
`results/` (three from March 2026 and the Brachiosaurus run of 2026-07-18),
whose last stage was a hunt, are deleted (`results/README.md` names the last commit
that holds them). Walk becomes command-driven and follow-direction is the
path after it, in later changes.* *2026-11-23, later (the same decision,
`configs/plant_versions.toml` note 24): the prey, food and course target left
every scene and every model's observation became heading-free in one
revision of all seven plants (physics, policy interface and visual), so every
checkpoint named below, certified or not, fails the plant check, cannot be
widened and cannot seed a warm start or a trunk reuse; every session below
starts from a fresh stance on the new revisions, whose statue-derived rails
were re-measured (the velociraptor stance rail 2000 → 1950, the
dibothrosuchus 1560 → 1500).* *2026-11-24 (decision D-D62): the walk is now
command-driven on all seven models: it follows a forward cruise command with
a small initial heading offset and holds a stop on about 15% of its episodes,
under the `command_tracking/v1` walk gate, whose bars are provisional and not
yet shown attainable: D-D62 (16) leaves its open risks, per-step tracking
under a gait's sway first among them, to the maintainer (KNOWN_ISSUES). A
walk session needs a stance retrained on the current interface first (its
warm start begins command-blind). The follow-direction nodes that widen the
walk are next and not built; until one exists, or a command-free walk config
is added, the terrain recipes have no parent a user can produce. The
development version is `0.4.0.dev3` from this day.* *2026-11-25 (decision
D-D63): the maintainer answered the series' open questions. For the
per-step tracking (D-D62 (16)(a)) the answer is a stride-averaged tracking
measure, in both the reward and the gate, on live-command stages only, with
a `COMMAND_PANEL_PROTOCOL` bump. It is implemented by the next decision
row, so until then the walk's bars stay provisional and the other open
risks stay open. The in-training evaluation keeps the declared end-state commands
during the cruise ramp, so candidates are ranked on the task that is
certified. The library version a run records is read from the checkout's
`pyproject.toml` first. Result-summary schema 2 is retired. The T. rex
policy probe keeps 9 of its 10 bank rows. The SB3 notebook review
([reviews/SB3_NOTEBOOK_REVIEW_2026_11.md](reviews/SB3_NOTEBOOK_REVIEW_2026_11.md)) is committed with
its status of this day; triaging its 110 open findings into KNOWN_ISSUES is pending, after the
stride-averaged tracking lands.* *2026-11-26 (decision D-D64): the stride-averaged tracking has
landed. Each walk declares `[commands] tracking_window_s`, about one stride (0.70-1.50 s), and at
a moving command the tracking term and the gate's in-tolerance test read a trailing boxcar mean
over it, under the panel protocol `command_panel/v2`, which refuses v1 reports and records. Under
a command it matches, every reference walk now clears the in-tolerance fraction and the speed
ratio: the brachiosaurus and dibothrosuchus references pass the whole walk gate, and the T. rex and
Allosaurus fail heading_settle on their scripted starts; the statue still fails every walk. The bars
stay provisional and no controller has passed a committed walk panel (KNOWN_ISSUES). Every walk's
task digest moved, so a walk session trains a walk afresh; the T. rex walk's collapse floor is
2.16 x 1248.7 (D-D62 (15), as D-D64 reads it). The review triage the previous note deferred is
no longer waiting on it.* *2026-11-26 (decision D-D65): the maintainer answered D-D64's open
questions. The collapse floor's walker is now measured on the matched basis on every model, so the
brachiosaurus and dibothrosuchus walks' floors are raised from the absolute 100 to 1.20 x 2359.7 =
2831.6 and 1.31 x 2286.0 = 2994.7; on those walks a standing plateau no longer arms the backstop.
`longest_stop_s` stays report-only until the pilot, D-D64's window design is accepted as recorded,
and the notebook review's 110 open findings are folded into KNOWN_ISSUES next.* *2026-11-26
(decision D-D65 (4), done): the SB3 notebook review is folded into KNOWN_ISSUES. Re-checked on
this day's tree, no finding changed status (11 addressed, 20 moot, 110 open), and the 110 open
ones are carried by 52 new entries and 8 amendments, each naming its ids; the review's addendum
"Folded on 2026-11-26" records the counts and the amendments. The triage the 2026-11-25 note left
pending is done.* *2026-11-26 (decision D-D66): the maintainer answered D-D65's four open
questions; no code changes. The dibothrosuchus walk keeps its floor fraction 1.31, not 1.32; a
walk that tracks no committed command is accepted as within D-D65's trade;
`collapse_drop_fraction` stays 0.5 and D-D64 (11)'s start overshoot uncharged, both to be decided
after the pilot. At 0.5 a return to standing after a matched reference walk stops the run on 27.4%
of seeds on the T. rex, 84.7% on the velociraptor and 15.1% on the dibothrosuchus (17.2% with each
run's own episodes fixed), never on the brachiosaurus.* Section 2 labels each audited node except
the in-training dibothrosuchus re-run, which section 3's session-4 row describes, and the plan's
§10 holds a prompt for continuing the gait work in a fresh session.

The notebook ([notebooks/sb3_training.ipynb](../notebooks/sb3_training.ipynb)) is the one SB3 training
notebook; the consolidation plan's §4 maps its cells. Its sizes from consolidation PR-3 on are in the
consolidation plan's status table, the CHANGELOG or the cleanup plan's §3.1; the earlier ones (at `22c1fc8` and
after the 2026-09-19 loader change) are in section 1 at `ace8112`.

Configuration-cell defaults:
`BEHAVIOR = "hold"`, the default since decision D-D79 and named `"stance"`
until decision D-D82 (D-D79, 2026-11-28: one behavior a
session; `"auto"`, the model's last deliverable, locomote on every model since
decision D-D59, was removed and is refused; dropdown: `hold`, `recover`,
`locomote`, stage ids by free input; `hunt` is refused since D-D59, naming
`locomote` (`walk` until D-D82); the eleven
direction/terrain values leave with the PR-12 slice;
`recover`, hold then push recovery on the T-Rex and both Compsognathus
models, since decision D-D35, before which `stand` meant that chain there;
`hold`, the hold stage alone on every model, labelled `stand` until
decision D-D38 and `stance` until decision D-D82, each refused naming `hold`;
`locomote`, hold then locomote, labelled `walk` until decision D-D82, which
refuses `walk` naming `locomote`),
`TRUNK_FROM = "auto"`, `RETRAIN_FROM = ""`, `RUN_LABEL = ""`, `RUN_ID = ""`
(a configuration-cell knob since consolidation PR-14a), `RUN_KIND = "certify"`
(since 2026-11-24; `"screen"` writes a screen or pilot under `<algo>_screen/`),
`SEED = 42`. The knobs the
consolidation retired are named in the CHANGELOG entries of PR-4, PR-5, the PR-12
slice and PR-14a.

### The pilot pipeline (#540/#541) — exists, evaluation-only

The direction/terrain pilots are a second pipeline beside every canonical concept; the KNOWN_ISSUES entry
"the direction/terrain pilots are a second pipeline" ([KNOWN_ISSUES.md](KNOWN_ISSUES.md)) lists its parts, and
the consolidation folds them back. No pilot output is on Drive: nothing was trained beyond 4,096-step smoke runs
([CLEANUP_PLAN_2026_09.md](CLEANUP_PLAN_2026_09.md) §5.2). A pilot runs from the command line only
(`python -m environments.shared.train_behaviors`, D-D13) with an explicit `--checkpoint` / `--vecnormalize`
pair in every load mode and for evaluation; guide:
[TRAIN_DIRECTION_AND_TERRAIN.md](TRAIN_DIRECTION_AND_TERRAIN.md). Under D-D9 any pilot bundle is
evaluation-only; none is a training parent.

### The consolidation (PR-3 .. PR-15): released 2026-09-20, notebook-first

The 2026-09-17 review produced a fifteen-PR sequence folding the pilot pipeline
back into the recipes machinery ([section 4](#4-consolidation-the-remaining-prs)).
On 2026-09-20 the maintainer released the sequence with a **notebook-first order**
(decision D-D13): PR-3, then PR-4 and PR-5, then PR-6, then a notebook-only
slice of PR-12 (the mode switch, the `BEHAVIOR_*` knobs, the direction/terrain
cells and guard sites and `behavior_notebook.py` go; `train_behaviors.py` stays
CLI-only until the rest of PR-12, after PR-11), then PR-14 (split on 2026-09-24
into PR-14a, PR-14b and PR-14c, decision D-D15), then PR-7 .. PR-11, the rest of
PR-12, PR-13 and PR-15, with the training sessions in parallel (G3). On
2026-10-02 the maintainer chose to finish the deferred cleanup before PR-8 (the
cleanup plan's §3.1 item 5). Which of these PRs have landed is in the
consolidation plan's status table (above); the decisions are recorded where
[section 5](#5-decisions-taken-2026-09-17) points.

### The final goal and the goal decisions

The target behavior is **every species follows a direction on difficult
terrain**. The maintainer fixed its shape on 2026-09-17:

- **G1** chain shape `walk -> follow_direction` (full command set on flat ground)
  `-> follow_direction_difficult_terrain` (the target deliverable); a commands-free
  `difficult_terrain` node stays as an optional diagnostic sibling; recipe label
  `follow` resolves to the deepest deliverable; `follow_direction_speed` is folded
  into `follow_direction`; three new stage files per species; the final node is
  SB3-only (MJX fails closed on live commands and has no terrain). Amended by
  D-D17 (cleanup PR-B): nothing trains on MJX any more, so every node is SB3-only.
- **G2** command set = heading, speed (half to full cruise), stops and restarts,
  switching every few seconds (the pilots' combined recipe).
- **G3** walker sessions start now on the current notebook, T-Rex first (its r13
  chain `20260914_123816` is selected automatically), the other five species one
  at a time, in parallel with the consolidation PRs.
- **G4** the first `terrain_command/v1` gate adopts the pilots' certificate
  thresholds (20 episodes per terrain family, 20 s minimum horizon, survival LCB
  0.80, success LCB 0.60, tracking and settle fractions 0.60), to be tightened
  after the first certified species.

Every follow/terrain node needs a certified locomote ancestor at the current
policy interface (r13 for T-Rex; r3 / r11 / r8 / r7 / r2 for compsognathus /
velociraptor / brachiosaurus / dibothrosuchus / the Compsognathus robot; the
velociraptor's r10 → r11 is D-D25's and the compsognathus's r2 → r3
D-D26's), so the
walker sessions of [section 3](#3-recommended-training-sessions) come before any
of it.

---

## 2. Certified checkpoints on Drive

Drive layout `mesozoic-labs/logs/<old id>/<algo>/<run>/` before decision
D-D33, where `<old id>` is a species id that decision retired (`trex`, as in
the first column below), and `logs/<species>/<embodiment>/<algo>/<run>/`
since, with screens and pilots under `<algo>_screen/` (from 2026-11-24),
quick tests under `<algo>_quick_test/`, and each model's derived run reports
and `reports/INDEX.md` beside the run trees (#705);
[DRIVE_LAYOUT.md](DRIVE_LAYOUT.md) maps the whole tree. Surveyed 2026-09-17
and updated with the section 3 session runs since.
Plant identities at `22c1fc8` (revisions from `configs/plant_versions.toml`,
dimensions from the generated plant manifest; policy interface / physics /
obs): T-Rex r13 / 7 / 64, compsognathus r2 / 1 / 56, velociraptor r10 / 2 / 70,
brachiosaurus r8 / 4 / 86, dibothrosuchus r7 / 1 / 80, the Compsognathus robot
r2 / 1 / 46. Reuse is decided per node from
`gate_verdict.json`, `task_fingerprint.json`, `plant_identity.json` and
`stage_config.json` (rules 1–7 in `environments/shared/ancestors.py`), never from
run-level summaries. A cell ending "gait audit 2026-09-28: …" gives, in plain
words, what the 2026-09-28 replays show that node doing
([investigations/GAIT_AUDIT_2026_09.md](investigations/GAIT_AUDIT_2026_09.md)
§4); the label changes no certification fact, and a verdict still certifies
only what its gate checks (no locomote gate read a foot contact then; since
D-D61 and D-D62 the locomote gate's gait clause does).
*2026-10-06: T-Rex is physics r8 since D-D24, so the plant contract refuses every
T-Rex run below (physics r7) and none is reused; each T-Rex row ends with a dated
"stranded by physics r8" note, and its facts are as they were.*
*2026-10-06: velociraptor is physics r3 and policy interface r11 since D-D25,
so the plant contract refuses every velociraptor run below and none is
reused; each velociraptor row ends with a dated "stranded by physics r3"
note, and its facts are as they were.*
*2026-10-07: the anatomical compsognathus is physics r2 and policy interface
r3 since D-D26, so the plant contract refuses every compsognathus run below
and none is reused; each compsognathus row ends with a dated "stranded by
physics r2" note, and its facts are as they were. the Compsognathus robot is
unchanged and its row stands.*
*2026-10-11: T-Rex is physics r9 since D-D29, so the plant contract also
refuses the two physics-r8 T-Rex runs below; each ends with a dated "stranded
by physics r9" note.*
*2026-10-11: and since D-D30 the velociraptor is physics r4, the
brachiosaurus r5 and the dibothrosuchus r2, so the plant contract refuses
the dibothrosuchus run below, whose row ends with a dated "stranded by
physics r2" note; the velociraptor and brachiosaurus rows were stranded
already. The velociraptor physics-r3 stances and pilots are in the
[pilot findings](investigations/STANCE_REWARD_PILOT_FINDINGS_2026_10.md),
not in this table; they are stranded too.*
*2026-10-11: and since D-D33 every plant's policy interface moved (note 19), so
the plant contract refuses every run below and none is reused; the first
column is each run's Drive species directory, named by the ID of its date.*
*2026-10-25: and since D-D44 the T-Rex is physics r10 (note 20), which would
strand the T-Rex runs below again; they were stranded already.*
*2026-11-09: and since the maintainer's decision of 2026-11-08 the
velociraptor is physics r5 (note 22), which would strand the velociraptor
runs below again; they were stranded already.*
*2026-11-21: and since T. rex physics r11 (#680;
`configs/plant_versions.toml`, the T. rex hindlimb note above
`[plants.tyrannosaurus_rex.anatomical]`) the plant contract refuses the
T. rex runs below again, the two certified r10 runs
`trex_stance_r10_ltsb_s44` and `trex_stance_r10_ltsb_s43` included, so
neither is a trunk now. The other anatomical models' plants were revised
in November too (section 3's note of 2026-11-27). The first r11 T. rex
stances, of 2026-11-21, are in that note, not in this table.*
*2026-11-23: and since the revision of all seven plants (decision D-D59,
`configs/plant_versions.toml` note 24, #703) the plant contract refuses
every run below and every earlier run of every model, the r11 T. rex
stances of 2026-11-21 included.*

| Drive species directory | Run id | Seed | Interface | Stance | Locomotion | What it needs next |
|---|---|---|---|---|---|---|
| trex | `20260914_123816` | 42 | r13 (commit `35dd44c`) | **PASS** — `01_stance`, 11,001,856 steps, 13h13m, final eval 3460.6 ± 19.2, `gate_verdict.json` judged 2026-09-15 01:57 UTC, `gate_sha256 ff2494ba…`, handoff `robust_best_model.zip`; gait audit 2026-09-28: a quiet, wide two-footed stance, the only clean one of the six certified stances | **PASS** — `03_locomotion`, 8,011,776 steps, 8h46m, 1.07 m/s, mean length 1000, reward 1940.8, verdict 2026-09-15 11:39 UTC, `gate_sha256 02602cb0…`, `task_sha256 31383192…`; gait audit 2026-09-28: two-footed hop, not a walk | Nothing for the two-seed bar: the second stance seed is `20260920_010912` (seed 44, certified 2026-09-20), whose bundle counts this run (replication 2 of 2). Its own run-level records stay stance-only (bundle `complete` under a stance target, replication 1): a complete bundle is immutable and not rebuilt in place ([RESULT_BUNDLES.md](RESULT_BUNDLES.md)), and reuse reads the per-node files, so nothing depends on them. A recovery node on this run's stance would be a `BEHAVIOR="stand"` session under `TRUNK_FROM = "20260914_123816"` (`"auto"` now picks the newer seed-44 run for a stand or walk session, whose chain consults stance alone; optional: the seed-44 run already certified recovery at r13); follow nodes once PR-11 exists *Stranded by physics r8 (2026-10-06, D-D24): the plant contract refuses this run's checkpoints, so no node of it is reused; the T-Rex stance retrains on r8 under `stance_quality/v2`, on which this stance scores 0/40 (replayed on r7), and the walker after it.* |
| trex | `20260915_160239` | 43 | r13 (`35dd44c`) | **FAIL** — `01_stance` only, 11M steps (13h17m), final eval 3209.7 ± 284.3, best 3335.1; the 40-episode panel failed unsupported duty (mean 0.0323, UCB 0.0350, rail 0.02), reward and full-horizon passed; provenance `certified false`, `provisional true` | none | Nothing; a measured deficit, kept as history *Stranded by physics r8 (2026-10-06, D-D24): the plant contract refuses this run's checkpoints, so no node of it is reused; history either way.* |
| trex | `20260920_010912` | 44 | r13 (commit `ac409f8`), widened from `20260815_205206` (r11, gap 2) by `widen_checkpoint/v1` | **PASS** — `01_stance`, judged 2026-09-20 01:15 UTC by `generate_stage_artifacts` on the widened handoff `robust_best_model.zip` (`checkpoint_sha256 7f4284ad…`, inherited 10,000,000 steps, no training here): panel reward 3408.3 ± 88.5, full-horizon 1.0000, duty 0.0069, UCB 0.0117, 40 episodes seeds 3042–3081, identical to the r11 certificate; final eval 3418.22 ± 87.88; `gate_sha256 ff2494ba…`, `task_sha256 82528a2e…` (= the seed-42 run's stance digest); gait audit 2026-09-28: quiet in 34 of 40 episodes, two-footed hops to rebalance in the other 6 | none; **recovery PASS** instead — `02_recovery`, 3,006,464 steps, 3h30m (2026-09-20 21:42 → 2026-09-21 01:12 UTC, the in-place continuation), 28/40 panel successes (Clopper-Pearson one-sided LCB 0.56 ≥ 0.30), paired success delta against the 0/40 statue null 0.70 (Student-t one-sided LCB 0.58 ≥ 0.20), 140/155 pushes recovered, 34/40 full horizon, panel reward 2925.4 ± 404.8; training final eval 2911.16 ± 556.35, best eval 3031.38 ± 159.07 at 2.9M; verdict 2026-09-21 01:16 UTC, `gate_sha256 a27ce071…`, `task_sha256 2c6f4a47…`, checkpoint `a8e41b98…`; gait audit 2026-09-28 (recovery): keeps its posture after pushes but answers forward pushes with two-footed hops | Nothing: its stance is the parent of the seed-44 walker `20260925_033501` (next row, session 7, a fresh run; not in place, because this run's bundle is `complete` and a complete bundle is immutable); otherwise nothing: bundle `complete` (written after the recovery verdict), stance deliverable `certified true, provisional false`, `replication count 2` (`20260920_010912` seed 44, `20260914_123816` seed 42), recovery certified at replication 1 *Stranded by physics r8 (2026-10-06, D-D24): the plant contract refuses this run's checkpoints, so no node of it is reused; this stance (0/40 under `stance_quality/v2`, replayed on r7) and its recovery retrain on r8, and the recovery re-freezes its `gate_resolution.json` on the new stance.* |
| trex | `20260815_205206` | 44 | r11 (legacy `stage1/` + `stage2/`) | PASS on `stance_gate_report.txt`: reward 3408.3 ± 88.5, full-horizon 1.0000, duty 0.0069, UCB 0.0117, 40 episodes seeds 3042–3081; **no `gate_verdict.json`**; `stage1/` holds `stage_config.json` (run block) and `models/` | not certified | Nothing: widened to r13 and re-paneled as `20260920_010912` (session 1, 2026-09-20) *Stranded by physics r8 (2026-10-06, D-D24): the plant contract refuses this run's checkpoints, so no node of it is reused; already superseded by its widened copy.* |
| trex | `20260810_145546` | 42 | r11 (legacy `stage1/2/3`) | PASS on the 2026-08 records; no `gate_verdict.json` in `stage1` | not certified | Nothing: seed 42 is already certified at r13 by `20260914_123816`; the template note's Session 1 (widen this run) is superseded *Stranded by physics r8 (2026-10-06, D-D24): the plant contract refuses this run's checkpoints, so no node of it is reused; already superseded.* |
| trex | `20261006_185343` | 42 | r13, physics r8 (commit `7b8b5d1`) | **FAIL** — `01_stance` under `stance_quality/v2`, 11,001,856 steps, 14h55m, final eval 3015.04 ± 4.54; panel (seeds 3042–3081) clean on 0/40, bound 0.000, reward 3012.1 ± 7.2, every episode failing support, touchdowns, saturation and both settle bars; 0/40 again on the fresh seeds 7042–7081; judged 2026-10-07 09:58 UTC, `gate_sha256 3571f209…`, `task_sha256 6da0b7dd…`, handoff `robust_best_model.zip` (`checkpoint_sha256 2053f487…`, the 10.8M checkpoint); a 12.5 Hz two-foot micro-hop on raw ±1 commands that also steers to an absolute heading of about −45°; provenance `certified false`, `provisional true` | none (the run has no `02_recovery`) | Nothing: a measured failure, kept as history ([stance-hack audit](investigations/STANCE_HACK_AUDIT_2026_10.md) §9). *Not reused since D-D27 (2026-10-07): the T-Rex `task_sha256` and stance `gate_sha256` moved; the checkpoints still load on the unchanged plant.* *Stranded by physics r9 (2026-10-11, D-D29): the plant contract now refuses its checkpoints too.* |
| trex | `20261006_185704` | 44 | r13, physics r8 (commit `7b8b5d1`) | **FAIL** — `01_stance` under `stance_quality/v2`, 11,001,856 steps, 15h46m, final eval 3760.58 ± 86.96, best 3778.59 ± 9.82 at 10.35M; panel clean on 13/40, bound 0.204, reward 3772.7 ± 17.7 (settle peak over 1.5 BW on 27 episodes, settle airborne substeps on 6); 8/40, bound 0.104, on the fresh seeds 7042–7081; judged 2026-10-07 10:53 UTC, `gate_sha256 3571f209…`, `task_sha256 6da0b7dd…`, handoff `robust_best_model.zip` (`checkpoint_sha256 d320d274…`, the 10.35M best); stands like the statue after a settle stomp that re-seats its feet, hops for the whole episode on about 4% of resets, stands only near its training heading; provenance provisional, not certified | none (the run has no `02_recovery`) | Nothing: a measured failure, kept as history (the audit's §9). *Not reused since D-D27 (2026-10-07): the T-Rex `task_sha256` and stance `gate_sha256` moved; the checkpoints still load on the unchanged plant.* *Stranded by physics r9 (2026-10-11, D-D29): the plant contract now refuses its checkpoints too.* |
| tyrannosaurus_rex | `trex_stance_r10_ltsb_s44` | 44 | r15, physics r10 (commit `820dbda`, clean) | **PASS** — `01_stance` under `stance_quality_heading/v1`, the committed stance with `CRITIC_PHASE = True` (`hyperparameters_sha256 c64211e8…`, mirror-KL), 12,001,280 steps, 23h06m55s on a Colab L4 (launched 2026-11-07 03:24 UTC), final eval 4484.94 ± 19.48, best 4495.51 ± 17.16 at 3.9M; certificate (seeds 3042–3081, six headings) clean on 40/40 seeds at every heading, bound 0.928, statue reward min 4470.4; judged 2026-11-08 03:04 UTC, `gate_sha256 d26c34e6…`, `task_sha256 1e5964b6…`, handoff `robust_best_model.zip` (`checkpoint_sha256 460245a6…`, the 10.85M checkpoint, `01_stance/handoff_in_training.json`); 40/40 at every heading again on the fresh seeds 7042–7081 (bound 0.928, reward 4487.1 against the statue's 4467.7); hop watch not tripped (no `hop_watch.json`; unsupported duty 0.0 at every evaluation); bundle `complete` (03:19 UTC), provenance `certified true`, `provisional true`, replication 1 | none (stance target) | Nothing for the two-seed bar: `trex_stance_r10_ltsb_s43` (next row) counts this run (replication 2 of 2). Its own bundle, published before that run was judged, stays at replication 1 (the 2026-11-08 note below). A trunk for the T-Rex sessions on the certified stance (`recover`, `walk`, `hunt`, with `CRITIC_PHASE = False`; section 3): `TRUNK_FROM = "auto"` would pick this run on the tie with the next row, the greater directory name (inferred from `select_trunk`, not run) |
| tyrannosaurus_rex | `trex_stance_r10_ltsb_s43` | 43 | r15, physics r10 (commit `820dbda`, clean) | **PASS** — `01_stance` under `stance_quality_heading/v1`, the same recipe, 12,001,280 steps, 23h28m58s on a Colab L4 (launched 2026-11-07 03:23 UTC), final eval 4464.98 ± 45.45, best 4493.05 ± 22.85 at 7.95M; the session stopped after the final save and evaluations (2026-11-08 02:56–02:59 UTC), before the certificate, most likely at Colab's ~24 h cap (inferred: nothing was written after 02:59:34 UTC), and the run was resumed in place at 03:47:57 UTC with `RESUME_STAGE = "stance"`, which trained nothing ("Nothing to resume") and judged the stage; certificate clean on 40/40 seeds at every heading, bound 0.928, statue reward min 4470.4; judged 2026-11-08 04:21 UTC, `gate_sha256 d26c34e6…`, `task_sha256 1e5964b6…`, handoff `robust_best_model.zip` (`checkpoint_sha256 a86e968f…`, the 11.35M checkpoint); 40/40 at every heading again on the fresh seeds 7042–7081 (bound 0.928, reward 4480.7 against 4467.7); hop watch not tripped; bundle `complete` (04:36 UTC): stance deliverable `certified true, provisional false, replication count 2` (`trex_stance_r10_ltsb_s43` seed 43, `trex_stance_r10_ltsb_s44` seed 44) | none (stance target) | Nothing: the two-seed bar is met (the 2026-11-08 note below). A trunk for the same sessions; `TRUNK_FROM = "trex_stance_r10_ltsb_s43"` pins it |
| compsognathus | `20260909_162812` | 42 | r1 (obs 53, commit `9557e97`) | PASS on `stance_gate_report.txt`: reward 2801.6 ± 51.2, full-horizon 1.0000, duty 0.0131, UCB 0.0141, 40 episodes seeds 3042–3081; **no `gate_verdict.json`**; run block seed 42, n_envs 4, 11,000,000 steps; `physics_sha256 08a5fbf7…` unchanged at r2 | none | Nothing: widened to r2 and re-paneled as `20260921_203149` (session 2, 2026-09-21); stays on the log tree as history *Stranded by physics r2 (2026-10-07, D-D26): the plant contract refuses this run's checkpoints, so no node of it is reused; history either way.* |
| compsognathus | `20260921_203149` | 42 | r2 (obs 56, commit `25132fc`), widened from `20260909_162812` (r1, gap 1) by `widen_checkpoint/v1` | **PASS** — `01_stance`, judged 2026-09-21 20:38 UTC by `generate_stage_artifacts` on the widened handoff (`checkpoint_sha256 1d46747f…`, inherited `num_timesteps` 10,850,000, no training here): panel reward 2801.6 ± 51.2, full-horizon 1.0000, duty 0.0131, UCB 0.0141, 40 episodes seeds 3042–3081, identical to the r1 report; `gate_sha256 62930e3f…`, `task_sha256 19837f77…`; gait audit 2026-09-28: marches in place, not a still stance | **PASS** — `03_locomotion`, 3,002,368 steps, 3h49m, 0.34 m/s, mean length 1000, final eval 3308.6 ± 13.0, best eval 3337.16 ± 8.11 at 2.6M, verdict 2026-09-22 00:31 UTC, `gate_sha256 33e185d3…`, `task_sha256 63195040…`; gait audit 2026-09-28: a genuine alternating walk | Nothing: bundle `complete` (2026-09-22 00:31 UTC); the stance deliverable records `widened_from_run_id 20260909_162812` and a null `best_eval_reward` (the rule of #546); this is the certified compsognathus walker `TRUNK_FROM = "auto"` selects *Stranded by physics r2 (2026-10-07, D-D26): the plant contract refuses this run's checkpoints and `TRUNK_FROM = "auto"` no longer selects it; the stance-hack audit found its stance a one-toe march (§3.3), the r2 stance gate refuses it on 0/20 rolled on the r1 plant (§11), and the gait plan's GQ-11 re-panel of its walk can only run in a checkout of an earlier commit. The next compsognathus session is a fresh stance on r2, on the policy-interface revision of the heading-free-observation PR (the status note below).* |
| velociraptor | `20260723_005740` (July) | 42 | r3 (obs 67); physics r2 = current | stage1 balance 6M, 3h41m, final eval 1767, 1000-step episodes; run-level `publication_gate_passed` only, no per-node verdict; sidecar predates identity stamping | stage2 8M, 4h50m, 3.29 m/s; stage3 strike 12M | **Not a widen candidate**: seven revisions behind r10 and the crossed revisions include the reset-settling change (`plant_versions.toml` note 6). Fresh chain ran as `20260922_125248` (session 3, 2026-09-22) *Stranded by physics r3 (2026-10-06, D-D25): the plant contract refuses this run's checkpoints, so no node of it is reused; history either way.* |
| velociraptor | `20260922_125248` | 42 | r10 (commit `25132fc`); physics r2 | **PASS** — `01_stance`, 6,004,736 steps, 4h46m; certified checkpoint (30-episode selection eval) reward 1740.03 ± 301.5, mean length 970.3 ± 159.9 against the `reward_and_length/v1` rails 1050 / 950; training final eval 1666.19 ± 424.23, length 943.2; best eval 1797.43 at 4.35M; verdict 2026-09-22 17:42 UTC, `task_sha256 07d6a5af…`, checkpoint `732b5a71…`; gait audit 2026-09-28: a crouch with the feet chattering and the body sliding, not a stance (the zero-action statue passes the same gate) | **PASS** — `02_locomotion`, 8,011,776 steps, 6h30m; final eval 2683.64 ± 8.56, length 1000, 3.30 m/s; certified checkpoint 2591.88 ± 493.74, length 968.6, 3.17 m/s; best eval 2687.56 at 6.9M; verdict 2026-09-23 00:15 UTC, `task_sha256 6178a6ef…`, checkpoint `7c28eda2…`; gait audit 2026-09-28: a genuine alternating run | Nothing for the chain: bundle `complete`, both deliverables certified (replication 1 each). The stance margin is thin: the certified checkpoint clears the reward rail by 690 and the length rail by 20 steps, and the training final eval's mean length (943.2) is below the 950 rail. A second stance seed (`SEED = 43`) is the cheap check if velociraptor stance is ever declared at `certification_seeds = 2` *Stranded by physics r3 (2026-10-06, D-D25): the plant contract refuses this run's checkpoints, and the stance-hack audit found its stance a saturated crouch that chatters and slides (refused 0/40 by the stance's new `stance_quality/v2` gate, the audit's §8), so no node of it is reused, nor by `20260929_112244`, the run that reused this stance; the velociraptor stance retrains on r3 under `stance_quality/v2`, and the genuine run in its walker is re-earned from that stance.* |
| brachiosaurus | `20260717_162659` (July) | 42 | r1; physics r1 (current r5) | stage1 balance 6M, 4h24m, 1739.8 | stage2 16M, 9h48m, 1.42 m/s; stage3 food_reach 12M; gait audit 2026-09-28 (stage2): a neck-pumping asymmetric bound, not a walk | Physics digest differs, so widen is refused by construction. Fresh chain (session 5) |
| dibothrosuchus | `20260923_020654` | 42 | r7 (commit `25132fc`); physics r1 | **PASS, statue-level** — `01_stance`, 1,450,000 of 6,000,000 steps (1h00m30s), stopped by the collapse backstop; the judged `robust_best_model` is the 50k evaluation's: 2597.49 ± 1.95, length 1000, no forward motion, against the `reward_and_length/v1` rails 1560 / 950, while the run's zero-action statue scores 2598.29 ± 0.86 (40/40 full horizon; `zero_action_baseline.json` reads "FAILS — a statue clears this gate", which is why the plan's §4.8 labels this species' stance by gate kind); the training final checkpoint had collapsed to 64.43 ± 55.23, length 77.1; verdict 2026-09-23 03:09:56 UTC, `gate_sha256 4d88037e…`, `task_sha256 083e2966…`, checkpoint `1d3527cc…`; gait audit 2026-09-28: a statue, on three legs in a few episodes | **FAIL** — `02_locomotion`, 1,450,000 of 12,000,000 steps (58m22s), stopped by the same backstop; the judged `robust_best_model` (`bd32442b…`) stands still: 2249.86 ± 3.96, length 1000, 0.0012 m/s against the 0.9 m/s rail (the reward 100 and length 750 rails pass); best eval 2248.89 at 150k; after the clip release at 800k the policy lunged and fell (557.6 at 850k; 39.94 ± 32.43, length 28.2 at the stop); verdict 2026-09-23 04:09:55 UTC, `gate_sha256 30762cbb…`, `task_sha256 1e348620…`; gait audit 2026-09-28: a standing statue, paid 1997.3 of its 2249.9 by `gait_symmetry` | Re-run session 4 on a `main` that carries the backstop fix (section 3; the maintainer started it on 2026-09-28). Bundle `partial` (04:10 UTC): stance certified at replication 1, locomotion not certified. Both nodes' digests equal the current derivation (the fix moves none), so `TRUNK_FROM = "auto"` would reuse the statue-level stance `1d3527cc`: the re-run sets `RETRAIN_FROM = "stance"` *Stranded by physics r2 (2026-10-11, D-D30): the plant contract refuses this run's checkpoints, the statue-level stance included, so no node of it is reused.* |
| trex | `20260925_033501` | 44 | r13 (commit `9d729e8`); physics r7 | Reused from `20260920_010912` (`ancestors/stance`, `checkpoint_sha256 7f4284ad…`, `task_sha256 82528a2e…`) | **PASS** — `03_locomotion`, 8,011,776 steps, 8h24m (2026-09-25 03:36 → 12:03 UTC), 1.57 m/s, mean length 1000, reward 2317.5 ± 25.2 (selected checkpoint: 30 episodes, 2316.8 ± 24.4, 1.57 ± 0.03 m/s, 15.8 m), best eval 2309.7 at 8.0M; verdict 2026-09-25 12:03 UTC under the seed-42 walker's gate (`gate_sha256 02602cb0…`, `task_sha256 31383192…`), handoff `robust_best_model.zip` (`checkpoint_sha256 e6de9c92…`, the 8.0M checkpoint); bundle `complete`; gait audit 2026-09-28: the seed-42 walker's two-footed hop, faster and wider; not a walk | Nothing: a second r13 T-Rex walker seed beside `20260914_123816` (seed 42, 1.07 m/s). It walks about 1.5× faster than the T-Rex follow recipes' 1.05 m/s cruise, so the direction/terrain speed fit holds for the seed-42 walker only *Stranded by physics r8 (2026-10-06, D-D24): the plant contract refuses this run's checkpoints, so no node of it is reused; the next T-Rex walker trains on a fresh r8 stance.* |
| compsognathus_robot | `20260924_031815` | 42 | policy interface r2 (commit `03d3a54`); physics r1 | **PASS** — `01_stance`, 11,001,856 steps, 19h31m; final eval 2971.57 ± 5.62, best 2980.26 at 10.15M; `stance_quality/v1` panel (40 episodes, seeds 3042–3081) reward 2979.2 ± 4.0, full-horizon 1.0000, duty 0.0000, UCB 0.0000, bilateral support 0.9984 (statue 0.998, not gated); verdict 2026-09-24 22:57 UTC, `task_sha256 26a8ec2b…`, `gate_sha256 62930e3f…`, handoff `robust_best_model.zip` (`checkpoint_sha256 b4093e69…`); gait audit 2026-09-28: stands on the left foot with the right sole resting on it; still, but not two-footed | **PASS** — `03_locomotion`, 3,000,704 steps: about 4h19m until the Colab cap stopped it after `stage2_2800000_steps` (2026-09-24 22:58 → 2026-09-25 03:17 UTC), then the last ~200k steps in 18m34s by the RESUME cell (2026-09-28, provenance session 2 from 01:08:38 UTC, `main` = `7ae0a19`); final eval 2605.91 ± 11.91, every episode the full 1,000 steps, 0.227 ± 0.002 m/s; best eval 2625.02 ± 10.67 at 2.8M; handoff `robust_best_model.zip` (`checkpoint_sha256 dbbfb709…`) 2624.38 ± 11.12 over 30 episodes, 0.23 m/s, 4.56 m; `reward_and_length/v1` rails 500 / 900 / 0.04 m/s (20 episodes); verdict 2026-09-28 01:36 UTC by `generate_stage_artifacts`, `task_sha256 ae9b535c…`, `gate_sha256 1dd4e1bc…`; gait audit 2026-09-28: a synchronous micro-hop from that stacked stance, not a walk | Nothing: bundle `complete`, stance and locomotion certified, not provisional (replication 1 each). `provenance.json` records the resume's expected environment drift (commit `03d3a54` → `7ae0a19`, `mesozoic_labs` 0.3.8.dev0 → 0.3.9.dev0), which moves no identity. The bundle's `total_training_time` 19:49:58 counts the stance (19:31:23) and the resume (18:34) only, not the ~4h19m locomotion segment of the capped session. The maintainer's look at the locomotion video (2026-09-28) questions whether it really walks (it may hop or scoot with a staggered stance): `reward_and_length/v1` checks no foot pattern, so a gait-quality check is planned for after the cleanup ([GAIT_QUALITY_PLAN_2026_09.md](GAIT_QUALITY_PLAN_2026_09.md)); the 2026-09-28 audit found a hop (the locomotion cell) |

Verified reuse: at `22c1fc8` both nodes of `20260914_123816` carry a
`task_sha256` (stance `82528a2e…`, locomotion `31383192…`) and a `gate_sha256`
equal to the digests derived from the current stage TOMLs, so
`TRUNK_FROM = "auto"` selects this run and reuses **both** nodes for a T-Rex
session whose chain runs past locomotion (hunt; follow once PR-11 exists); the
target is never reused, so a `stand` or `walk` session consults stance alone and,
since 2026-09-20, picks the newer seed-44 run `20260920_010912` on the tie. It is
the certified r13 walker the plan's Phase C½ asked for, from a from-scratch r13
stance rather than a widened r11 one. Cosmetic staleness: its
run-level `summary.json`, `provenance.json` and `artifact_manifest.json` were
written 2026-09-15 02:08 UTC (after the stance) and never refreshed after the
locomotion verdict (11:39); `training_summary.txt` was refreshed. Reuse reads
per-node files, so nothing breaks, but the run-level records under-report the
run and cannot be rebuilt in place: a re-entry that reuses every node writes no
bundle, and `save_result_bundle` refuses to rewrite a `complete` bundle once
`03_locomotion/` has appeared after its publication (section 3).
*Stranded by physics r8 (2026-10-06, D-D24): the T-Rex `task_sha256` and stance
`gate_sha256` moved and the plant contract refuses the r7 checkpoints, so
`TRUNK_FROM = "auto"` finds no T-Rex trunk; the gait plan's §5.4 T-Rex
`TRUNK_FROM = "20260914_123816"` is no longer possible (its §12).*

T-Rex stance seed inventory at r13: seed 42 certified, seed 43 failed, seed 44
certified on 2026-09-20 by the widened run `20260920_010912`, whose bundle
(`complete`, written 2026-09-21 after the recovery verdict) records the stance
deliverable as `certified true, provisional false, replication count 2`
(`20260920_010912` seed 44 and `20260914_123816` seed 42). The
`certification_seeds = 2` bar (T-Rex stance alone declares it) is therefore met
as of 2026-09-21. The seed-42 run's own bundle still reads replication 1 (the
count is writer-recorded from the siblings' verdicts, and that `complete`
bundle cannot be rewritten in place). *Stranded by physics r8 (2026-10-06,
D-D24): on r8 no T-Rex stance has trained, so the two-seed bar starts again
from none, under `stance_quality/v2`.* *2026-10-07: the first two r8 seeds,
42 and 44, both fail v2 (the rows above), so the count is still none; the
next seeds train on the D-D27 task.* *2026-10-11: and on physics r9 (D-D29),
where no T-Rex stance has trained.* *2026-10-25: and now on physics r10 (D-D44),
where no T-Rex stance has trained; the stance screens of 2026-10-18 to
2026-10-24 trained on r9 and certified nothing.* *2026-11-06: the clause "where no
T-Rex stance has trained" no longer holds: the r10 screen runs (`stance6_r10LTSB_*`,
`stance7_r10LTSBoff_*` and `stance7_r10LTSBpc_*`) trained on r10 and passed on branch commits,
and they never count (the stance-landing decision of 2026-11-06, D-D68); the recipe of the phase-critic
three is the committed stance since that decision, and the two-seed count on `main` starts from
none.* *2026-11-08: on `main` the count is two. `trex_stance_r10_ltsb_s44`
(seed 44) and `trex_stance_r10_ltsb_s43` (seed 43) both certified the
committed stance (the rows above), and `trex_stance_r10_ltsb_s43`'s
`complete` bundle (2026-11-08 04:36 UTC) records the stance deliverable as
`certified true, provisional false, replication count 2`, so the
`certification_seeds = 2` bar is met as of 2026-11-08. The count is written
at publication from the siblings' verdicts then on Drive, and
`trex_stance_r10_ltsb_s44` published first (03:19 UTC, before the other run
was judged at 04:21 UTC), so its own bundle still reads replication 1,
`provisional true`, as the seed-42 run's does; the maintainer chose on
2026-11-08 to leave it so, and nothing on Drive changed. Reuse reads the
per-node files and trunk selection counts the replicating seeds itself, so no
reuse depends on that label. The catalog reads each bundle alone: promoted
into `results/`, `trex_stance_r10_ltsb_s44`'s own bundle would show
`1 run of 2 seeds; provisional` and `trex_stance_r10_ltsb_s43`'s
`2 runs of 2 seeds` (inferred from `environments/shared/species_catalog.py`,
not run). The bundle writer regenerates a `complete` bundle's derived
artifacts when its replication record is the only change
([RESULT_BUNDLES.md](RESULT_BUNDLES.md)), so `trex_stance_r10_ltsb_s44`'s
could be regenerated at replication 2 (inferred from
`environments/shared/reporting/bundles.py`, not run). No committed notebook
cell re-publishes a finished run, though (a session that reuses every node
writes no bundle), so that would take a hand-typed `save_run_bundle(...)` call
(still so since 2026-11-26: the notebook's publish cell, `PUBLISH_RUN = True`,
D-D73, writes a run cut off before its bundle or a `partial` one, and refuses
a `complete` one such as this). The seed-42 run's bundle stays as recorded
above: `03_locomotion/` appeared in it after its publication, so the writer
refuses to rewrite it (section 3).* *2026-11-21: on T. rex physics r11 (#680)
the count starts again from none.* *2026-11-26: the r11 stance of run
`20261121_175147` passed (as read on Drive on 2026-11-26) and was never
published.* *2026-11-27: on T. rex physics r12 (note 24, #703) the count
starts again from none. That r11 run, sealed or not, counts toward no r12
stance, and sealed with the publish cell (D-D73) it would stay one run of
two seeds, `provisional`: a record only (section 3's note of 2026-11-27).*
Nothing relies on a
`mesozoic-labs/certified` library directory.

---

## 3. Recommended training sessions

All on `main`, `notebooks/sb3_training.ipynb`, notebook defaults unless stated
(`N_ENVS = 4`, `TRUNK_FROM = "auto"`). Times are
the measured Colab wall clock of the section 2 runs or scaled from them.

*2026-11-27: the next sessions, model by model (decision D-D78, which
numbers the decisions this note cites;
[BEHAVIOR_RECIPES_PLAN.md](BEHAVIOR_RECIPES_PLAN.md) §6.2). Each model's
steps are in order; the order across models is the maintainer's (the gait
plan's GQ-17, the retrain order, is open). This note follows #703
(decisions D-D59 to D-D66), which comes before #705 and this change; its
landing is recorded where section 1 says. Its one revision of all seven
plants (physics, policy interface and visual;
`configs/plant_versions.toml` note 24) strands every checkpoint of every
model once and makes every model's observation heading-free, and its walk
follows a live command on all seven models under the `command_tracking/v1`
walk gate, whose bars are provisional (D-D62; section 1's notes of
2026-11-23 to 2026-11-26). The anatomical models' plants had been revised
earlier in November too: the Velociraptor's physics r5 (#666), the
Brachiosaurus's r6 (#674), the anatomical Compsognathus's r3 (#675), the
Dibothrosuchus's r3 (#676) and the T. rex's r11 (#680), and the Allosaurus
came at r1 (#681). So the sessions and runs below ran on plants the plant
contract now refuses, the T. rex physics-r11 stances of 2026-11-21
included, section 2 lists no run on a current plant, and every model's next
session is a fresh stance on its current plant, 11M steps (D-D70), under
the gate its `hold.toml` declares. Items 3 and 4 describe the D-D74
six-heading checks required for the next training sessions. The
revisions named below are those of `configs/plant_versions.toml` on `main`
after #703. Each model's `reports/INDEX.md` lists its runs on Drive by
state (#705, [DRIVE_LAYOUT.md](DRIVE_LAYOUT.md#the-reports-tree)), a run on
a plant before note 24 as `stranded`. No session before #705 wrote one, so
run the Drive summary notebook (`notebooks/google_drive_summary.ipynb`)
once through its last cell, which builds every model's index for the runs
already on Drive, and read the model's index before its next session.*

*2026-12-10 (decision D-D82): the steps below are all still to be carried
out, so they use the new names (a fresh hold under the gate its `hold.toml`
declares) and the digests of today; the note above keeps the names of its
date (section 1's note of this date, and the note after D-D38's below).*

*2026-12-10 (decision D-D82's third change): `min_clean_stance_lcb` is
`min_clean_hold_lcb`, its value unchanged, so the T. rex hold gate is
`6ebb324c` (was `1a2fa8ca`); the steps below use it. Its task `2624c86a` and
recipe `c64211e8` are unchanged.*

*2026-12-16 (decision D-D83): the T. rex hold certification pair below is
paused and not to be launched yet. Screen MST-1 runs first: the hold on its
recipe without the phase (`054ab483`, `CRITIC_PHASE = False`), seeds 42, 60
and 80, 4M steps each, in two step-free arms. Arm M pays the lean, stagger
and centre-of-pressure-band terms from step 1, each under only the gate its
state sets (the lean's two-foot support gate, the band's per-foot load guard;
the stagger has none), and drops the width term, at reset noise 0.05. Arm M′
pays the same three the same way and the width against the keyframe width
from step 1, at reset noise 0.01. D-D83
records the screen's pre-registered readings. The pair is launched after
MST-1 is read, on the committed recipe or on an arm that passes.*

*2026-12-16: the arms' switch is the T. rex env's `stance_terms_gate`
(`"settle"`, the default, or `"state"`, which pays the three terms from step
1 as the note above says). In `hold.toml`, arm M sets `stance_terms_gate =
"state"`, `stance_width_weight = 0.0` and `stance_width_reference =
"keyframe"` (moot at weight 0, but no latch at step 200), and arm M′ sets
`stance_terms_gate = "state"`, `stance_width_reference = "keyframe"` and
`reset_noise_scale = 0.01`. Neither declares a step gate, so the notebook
writes no critic phase on either and both train recipe `054ab483` whatever
`CRITIC_PHASE` says. Each arm's `collapse_peak_floor_reference` is its own
zero-action statue (seeds 3042–3081, 40/40 full horizon): arm M 4312.2
(4312.24 ± 39.04), arm M′ 4478.5 (4478.52 ± 4.21), against the committed
4372.7. The statue's reward step at k = 200 (mean |Δ| over the 40) drops
from 0.323 to 0.0011 under arm M and to 0.00003 under arm M′ (the bar is
0.02). The statue passes the hold gate at 40/40 seeds at every heading at
either noise, with far more room at 0.01: worst settle peak 1.126 BW (1.212
at 0.05) and worst settle width change 4 mm (54 mm at 0.05; the bar is 80).
In steps 1–200 the statue now pays (mean, worst of 40) stagger −8.29 and
−22.76 and band −13.33 and −27.31 under arm M; −0.58 and −3.39, and −5.80
and −7.46, under arm M′, whose keyframe width forfeits 1.14 over the
episode. Arm M′'s judge also runs at noise 0.01, on easier spawns than the
bars were set on: its P3 is read again on its checkpoints at noise 0.05
(`stance_gate_report.py`) before the two arms are compared.*

**MST-1 extension, arm M″.** Keep the home keyframe width reward from
step 1 at weight 0.1, with reset noise 0.05 in both training and evaluation.
As in M and M′, set `stance_terms_gate = "state"` and leave the critic clock
off. Comparing M″ to M isolates the width reward at the same noise.
Comparing M″ to M′ isolates reset noise. Keep the original screening criteria
and check foot re-seating and the full saturation history for all three.

The r12 zero-action baseline for M″ was 4393.76 ± 53.31 across seeds
3042–3081. All 40 reached the horizon at 0°. Mean absolute reward change
from step 200 to 201 was 0.00110. Use `collapse_peak_floor_reference = 4393.8`.
Expect task `bdd732c5`, stock PPO `054ab483` and gate `6ebb324c`.

For Colab, use the Hold-only screen branch
`REPO_REF = "codex/screen-trex-mst1-arm-mdoubleprime"` and pin its commit
on resume. Set `SPECIES = "tyrannosaurus_rex"`, `EMBODIMENT = "anatomical"`,
`BEHAVIOR = "hold"`, `ALGORITHM = "ppo"`, `RUN_KIND = "screen"`,
`N_ENVS = 4`, `TOTAL_TIMESTEPS = "4000000"` and `CRITIC_PHASE = False`.
Start fresh with seeds 42, 60 and 80, each with its own `RUN_ID` such as
`mst1_mdoubleprime_s42`. Leave `TRUNK_FROM` and `RETRAIN_FROM` blank.

For a local single-stage run from the standard checkout, use the same
settings as overrides. Change the seed and output directory together.

```bash
python -m environments.shared.train --species tyrannosaurus_rex --embodiment anatomical \
  train --stage hold --algorithm ppo --n-envs 4 --seed 42 \
  --output-dir logs/tyrannosaurus_rex/anatomical/ppo_screen/mst1_mdoubleprime_s42/01_hold \
  --override hold.env.stance_terms_gate=state hold.env.stance_width_reference=keyframe \
    hold.env.stance_width_weight=0.1 hold.env.reset_noise_scale=0.05 \
    hold.curriculum.collapse_peak_floor_reference=4393.8 hold.curriculum.timesteps=4000000
```

1. **T. rex** (physics r12, policy interface r17; `hold_quality_heading/v1`,
   `certification_seeds = 2`; hold task `2624c86a`, gate `6ebb324c`, recipe
   `c64211e8` with `CRITIC_PHASE = True`).
   1. The hold certification on physics r12: two fresh runs in the
      certification tree, one Colab L4 session each, for 11M steps (D-D70;
      about 21h11m–21h31m on an L4). The first session's settings:

      ```python
      SPECIES = "tyrannosaurus_rex"
      EMBODIMENT = "anatomical"
      ALGORITHM = "ppo"
      N_ENVS = 4
      BEHAVIOR = "hold"
      SEED = 44
      RUN_ID = "trex_hold_r12_ltsb_s44"
      RUN_KIND = "certify"
      TRUNK_FROM = ""
      RETRAIN_FROM = ""
      CRITIC_PHASE = True
      QUICK_TEST = False
      ```

      The second session is the same with `SEED = 43` and
      `RUN_ID = "trex_hold_r12_ltsb_s43"`. The seeds are the r10 pair's,
      which no run on r12 has used; any two seeds serve, one per run. Each
      `RUN_ID` is new and explicit: `""` re-enters the run this runtime
      resolved last, and the r10 ids name stranded runs, which the storage
      cell refuses to re-enter. `REPO_REF` is one full SHA of `main` for both
      runs and every resume, the one at the first launch, as the r10 pair
      both ran on `820dbda`, so that no digest can move between the two runs.
      `CRITIC_PHASE = True` on the launch and on every resume: a resume with
      it off is refused, but a fresh launch with it off would train the
      switch-off recipe `054ab483` without a warning. (The 2026-11-06 note's
      block below is the r10 certification's record; the test that checked
      it against the notebook is retired, the note of 2026-11-23 after it.)
      Before training the resolve cell's `Critic phase on:` line names
      `hold`; at the first checkpoint `01_hold/stage_config.json`
      records `run.hyperparameters_sha256` `sha256:c64211e8…` and
      `task_fingerprint.json` `2624c86a…`, else the run is stopped and
      relaunched under a new `RUN_ID`. A seed the hop watch stops is
      restarted on a new seed, not resumed. Each run is judged on its
      six-heading certificate; then, as for the r10 pair: the fresh-seed
      audit of each handoff pair on CPU at the same SHA, from the checkout
      (`/content/mesozoic-labs` on Colab, Drive mounted in a cell of its
      own), with `M` the model directory
      `/content/drive/MyDrive/mesozoic-labs/logs/tyrannosaurus_rex/anatomical`
      (`python environments/shared/scripts/stance_gate_report.py --species
      tyrannosaurus_rex --embodiment anatomical --model
      M/ppo/<run_id>/01_hold/models/<selected>.zip --vecnorm
      M/ppo/<run_id>/01_hold/models/<selected>_vecnorm.pkl --seed
      7042 --out-dir M/reports/ppo/<run_id>.probes/fresh_seed_7042`, in the
      run's own folder of report-only output, which the run index never
      touches: [DRIVE_LAYOUT.md](DRIVE_LAYOUT.md#the-reports-tree)), a look
      at the handoff's step in `01_hold/handoff_in_training.json` (since
      decision D-D80 the handoff is the pair `01_hold/models/handoff_choice.json`
      names, chosen by the certificate's statistic among `robust_best_model`,
      `best_model` and the final pair: `<selected>` in the audit is its
      `selected` field; a tie keeps the robust-best rule's order, which can
      hand off a shallow early checkpoint) and for a
      `01_hold/hop_watch.json` (written only when the hop watch trips), and
      a records change with the outcome. The second run's bundle counts the
      first as a replicate when their task, plant, gate and hyperparameter
      digests are equal (decision D-B16; the 11M budget moves none of them,
      D-D70) and the first's verdict is on Drive when the second publishes;
      the first run's own bundle keeps replication 1, as
      `trex_stance_r10_ltsb_s44`'s did (section 2; section 7's second
      question). No r11 run counts toward it, run `20261121_175147` included
      (step 4): its plant digests are physics r11's. No second r11 seed is
      trained either: on `main` it would be refused like the first.
   2. The warm-start noise scan (D-D72) of the hold handoff the first locomote
      run will start from, once that hold is certified and published, as a CPU
      session of its own, never inside a training session: for example a
      Colab CPU runtime with the checkout of the SB3 notebook's section 1 and
      Drive mounted in a cell of its own (the storage cell would open a
      run), then, from the checkout (`cd /content/mesozoic-labs`), with `M`
      the model directory of step 1, `python -m
      environments.shared.scripts.warm_start_noise_scan --species
      tyrannosaurus_rex --embodiment anatomical --stage-dir
      M/ppo/<run_id>/01_hold --jobs <the runtime's CPU count> --out-dir
      M/reports/ppo/<run_id>.probes/noise_scan`, on Drive in the run's folder
      of report-only output, so a recycled runtime loses no finished scan
      (an out-dir on the runtime's own disk would go with it). The locomote
      stage follows a live command (D-D62), and the
      tool rolls it as the locomote stage's training starts: the locomote stage's `[commands]` at
      the cruise ramp's start (its `cruise_speed` and `speed_range` at
      `cruise_ramp_start_fraction`, 0.25), each episode's command the one the
      locomote stage's own command stream draws for its reset seed (ten stands on
      the default panel of 40 calibration seeds), and the parent prepared
      as the locomote stage's warm start prepares it (its critic-phase inputs dropped,
      since the locomote stage declares no `[ppo] critic_phase`, and its command
      columns zeroed and proven blind); it counts the stands per command
      family. The default grid has two passes (7 values in steps of 0.25,
      from 0.5 below the parent's largest learned `log_std`, rounded to
      0.125, to 1.0 above it, then one value 0.125 above the largest that
      stood every episode), each value on seeds 12042–12081 in three noise
      streams to the locomote stage's 1000-step episode; the tool's docstring gives its
      cost, about 26 minutes of one CPU where it was measured, and a Colab
      CPU's rate is not measured. Walking pilot 3's −2.0 was measured on a
      command-free walk from an r10 parent and does not carry to r12. Whether
      to declare `[curriculum] warm_start_log_std` from the scan is then the
      maintainer's; no locomote stage declares one.
   3. The recover and locomote stages, on the certified r12 hold. Before a recover
      node trains, a pull request re-measures the recovery safe set on that
      hold, on the current plant, by the first-runs record's §4 protocol
      ([investigations/TREX_RECOVERY_STAGE_FIRST_RUNS_2026_08.md](investigations/TREX_RECOVERY_STAGE_FIRST_RUNS_2026_08.md)),
      and is on `main` before the recover session. The safe set is code:
      `CALIBRATED_POSTURE_ONLY` and its 0.9267 m reference
      `CALIBRATED_HEIGHT_REFERENCE_M` in
      `environments/shared/recovery_evaluation.py`, measured on the r7
      certified hold and stale since physics r8, as that module's note and
      `configs/tyrannosaurus_rex/anatomical/recover.toml`'s say. The
      notebook freezes a recover node's gate
      resolution from those values (`freeze_recovery_gate`) as it does
      now, so a session on `main` without that change freezes the stale r7
      set. The pushed plant has changed with every revision since r7. On
      r12 the derived push is 159.7 N (165.5 N on r7 to r11 in
      `recover.toml`, 165.6 N on r8 to r11 in note 24), and the pushed
      zero-action statue recovered from 51 of 80 shoves under
      `recovery_offdist_panel --controller statue`, against 51 of 70 on r10
      by the same command (both in the same `recover.toml`); on r11 it
      recovered from 22 of 69 under the roughly 166 N schedule in the T. rex
      review
      ([reviews/TREX_ANATOMICAL_REVIEW_2026_11.md](reviews/TREX_ANATOMICAL_REVIEW_2026_11.md)).
      The shoves differ, so these are not one rate measured three times:
      r12's reset no longer draws the prey placement or the height jitter,
      so every seeded push schedule moved (note 24), and r11's count is the
      review's own method. Whether the recover or the locomote stage comes first is the
      maintainer's. Each session sets `BEHAVIOR = "recover"` or `"locomote"`, a
      new explicit `RUN_ID`, `TRUNK_FROM` pinned to one certified r12 hold
      run (for the locomote session the run whose handoff was scanned: with both seeds
      certified, `"auto"` picks the greater directory name on the tie, the
      2026-11-08 note's inference) and `CRITIC_PHASE = False`: the committed
      locomote and recover recipes declare no `[ppo] critic_phase`, and the warm
      start drops the parent's phase inputs into them (the 2026-11-06 note
      below). With the switch on, the warm start re-phases the critic instead
      (D-D79 (3)), and the node trains under a recipe digest nobody committed
      (`c0a3a291` on the T. rex locomote stage). The locomote session's tree and its place as
      the locomote pilot are section 7's fourteenth question.
   4. Run `20261121_175147` (physics r11): D-D73 (2) seals it, and since
      #703 the seal is possible only as a record; whether that record is
      still wanted is section 7's first question. Its r11 stance passed, and
      its runtime ended during the stance probes, which run last: the run
      holds the verdict, the evaluation CSVs, the figures and the replays,
      and no probes and no bundle (as read on Drive on 2026-11-26). On
      `main` the storage cell refuses to re-enter it, since its
      `provenance.json` records the physics-r11 plant identity
      (`result_bundle.initialize_result_bundle`), and the plant contract
      refuses its checkpoints. A seal therefore needs `REPO_REF` pinned to a
      commit that has the publish cell and comes before #703:
      `2c1039f4ca6aafa6d4616b964e22a064322cf6c3` (`2c1039f4c`, `main` after
      #704). Its notebook has the publish cell, its storage cell runs (it
      needs `environments/shared/run_tree.py`, which that commit has), and
      its T. rex plant identity is physics r11's as `main` first had it (the
      generated plant manifest's T. rex `bundle_sha256` `063afa4e…` is the
      same at every `main` commit from `108dbddf9`, the first with physics
      r11, to `2c1039f4c`). Read two of the run's files first.
      `01_stance/stage_config.json` records `run.hyperparameters_sha256`:
      `sha256:c64211e8…` is the committed recipe, and `sha256:054ab483…` the
      recipe with `CRITIC_PHASE` off, which the seal would then record
      (section 7's first question). Its `provenance.json` gives the `SEED`
      and `N_ENVS` to set: the storage cell refuses to re-enter the run under
      others. In a fresh runtime open the notebook as it is at `2c1039f4c`
      (a notebook's cells must match the library its setup cell installs),
      not the README's link to `main`'s copy:
      `https://colab.research.google.com/github/kuds/mesozoic-labs/blob/2c1039f4ca6aafa6d4616b964e22a064322cf6c3/notebooks/sb3_training.ipynb`.
      Set `REPO_REF` to that full SHA, `RUN_ID = "20261121_175147"`,
      `SPECIES = "tyrannosaurus_rex"`, `EMBODIMENT = "anatomical"`,
      `PUBLISH_RUN = True`, `BEHAVIOR = "stance"` (that commit's label, from
      before decision D-D82), and the other knobs the
      cell's text lists as that run's session had them. Run every cell above
      section 5, then the publish cell, then section 9's cell, which with
      `AUTO_DISCONNECT = True` flushes Drive's writes before it releases the
      runtime; skip the RESUME cell and the chain loop. The `BEHAVIOR`
      caveat: a run that never wrote a bundle records no target, so the cell
      trusts `BEHAVIOR`. Under `BEHAVIOR = "stance"` it seals the run
      `complete` as a stance run, whatever chain its session trained under,
      and a complete bundle is never rewritten; under a longer chain (at
      that commit `"auto"` resolves to the T. rex's hunt) it refuses the run
      until the chain loop has trained the next node into it, on the r11
      plant. The sealed bundle is a record only: its checkpoint cannot be a
      parent or a trunk on the current plants, no r12 seed counts it as a
      replicate, and its stance stays `provisional`, one run of two seeds
      (D-B11). That session writes no run report (#705 is not in that
      commit); the Drive summary notebook's last cell on `main` builds it,
      and the run's row reads `stranded`. A fresh-seed audit of its handoff
      pair, if the record should have one, runs at the same commit.
   5. The other two r11 stances of 2026-11-21, `20261121_175142` and
      `20261121_175427`, stay as they are (D-D73): both were cut during the
      six-heading certificate, with their evaluation CSVs and no certificate
      or verdict (the run index reads such a run as `post_training_cut`, and
      both as `stranded`).
2. **Velociraptor** (physics r6, policy interface r15;
   `hold_quality_heading/v1`, `certification_seeds = 2`; the hold rail
   1950 on its r6 statue's 3241.7, note 24, kept when the mirror-KL recipe
   moved the statue reference to 3728.4 on 2026-12-14).
   1. The hold certification on r6, by the procedure of section 1's notes
      of 2026-11-06 and 2026-11-09 (two seeds, each judged on its
      six-heading certificate and re-judged on 7042–7081, its final and
      archived checkpoints judged as well as the handoff, offline tail
      traces), for 11M steps (D-D70). Note 24 measured r6's dynamics
      bit-identical to r5's, so the 2026-11-09 note's noise-cliff figures
      should carry (inferred, not re-rolled); every r5 checkpoint is
      stranded all the same. The port of the mirror-KL part of the T. rex's
      LTSB hold recipe came first, by the maintainer's decision of
      2026-12-14 (the note after step 3), so both seeds launch with
      `CRITIC_PHASE = True`. Section 2 lists no r5 or r6 run; the model's
      `reports/INDEX.md`, once built (above), lists any on Drive, with its
      state.
   2. The noise scan of the certified r6 hold before its first locomote run, as
      the T. rex's (`--species velociraptor_mongoliensis`), on the default
      grid; never the T. rex's −2.0 here, where the r5 statue stands 19/40
      at std 0.135 (the 2026-11-09 note).
   3. The locomote stage carries a known stop risk: its collapse backstop keeps
      `collapse_drop_fraction` 0.5 until after the locomote pilot (D-D66 (3)),
      and from the matched reference walker's level a return to standing
      after walking stops the velociraptor's locomote run on 84.7% of evaluation
      seeds, the default seed 42 included (the D-D66 update of the
      `collapse_peak_floor` entry in [KNOWN_ISSUES.md](KNOWN_ISSUES.md)), and
      the run records name no such stop (its entry there of 2026-09-23).

   *2026-12-14 (the maintainer's decision, after the review of the 2026-12
   hold runs on Drive): the hold trains with the mirror-KL part of the
   T. rex's r10 LTSB recipe, with its leg weight and tolerance; the
   velociraptor env has none of LTSB's lean, settled-reference, stagger or
   centre-of-pressure-band terms, so none is ported. Its `[ppo]` writes
   mirror-KL PPO (kappa 0.3, sigma floor 0.01, mirrored critic) with the
   committed map
   `configs/velociraptor_mongoliensis/anatomical/mirror_map.json`, and
   `[env]`'s leg term is 1.0 / 0.05 (was 0.5 / 0.20). Every stock-PPO hold
   since physics r5 handed off a 50k–300k near-statue checkpoint (the
   2026-12-13 pair `20261213_231737` and `20261213_223108` at 100k, whose
   11M finals fail the certificate on 0/40 with the left MTP pad unloaded);
   screens B and B′ of this recipe (commits `760d287` and `6239796`, on a
   branch and on the older `stance_quality_heading/v1` gate, so they count
   for nothing) certified 6.7–10.8M checkpoints just above the statue on
   4/4 seeds, and screen A, the same leg term on stock PPO, did not. The
   hold's task digest moved (`1763b3df`; the 2026-12-13 pair no longer
   matches the stage), the gate's did not (`091a95c2`), and the statue
   reference is 3728.4 (floor 1677.8) with the rail kept at 1950. Launch
   both seeds with `CRITIC_PHASE = True`, which records
   `run.hyperparameters_sha256` `sha256:08ac74b7…` (`18fa72a2…` without
   it); replication pairs runs only on equal digests. Then steps 1 and 2 as
   written. The locomote stand block followed the leg term (D-D62 (2)), so
   the locomote statue reference is 927.2 (floor 2225.3) and its task
   digest moved; step 3's 84.7% re-derives unchanged (6 or fewer stands at
   the matched reference walker's level), and the locomote stage still
   trains stock PPO. The locomote session that follows the hold keeps
   `CRITIC_PHASE = False`: the committed locomote recipe declares no `[ppo]
   critic_phase`, and with the switch on the notebook writes it into every
   chain node (since D-D83 every node that declares a step gate, which the
   locomote node does) and the warm start re-phases the critic under a
   recipe digest nobody committed (D-D79 (3)), as on the T. rex.*

   *2026-12-16 (decision D-D83 (7)): the first seed launched with
   `CRITIC_PHASE = False` (`18fa72a2`) and certified. That is run
   `20261215_160857` (seed 42, commit `0e5a4c66`): 40/40 seeds clean at
   every heading (LCB 0.928), handing off `robust_best_model` at 10.2M
   steps, 9.7 above the statue on the certificate panel, with no actuator
   saturated or parked and the left MTP pad loaded on every window step.
   Launch the second seed with `CRITIC_PHASE = False` as well, so that the
   two pair. Switch both to `CRITIC_PHASE = True` if the second seed forms
   a one-actuator command habit, fails, or hands off an early or sub-statue
   checkpoint.*
3. **Compsognathus, anatomical** (physics r4, policy interface r7;
   `hold_quality_heading/v1`) **and robot** (physics r2, policy interface
   r4; `hold_quality_heading/v1`). Both now use the six-heading certificate.
   The robot's [load and sole checks](investigations/BIPED_HOLD_2026_12.md)
   measure support against the floor. Its reward still reads touch.
   Check the per-foot loads and sole-on-sole contacts before reusing a hold.
   Each embodiment starts with a fresh `hold`
   (the anatomical model's on at least two seeds, each with the lift-off and
   root-height checks of the 2026-10-07 compsognathus status below), then
   `recover` and `locomote`, both from the certified hold (both recovery
   calibrations were re-measured on the new plants, note 24); and the noise
   scan before each embodiment's first locomote run, on that embodiment's own
   parent, since a value measured on one plant does not carry to the other
   (section 7's eighth question).
4. **Brachiosaurus** (physics r7, policy interface r12) and
   **Dibothrosuchus** (physics r4, policy interface r11) now declare
   `hold_quality_heading/v1` under D-D74. Use the new gate for the
   next 11M-step hold. The [calibration and controls](investigations/QUADRUPED_HOLD_2026_12.md)
   test the gate. A trained checkpoint still has to qualify. Check the
   per-leg loads and the six-heading report before using a hold for
   locomotion. Run the usual noise scan first. The earlier Brachiosaurus
   training pause pending `gait-r1` (session 5, GQ-3) still applies.

   **Allosaurus** (physics r3, policy interface r3, since 2026-12-14) stands
   on position servos: its zero action passes `hold_quality_heading/v1` on
   40 of 40 seeds at all six headings, and its hold trains on the low-noise
   recipe of the [servo hold investigation](investigations/ALLOSAURUS_HOLD_SERVOS_2026_12.md),
   clean at every evaluation of two 3M-step screens, whose final policies
   pass the six-heading report on 40 of 40 seeds. Train the full 11M hold
   on two seeds and qualify the selected policy on its six-heading report.
   Train from scratch: every r2 checkpoint is refused. Its spawn basin is
   narrow (§7 there), and its locomote `[ppo]` waits for its own screen. Its
   3000-step locomote episodes make the default noise scan about three times
   as expensive as the T. rex's.
5. **Triceratops robot** (`triceratops_horridus/robot`, physics r1, policy
   interface r1; `hold_quality_heading/v1`), the 60 cm robot the build
   adopted (its decision D41; [its README](../environments/triceratops_horridus/README.md)).
   Its hold bars are provisional and were measured on its own statue
   panel; before its first stance session the owner reviewed every bar with
   the statue's value on it, approved the twelve as written and added four
   of the biped certificates' optional keys at the T. rex's values, with no
   statue-relative reward rail (the build's D54 and D60;
   [design record](TRICERATOPS_ROBOT_PORT_2026_11.md) §8.12). The first
   stance round (seeds 42 and 43 at `main` 3b6b4576, 30 Nov 2026) failed
   its certificates: both judged policies stepped in place (the build's
   F32). The second round (the
   build's D67, 3 Dec 2026) is a fresh hold of 11M steps on the same two
   seeds, with the hold stage's smoothness weight 1.0 and spin weight 0.2
   (0.02 each before) and every 100,000-step checkpoint kept, a
   certification run judged on the same bars and published as the chain
   publishes it, at the notebook's 4 environments in one process, which
   its README keeps (the build's D61, amending D55). The first round
   measured its cost on Colab: about 21.9-22.1 h of training for 11M
   steps, about 1 h for the handoff choice (decision D-D80, two grids,
   since `best_model` and `robust_best_model` were one checkpoint in both
   runs) and about 37 min for the certificate and bundle, so each verdict
   came 23.6-23.8 h after its run began, minutes inside the ~24 h cap (the
   build's run notes at build commit 939c81c3). A sandbox timing scaled by
   main's Colab stances had projected 16-24 h before the certificate and
   bundle (15.6-17.0 h at the T. rex's scaling, 21.9-23.8 h at the
   Compsognathus robot's); the Compsognathus robot's scaling held. The
   second round changes two reward weights, not the simulation, so its
   training is expected to take as long. Its handoff choice rolls one grid
   per distinct candidate, two or three (about 0.5 h each on Colab; three
   when `best_model` and `robust_best_model` are different policies), so a
   third grid would bring its verdict about 24.1-24.3 h after the run
   began, past the cap. A hold run the cap stops is finished in a second
   session by the notebook's resume
   (its section 5, `RESUME_STAGE = "hold"`). Eight environments do not
   shorten it in one process; they help only in subprocess environments,
   which the notebook does not run, so the route is the one the build's
   D61 chose: that resume, with no notebook change and no request for 8.
   Then the noise scan on that hold (D-D72) and,
   in a later session (one behavior a session, D-D79), the locomote stage from the
   certified hold through `TRUNK_FROM`.
6. **Every model.**
   - The in-run K3 noise panel is retired (D-D71): no session sets it, and
     the 2026-10-27 note below names it as history.
   - Every hold stage trains 11M steps (D-D70, the next note).
   - Every locomote stage follows a live command under the `command_tracking/v1`
     gate's walk profile, whose bars are provisional and not yet shown attainable (D-D62
     (16); section 1's notes of 2026-11-24 to 2026-11-26), and starts from
     the model's hold certified on its current plant. Five of #703's
     choices wait on "the pilot", a learned locomote policy no record names yet (the
     walk profile's bars among them); section 7's fourteenth question lists them and
     asks which locomote run is the pilot, on which model and in which tree. A pilot
     trains with `RUN_KIND = "screen"` (the 2026-11-24 note below).
   - After every bundle the SB3 notebook rebuilds the run's report and the
     model's `reports/INDEX.md`, best-effort (#705); for runs already on
     Drive the Drive summary notebook's last cell rebuilds them.
   - [DRIVE_LAYOUT.md](DRIVE_LAYOUT.md) maps the Drive tree, with its run-ID
     and placement rules (D-D75, D-D76). Nothing on Drive is moved or
     deleted (D-D76), the stray, retired-id and stranded runs included.
   - Only the adopted design becomes a species' robot model; designs
     studied beside it stay in `examples/` or on hardware branches (D-D75).
   - Promotion into `results/` waits for certified holds (D-D77), and then
     follows the strict validation of [RESULT_BUNDLES.md](RESULT_BUNDLES.md).
     D-D77 named the r11 T. rex and the r5 Velociraptor holds, whose
     plants note 24 retired, so which certifications promotion now waits
     for is section 7's thirteenth question.

*2026-11-26: the maintainer's decision (no decision id yet; D-D70 since
2026-11-27): every stance trains 11M steps.
`[curriculum] timesteps = 11000000` in every `stance.toml`; it was 12M for
the T-Rex and the velociraptor, 6M for the brachiosaurus and the
dibothrosuchus and 3M for the allosaurus, and both Compsognathus models
were already at 11M. The budget is a schedule key in no task, gate or recipe
digest, so the T-Rex stance stays task `2624c86a`, gate `d26c34e6` and recipe
`c64211e8` with `CRITIC_PHASE = True`. A new stance session trains 11M: the
6M stance of rows 4 and 5 reads 11M from here, and the 2026-11-06 note's "The
stage trains 12M steps" stays the record of its finished certification (the
2026-11-23 note below). Scaled from the two r10 certification runs (12M in
23h06m55s and 23h28m58s), an 11M T-Rex stance trains in about 21h11m–21h31m
on an L4, with about 0.8 h more for the certificate and the bundle, and,
since decision D-D80, about 0.6-0.9 h before them for the handoff choice
(one 40-seed six-heading policy grid per distinct candidate, two or three,
and one statue grid: about 7 and 6 minutes each on one CPU of the 4-CPU
sandbox, scaled by the 1.87-2.03 by which these two runs exceeded their
projection there, the Triceratops robot's item above; an estimate), inside the
~24 h runtime cap; the other species have no stance run at the current
evaluation cadence to scale from. A stance run launched before this change is
resumed with `REPO_REF` set to the commit its `stage_config.json` records: on
this budget its resume trains only to 11M, a 12M run interrupted past 11M
without its final pair is refused, and its bundle warns that it fell short of
its run budget.*

*2026-11-24: a branch screen, a pilot or any other experiment trained through
the notebook sets `RUN_KIND = "screen"`. The run is then written under
`logs/<species>/<embodiment>/<algo>_screen/`, where `TRUNK_FROM = "auto"` and
seed-replicate discovery never look, so a screen whose task, gate, plant and
recipe digests equal a landed recipe's can never count as a certification
run's replicate or become its trunk; it still reuses certified ancestors. The
T-Rex stance screens and walking pilot runs (`pilot*_walk`) recorded below ran
before the knob existed, under `logs/tyrannosaurus_rex/anatomical/ppo/`, and
`environments/shared/run_exclusions.py` keeps the nine r10 stance screens,
whose digests equal the landed recipe's, out of every count. A certification
session keeps the default `"certify"`. The screen's branch must hold the
knob: an older storage cell ignores `RUN_KIND` and writes the run into
`<algo>/`. A branch cut before 2026-11-24 (such as `claude/pilot-walk-r9-b`,
below) takes the change first: merge `main`, or, where the branch must keep
its own code, apply the change that added the knob
(`environments/shared/run_tree.py` and the storage cell). Then check that the
storage cell's `Run directory:` line shows `<algo>_screen/` before training. A fresh
runtime resets the knob, so set it again to resume a screen (the storage
cell refuses a `RUN_ID` that names a run only in another tree; since
2026-11-26, D-D75, also one that names only another model's run in the
trees for the same `ALGORITHM` and a new id with characters other than
letters, digits, `_` and `-`, and it prints a banner naming every run of
an explicit id: [DRIVE_LAYOUT.md](DRIVE_LAYOUT.md#run-ids)). Nothing
refuses a certification run that loads, resumes or widens a screen's
checkpoint, so a certification run never trains from one.*

Status 2026-09-23: sessions 1, 2 and 3 are done and certified (rows below;
section 2 has the numbers). Session 4 ran on 2026-09-23 as `20260923_020654`
and was cut short: the collapse backstop stopped both nodes at 1.45M steps, a
statue-level stance PASS and a stand-still locomotion FAIL (section 2). The
backstop settings of dibothrosuchus and brachiosaurus stages 1–2 were fixed the
same day (`collapse_peak_warmup_timesteps`; CHANGELOG "Fixed"), so session 4 is
re-run, then sessions 5 and 6 follow, in that order, plus the optional session
7. Sessions 1–3 each ended at the cleanup cell, not the auto-disconnect: the
curves cell wrote three undeclared PNGs into every trained stage directory
after the bundle was sealed (CHANGELOG "Fixed"; the 18 files went to Drive's
trash on 2026-09-23 and the three trees match their manifests again). The fix
landed with the notebook-only PR-12 slice (#552), so a `main` at `03d3a54` or
later releases the runtime at the end of a completed "Run all". Session 6 started
first, on 2026-09-24 at 03:18 UTC, as `20260924_031815` on `main` = `03d3a54`; its stance passed at 22:57 UTC after 19h31m, not the ~13 h estimated, so locomotion ran into Colab's ~24 h session cap; the maintainer resumed it on 2026-09-28 and locomotion passed (the table's row 6, section 2), and the same day started the session 4 re-run. Housekeeping: delete the four stray T-Rex directories `20260918_230155`,
`20260918_230335`, `20260919_170528` and `20260919_190251` (first note below;
since 2026-11-26 nothing on Drive is moved or deleted, D-D76). The earlier
second step, re-entering the seed-42 walker `20260914_123816` in place so its
bundle cell rebuilds the run-level records, is dropped: with every node reused
the chain loop writes no bundle, and the run's `complete` stance-target bundle
(not `partial`) refuses a rebuild because `03_locomotion/` appeared after its
publication (a complete bundle is immutable,
[RESULT_BUNDLES.md](RESULT_BUNDLES.md)). Reuse reads the per-node files, so
nothing depends on those records.

| # | Species | Settings | What happens | Rough time |
|---|---|---|---|---|
| 1 | T-Rex | `BEHAVIOR="stand"`, `WIDEN_FROM="20260815_205206"`, `WIDEN_MAX_REVISION_GAP=2`, `SEED=44` | **Done.** Ran 2026-09-20 as `20260920_010912`: widen and re-panel PASSED in 15 minutes, the session died at the stance node's bundle write (fixed the same day, #546), and the in-place continuation from 21:38 UTC froze the recovery resolution, trained recovery 3M and PASSED its gate (28/40, LCB 0.56) at 01:16 UTC on 2026-09-21; bundle `complete`, T-Rex stance at replication 2 | panel 15 min, recovery 3h30m (measured) |
| 2 | compsognathus | `BEHAVIOR="walk"`, `WIDEN_FROM="20260909_162812"`, `WIDEN_MAX_REVISION_GAP=1`, `SEED=42` | **Done.** Ran 2026-09-21 as `20260921_203149` on `main` = `25132fc`: widen and re-panel PASSED (verdict 20:38 UTC, about seven minutes after minting), locomotion 3M PASSED (00:31 UTC on 2026-09-22); bundle `complete` in one pass | panel 7 min, walk 3h49m (measured) |
| 3 | velociraptor | `BEHAVIOR="walk"`, `SEED=42` | **Done.** Ran 2026-09-22 as `20260922_125248`: stance 6M PASSED (17:42 UTC; thin length margin, section 2), locomotion 8M PASSED (00:15 UTC on 2026-09-23); bundle `complete` | 4h46m + 6h30m (measured) |
| 4 | dibothrosuchus | `BEHAVIOR="walk"`, `SEED=42`, `RETRAIN_FROM="stance"` | **Ran 2026-09-23 as `20260923_020654`, cut short**: the collapse backstop stopped both nodes at 1.45M (statue-level stance PASS, locomotion FAIL at 0.0012 m/s; section 2). Re-run on a `main` carrying the backstop fix; `RETRAIN_FROM = "stance"` keeps auto-trunk from reusing the statue-level stance (the resolve cell prints `RETRAIN_FROM 'stance': it and every node below it train here (no reuse)`): fresh stance 6M then locomotion 12M. The maintainer started the re-run on 2026-09-28 (a fresh run); its result is recorded here and in section 2 when it finishes. The gait audit of 2026-09-28 replayed that run, `20260928_012318` (on `main` = `7ae0a19`), while it trained: its 4.3M robust-best checkpoint skids on three legs at 2.20 m/s, and its gate as written would pass it (1.95 m/s, mean length 854); by 4.8M it rolls and tips. The replay read the run as reusing the statue-level stance `1d3527cc…` although this row sets `RETRAIN_FROM = "stance"`; that reuse needs confirming from the run's `ancestors/stance/ancestor.json` (the gait plan's GQ-2, open; the plan recommends letting the run finish and be judged). Risk: the locomotion reward pays a motionless statue about 2200, 89 percent of it gait symmetry (KNOWN_ISSUES), the optimum the first run's locomotion settled on. A resume of `20260928_012318` on `main` since the 0.3.9 cut merged (#584) also records `mesozoic_labs` 0.3.9.dev0 → 0.4.0.dev0 in `provenance.json` as environment drift, beside the commit drift, which is expected and moves no identity; only an install from the `0.3.9` tag (`20ab100`) reports `0.3.9`, since `main` never pointed at a commit that reads it. *2026-10-11: dibothrosuchus physics r2 (D-D30) strands `20260923_020654` and the re-run `20260928_012318`; the next session is a fresh stance and walk on r2.* | ~4.2 h + ~8.1 h (scaled from the measured 399 and 414 steps/s) |
| 5 | brachiosaurus | `BEHAVIOR="stand"` then, in a second session, `BEHAVIOR="walk"` | stance 6M; the walk session reuses the certified stance through auto-trunk and trains locomotion 16M (both stages carry the 2026-09-23 backstop fix: peak warm-ups of 1.0M and 4.0M). On physics r6 the zero-action statue averages 2281.55 on locomotion and 1749.61 on stance over 40 episodes from seed 3042. It clears the 1050 stance reward floor. The gait plan recommends holding this session until the brachiosaurus task revision `gait-r1` (GQ-3, open). The anatomical reference walk uses a scripted controller. The next training session starts fresh on r6. | ~4.5 h then ~10 h |
| 6 | Compsognathus robot | `BEHAVIOR="walk"`, `SEED=42` | **Done.** Ran from 2026-09-24 03:18 UTC as `20260924_031815` (`main` = `03d3a54`): stance 11M PASSED (22:57 UTC, section 2); locomotion trained from 22:58 UTC until the ~24 h Colab cap stopped it after `stage2_2800000_steps` (2026-09-25 03:17 UTC), about 200k steps short of its 3M. The maintainer resumed it in place on 2026-09-28 (provenance session 2 from 01:08:38 UTC, `main` = `7ae0a19`): the RESUME cell trained the last ~200k steps in 18m34s (to 3,000,704) and locomotion PASSED (01:36 UTC, 0.23 m/s, section 2); bundle `complete`, stance and locomotion certified. `provenance.json` records the expected environment drift (commit `03d3a54` → `7ae0a19`, `mesozoic_labs` 0.3.8.dev0 → 0.3.9.dev0), which moves no identity | 19h31m + ~4h19m to the cap + 18m34s resume (measured; the bundle's `total_training_time`, 19:49:58, omits the capped segment) |
| 7 (optional) | T-Rex | `BEHAVIOR="walk"`, `SEED=44`, `TRUNK_FROM="20260920_010912"` (a fresh run) | **Done.** Ran 2026-09-25 03:35 → 12:03 UTC as `20260925_033501` (`main` = `9d729e8`): stance reused from `20260920_010912` (`ancestors/stance`; the verdict's task, gate and plant digests matched), locomotion 8M PASSED (12:03 UTC, 1.57 m/s, section 2); bundle `complete`. The plan was: reuses the seed-44 run's certified stance across runs (recorded under `ancestors/`), trains locomotion 8M and rolls its gate: a second r13 walker seed beside `20260914_123816`. Not in place: `20260920_010912`'s bundle is `complete`, and a complete bundle is immutable, so the notebook refuses an in-place session that would train into it before anything is trained (consolidation PR-14a; before it, the bundle write failed after training) | 8h24m (measured) |

*Status 2026-10-06: the T-Rex rows above (sessions 1 and 7) are history:
T-Rex physics r8 (D-D24) strands both runs, and the next T-Rex session is a
fresh `BEHAVIOR="stand"` stance on r8, certified under `stance_quality/v2`
(two seeds, `certification_seeds = 2`), before any T-Rex recovery, walk or
hunt; the order of the retrains is the maintainer's (the gait plan's GQ-17).*

*Status 2026-10-07: that fresh stance ran as `20261006_185343` (seed 42) and
`20261006_185704` (seed 44), and both fail `stance_quality/v2` (section 2);
D-D27 then revised the T-Rex stance task, recipe and gate. The next T-Rex
session is again a fresh `BEHAVIOR="stand"` stance, on the D-D27 task: at
least two seeds (plan three; `SEED = 42` and `44`, then a third), each judged
on its publication panel (seeds 3042–3081) and re-judged on the fresh seeds
7042–7081 (`stance_gate_report.py --species tyrannosaurus_rex --embodiment anatomical --model … --vecnorm …
--seed 7042`)
before any recovery, walk or hunt trains on it. A seed the hop watch stops at
7M (`hop_watch.json` in its `01_stance/`) is restarted on a new seed, not
resumed. The maintainer chose on 2026-10-07 to give the T-Rex and the
compsognathus heading-free observations in one PR after the compsognathus
revision and before either species trains, so that session waits for it and
trains on its policy-interface revision, where the spawn-yaw probe
(`stance_heading_probe.txt` beside the gate report, report only until then)
becomes a gate check. Check the pad bars first on the new panels: the two
short runs on the D-D27 task missed them by up to 0.95° on 2 of 20 episodes,
and the D-D27 369k-step study checkpoint loads its flat pad forward to 0.88 of
the half-length, past the 0.80 `max_sole_cop_fore_aft` bar (D-D28) on 1 of 40
episodes.*

Implementation design and independent heading validation:
[Heading-free observations and stance certification](HEADING_INVARIANCE_DESIGN_2026_10.md)
(2026-10-08; revised 2026-10-10). It includes the proposed two-species interface
migration, grouped heading certificate, fresh-seed checkpoint replay and short
PPO plumbing checks. It also records the later r13 stance `20261009_155723`,
which `stance_quality/v2` certified although it falls 0/8 turned −45° and −90°.
*2026-10-11: the maintainer decided that a pre-migration stance PASS is
heading-uncertified and provisional and that `20261009_155723` is
research-only, not a trunk; that handoff tooling warns, without blocking, on a
whole-scene probe row below 0.95; that the certificate is the full six-heading
grid under gate kind `stance_quality_heading/v1`; and that T. rex moves to an
elliptic friction cone as its own physics revision before its first
heading-free stance.* The observation migration and the certificate are
carried out (D-D31 and D-D32, below).
*2026-10-11: the cone is carried out as T-Rex physics r9 (D-D29,
`configs/plant_versions.toml` note 16), so the first heading-free T-Rex stance
trains on physics r9 and policy interface r14, and no T-Rex trains in between
(an r9 / r13 checkpoint would be stranded by r14). On its panels check the
hop-or-fall rail and the sole-contact margin first: the r9 statue nosedives on
seed 3081, so it uses the rail's whole allowance on 3042–3081, and its pads
load fewer contact points than on r8 (KNOWN_ISSUES' fore-aft entry).*
*2026-10-11: the heading-free observations are carried out (D-D31,
`configs/plant_versions.toml` note 18): the T-Rex observes projected gravity,
its velocity in the gravity-aligned heading frame and the prey direction in
pelvis coordinates (policy interface r14, 63 wide, SB3-only), so the next
T-Rex stance trains on physics r9 and policy interface r14 with fresh weights
and normalizer statistics, and nothing older loads into it. The
observation and the physics no longer depend on the heading, so a heading
of the certificate below that differs from the unturned one can only come
from floating-point rounding that the policy's closed loop amplifies; the
certificate judges each heading's outcome, so such a stance fails there
rather than being handed on.*

*2026-10-11: the certificate is carried out (D-D32): the T-Rex and
compsognathus stances declare `stance_quality_heading/v1`, so the
post-stage pipeline judges each seed on its publication grid, seeds
3042–3081 at each whole-scene heading −90, −45, 0, 45, 90 and 180° with the
statue at each (about 13 minutes per T-Rex checkpoint, 21 per compsognathus
one), and a FAIL there blocks the handoff, reuse and publication. The fresh
audit is the same grid on 7042–7081 and stays a recorded manual step:
`stance_gate_report.py --species tyrannosaurus_rex --embodiment anatomical --model … --vecnorm …
--seed 7042 --out-dir <a scratch directory>` (never the stage directory: the judge refuses that
grid as the gate's evidence, and since 2026-11-24 the tool refuses an
`--out-dir` inside a run directory or the checkpoint's stage directory
before it rolls anything). The r9 statue scores 39/40 seeds clean at
every heading (seed 3081), as at 0°, so the hop-or-fall rail's allowance is
the same per heading.*

*Status 2026-10-07: the compsognathus row above (session 2) is history:
anatomical compsognathus physics r2 (D-D26) strands `20260921_203149`, and
the next compsognathus session is a fresh `BEHAVIOR="stand"` stance on r2,
certified under `stance_quality/v2`, before any compsognathus recovery,
walk or hunt. Like the T-Rex session above, it waits for the heading-free
observations the maintainer chose on 2026-10-07 for both species, in one PR
after the compsognathus revision and before either trains, and trains on
that PR's policy-interface revision, where the spawn-yaw probe becomes a
gate check: a stance trained on the current observation, which reads the
world heading, would be stranded by it, and no stance needs rolling at spawn
yaw ±90° by hand. *2026-10-11: those observations are carried out (D-D31,
`configs/plant_versions.toml` note 18): the anatomical compsognathus trains on
policy interface r4 (55 wide), its recovery calibration restamped for it; the
certificate gate is D-D32's (below).* Then the maintainer trains at least two seeds; keep the
stance recipe's `log_std_init` −2.0, because the r2 statue survives σ 0.135
exploration noise on 151 of 160 episodes and σ 0.20 on none (KNOWN_ISSUES).
Also count each certified stance's per-foot lift-offs and view its root
height over the window before using it: on this plant `stance_quality/v2`
certifies a soft two-foot bounce, a one-foot flutter and a fast weight
shuttle (KNOWN_ISSUES; the recipe review's amendment says what to compare
against).* *2026-10-11: the gate check is the six-heading certificate
(D-D32, the T-Rex note above), which the compsognathus stance declares too;
its r2 statue is clean on 40/40 seeds at every heading.*

*Status 2026-10-17: decision D-D36. The maintainer decided to run one short
T-Rex walking pilot outside the sessions above, an exception to this
section's rule that a certified stance comes before any T-Rex walk (and to
the gait plan's GQ-3 (a) and GQ-17): the production locomotion stage,
4,194,304 steps on seeds 42, 52 and 60, from the uncertified r9 arm L
seed-60 stance checkpoint at 6,291,456 steps (arm L: the T-Rex stance
trained with mirror-symmetric PPO, the lateral lean term and the settled
leg target, here the symmetry screen's scratch versions of the three
switches #624 adds, off by default on `main`), through the manual
single-node cell on the branch `claude/pilot-walk-r9`, which is never
merged. Nothing it trains is certified, published or reused, so the next
T-Rex session above is unchanged. A later PR records the pilot's
outcome; the decision's full text is in
[BEHAVIOR_RECIPES_PLAN.md](BEHAVIOR_RECIPES_PLAN.md) §6.2.* *2026-10-18:
the pilot read STILL on all three seeds (judged 2026-10-17, final; too
short to tell, by its criteria), and the maintainer chose a second pilot,
the same with one change: the action std reset to 0.2231 on every actuator
at the warm start, from the branch `claude/pilot-walk-r9-b`, which is never
merged; it is not yet trained (D-D36's amendment of 2026-10-18). Nothing it
trains is certified, published or reused either, so the next T-Rex session
above is still unchanged.*

*Status 2026-10-18: decision D-D37. Instead of the second pilot, which is
parked and not trained (its branch and criteria are kept), the maintainer
chose three full 12M T-Rex stance screen runs on `main`'s physics r9,
started on 2026-10-18 on Colab L4 runtimes: `stance3_armL_s60` (arm L as
#624 ships it, seed 60, branch `claude/screen-trex-r9-arml-12m`) and
`stance3_armLT_s60` and `stance3_armLT_s52` (arm L with the settled leg pose
term at weight 1.0 and tolerance 0.05 rad, seeds 60 and 52, branch
`claude/screen-trex-r9-armlt`). Each branch is never merged; each run is
judged by criteria fixed before training and certifies nothing, so the next
T-Rex session above is still unchanged. A later PR records the outcome; the
decision's full text is in
[BEHAVIOR_RECIPES_PLAN.md](BEHAVIOR_RECIPES_PLAN.md) §6.2 and the runs'
evidence in §16 of
[investigations/TREX_STANCE_SYMMETRY_AND_FOOT_2026_10.md](investigations/TREX_STANCE_SYMMETRY_AND_FOOT_2026_10.md).*
*2026-10-19: the three runs were judged by their fixed criteria, final: all
three fail, and their decision table's line is 3b (a joint-space price does
not hold the stance). The best final checkpoint by the fixed rule, offered
as the second pilot's parent, is `stance3_armLT_s60`'s final. As screens
they certify nothing, so the next T-Rex session above is still unchanged;
the next round, the second pilot's parent and any criteria change are the
maintainer's and not yet decided (D-D37's amendment of 2026-10-19; §17 of
the same record).*
*2026-10-19, later: decision D-D39. The maintainer chose three more 12M
T-Rex stance screen runs: the heavier leg term plus a foot-stagger penalty
(weight 0.30, tolerance 0.045 m), from scratch, seeds 52, 60 and 42
(`stance4_LTS_s52`, `stance4_LTS_s60`, `stance4_LTS_s42`), from the branch
`claude/screen-trex-r9-armlt-stagger`, which is never merged, with
`stance3_armLT_s60` and `stance3_armLT_s52` as the control, not retrained.
They are judged by criteria fixed before training and certify nothing, so
the next T-Rex session above is still unchanged; the second pilot stays
parked. The decision named Colab CPU runtimes, as D-D37's Colab steps had.
Measured, D-D37's runs trained on Colab L4 GPU runtimes (in the
`stage_config.json` files fetched at 4,194,304 steps; that the control
stayed on L4 throughout is inferred). Before any of the three runs
started, the criteria were re-fixed for L4, the control's runtime type,
for the maintainer to confirm when starting the runs. A later PR records
the outcome; the decision's full text is in
[BEHAVIOR_RECIPES_PLAN.md](BEHAVIOR_RECIPES_PLAN.md) §6.2 and the runs'
design in §18 of the same record.*
*2026-10-20: the three D-D39 runs were judged by their fixed criteria,
final: all three fail, and their decision table's line is 5 (the stagger
penalty does not hold fore-aft from scratch; the next round tests a per-foot
centre-of-pressure band term or the v6b ankle spring). The best stagger
final, `stance4_LTS_s52`'s (39 of 40 clean), is one episode short of
`stance3_armLT_s60`'s final, which stays the second pilot's parent the
criteria offer. All three runs recorded a Colab L4 GPU runtime. As screens
they certify nothing, so the next T-Rex session above is still unchanged,
and the second pilot stays parked (§19 of the same record).*
*2026-10-20, later: decision D-D40, and D-D39 and D-D36 amended. The
maintainer confirmed the Colab L4 GPU runtime for the three D-D39 runs and
chose the next round: three 12M T-Rex stance screen runs, from scratch on
seeds 52, 60 and 42 on Colab L4, of the D-D39 arm plus a per-foot
centre-of-pressure band (a new reward term, off by default), with the three
D-D39 runs as the control; the term's code, criteria, judge and Colab steps
are being built separately and are not yet committed anywhere public. The
second pilot is to be rebuilt for `stance3_armLT_s60`'s final as its parent
(its criteria amended first), right after that screen's package is ready,
and stays parked until then. As screens and pilots they certify nothing, so
the next T-Rex session above is still unchanged; the decisions' full text is
in [BEHAVIOR_RECIPES_PLAN.md](BEHAVIOR_RECIPES_PLAN.md) §6.2 and their
record in §20 of the same record.*
*2026-10-22: the three D-D40 runs (the D-D39 arm plus a per-foot
centre-of-pressure band) were judged by their fixed criteria, final:
`stance5_LTSB_s52` holds, `stance5_LTSB_s60` fails only the noise test and
`stance5_LTSB_s42` fails the gate (its tail-tip actuator pinned at +1) and
the noise test; their decision table's line is 3: not adopted, replicate on
two more seeds before any commit. All three recorded a Colab L4 GPU runtime.
The band's code is on the pushed screen branch
`claude/screen-trex-r9-armlts-copband` (`cf80ecb1`), so the note above's
"not yet committed anywhere public" no longer holds. The second pilot was
rebuilt for `stance3_armLT_s60`'s final and its branch pushed; it is not yet
trained. As screens and pilots they certify nothing, so the next T-Rex
session above is still unchanged (§21 of the same record).*
*2026-10-22, later: decision D-D41, and D-D40 and D-D36 amended. The
maintainer chose to replicate the unchanged band recipe on two more T-Rex
stance screen runs, seeds 70 and 80, judged against the D-D39 runs by new
criteria fixed before training: the band is adopted only if both new seeds
hold. The second pilot keeps `stance3_armLT_s60`'s final as its parent for
now. Neither is trained yet. As screens and pilots they certify nothing, so
the next T-Rex session above is still unchanged; the decisions' full text is
in [BEHAVIOR_RECIPES_PLAN.md](BEHAVIOR_RECIPES_PLAN.md) §6.2 and their
record in §22 of the same record.*
*2026-10-24: the two D-D41 runs (the D-D40 band recipe, unchanged, on seeds
70 and 80) were judged by their fixed criteria, final: `stance5_LTSB_s70`
holds and `stance5_LTSB_s80` fails only the gate (its tail-tip actuator
pinned at +1); with the three D-D40 runs, two of five hold, and the decision
table's line is 2: the band is not adopted. Both recorded a Colab L4 GPU
runtime. The second pilot keeps `stance3_armLT_s60`'s final as its parent
and is not yet trained. As screens and pilots they certify nothing, so the
next T-Rex session above is still unchanged (§23 of the same record).*
*2026-10-24, later: decision D-D42. The maintainer chose a next T-Rex stance
round on the tail saturation habit, its design and criteria to be fixed and
approved before any training, with a report-only training-history report and
a report-only actuator saturation report in their own pull requests. When
the copied run log ends (15:27 UTC), the round is not yet designed and
nothing has trained. As screens they certify nothing, so the next T-Rex
session above is still unchanged; the decisions' full text is in
[BEHAVIOR_RECIPES_PLAN.md](BEHAVIOR_RECIPES_PLAN.md) §6.2 and their record
in §23.7 of the same record.*
*2026-10-24, later still: decision D-D43. The maintainer chose the round's
first step: a scratch CPU continuation screen of a training-loss bound on the
tail-tip actuator's mean, upper side only (no bound, a bound at 0.90 and one at
0.60; 18 one-million-step continuations from two band checkpoints), judged by
criteria fixed and approved before any training step, a tail parked below the
rail counting as not adopted. It ran on the session's CPUs from a scratch
clone, never on `main`. The report-only tools D-D42 asked for, and three more,
are in their own pull requests. As a screen it certifies nothing, so the next
T-Rex session above is still unchanged; the decisions' full text is in
[BEHAVIOR_RECIPES_PLAN.md](BEHAVIOR_RECIPES_PLAN.md) §6.2 and their record in
§24 of the same record.*
*2026-10-25: the D-D43 screen was scored, final, and independently verified:
neither bound is adopted (under the bound at 0.90 every replicate read RAIL,
with tail-up saturation episodes; the bound at 0.60 cleared the rail but left
R1/R2 mean tail commands of 0.60 to 0.63, parked). The maintainer takes up the
posture options, with evidence, before any decision; no further training is
decided. The second pilot keeps `stance3_armLT_s60`'s final as its parent and
is not yet trained. As screens and pilots they certify nothing, so the next
T-Rex session above is still unchanged (§24 of the same record).*
*2026-10-25, later: decision D-D44. After a posture options study (no
posture reachable on physics r9 holds a level tail), a CPU probe and CPU
checks, none of which trained, the maintainer approved T-Rex physics r10: the
three tail pitch springs preloaded (`springref` 52.5, 25.9 and 10.4°, nothing
else), so the zero-action statue rests its tail level on its springs, with
`tail_home_pose` re-centred on that tail and every constant pinned to r9
re-measured; the policy interface stays r15. It is built on the branch
`claude/physics-r10-sr3`. On 2026-10-25 the maintainer asked for its pull
request, to be opened with the branch of the heading-invariance test's fix
(its own test-only pull request, #642) brought in and with the `full-ci`
label (inferred as the reason: the test it fixes runs only at CI's full
depth), and kept `healthy_z_range`, the floor-impact threshold and the
stance's yaw and sole-tilt bars. Once it is on `main`, every physics-r9 T-Rex
checkpoint is refused,
so the next T-Rex session above becomes a fresh stance on physics r10 and
policy interface r15 with fresh weights and normalizer statistics, and the
second pilot can run only on its r9 branch, its result not carrying to r10.
That first r10 round is not designed: it gets its own criteria, approved by
the maintainer before any training. On its panels check first what r10
changes: the r10 statue's one fall in 280 is backward (seed 9047), seed 3121
tilts a pad 2.087° over the 2.0° bar, and no stance gate reads head posture
(r9 stances rolled on r10 dropped their heads and still passed;
KNOWN_ISSUES). The decisions' full text is in
[BEHAVIOR_RECIPES_PLAN.md](BEHAVIOR_RECIPES_PLAN.md) §6.2 and their record in
§25 of the same record.*
*2026-10-27: decisions D-D45 to D-D51. With physics r10 on `main`, the
maintainer retired the second pilot (never launched; a new pilot is designed
once r10 has a stance parent) and had report-only telemetry built for the
first r10 stance round: head posture, hip roll and the judge's K3 read over
training, per-actuator commands, body posture, energy, drift and slip, and an
in-run K3 noise panel (retired on 2026-11-26, D-D71), with no new MuJoCo
sensor. That round is a screen: arm LTSB of the stance5 screens ported to r10,
seeds 60, 42 and 80 from scratch, 12M steps each on Colab L4s, from the
never-merged branch `claude/screen-trex-r10-armltsb`, its runs read all or
nothing by criteria the maintainer approved on 2026-10-27 before any training
step. Its three runs were launched that day and are training: results pending.
As a screen it certifies nothing, so the next T-Rex session above is still a
fresh stance on physics r10. The decisions' full text is in
[BEHAVIOR_RECIPES_PLAN.md](BEHAVIOR_RECIPES_PLAN.md) §6.2 and their record in
§26 of the same record.*
*2026-10-28: the first r10 stance round was judged by its approved criteria,
final: line 1, a tail rail formed on r10 in training (decision D-D51's
amendment). Of its three runs, seed 42 pinned the tail-tip actuator at +1 in
training and failed its gate, seed 60 parked it, and seed 80 passed its gate
as the round's one positive run while forming a saturation habit on the neck;
the runs with an alarm, 2 of 3 against LTSB's r9 2 of 5, do not show a lower
alarm rate (one-sided Fisher p 0.93). The line names no parent and the round
certifies nothing, so the next T-Rex session above is still a fresh stance on
physics r10, and a new walking pilot still waits for an r10 stance parent. The
maintainer's next step (D-D52) is a CPU continuation screen of the entropy
coefficient from the round's own checkpoints, its criteria drafted and
approved before any training. The decisions' full text is in
[BEHAVIOR_RECIPES_PLAN.md](BEHAVIOR_RECIPES_PLAN.md) §6.2 and their record in
§27 of the same record.*
*2026-10-29: the entropy continuation screen of D-D52 was judged by its
approved criteria, final: line 3, no difference detected (decision D-D52's
amendment). From seed 42's mid-rise r10 checkpoint at 3.1M steps the tail-tip
rail formed again in all 12 continuations, with the remaining entropy bonus or
without it, and from seed 80's at 4.2M one of six per arm flagged, on the neck;
the bonus's role in the first 3.1M steps is untested. The maintainer's
decisions that followed (D-D53 to D-D55) asked for report-only work with no
training (the centre-of-mass revisit with a tail clamp test, a normaliser probe
and three posture tests) and one record of everything tried on the tail habit,
[investigations/TREX_TAIL_SATURATION_HABIT_2026_10.md](investigations/TREX_TAIL_SATURATION_HABIT_2026_10.md);
the centre-of-mass check on trained policies (CoM-P1) enters the next stance
round's pre-registration as a report-only reading, with no gate change (D-D54
(3)). These decisions choose no next round, and the screen certifies nothing,
so the next T-Rex session above is still a fresh stance on physics r10. The
decisions' full text is in [BEHAVIOR_RECIPES_PLAN.md](BEHAVIOR_RECIPES_PLAN.md)
§6.2 and their record in §28 of the same record.*
*2026-10-30: decisions D-D56 to D-D58. Overnight, report-only probes with no
training found the critic's bootstrapped value the source of the push that
raises the T-Rex tail command from mid-rise on, and two scratch CPU screens
hid the tail angle from the critic: from seed 42's checkpoint at 1.05M steps
the first read not informative (its controls did not rise enough), and from
its checkpoint at 2.1M the second read line 2, reduced (every control
continuation ended above every blinded one, p 1/70, though a spread-only
effect would give such a separation about 3% of the time). At 16:23 UTC the
maintainer chose as the next step (D-D58) a long critic-blind study, seed 42
continued from 2.1M steps to 12M, mostly blinded with a normal control, its
criteria reviewed and pinned before any training; it was pending as of 16:32
UTC, where the run-log copy in
`investigations/stance_2026_10/critic_blind_results/` ends, and what followed
goes to the next records change. These are scratch continuations and certify
nothing, so the next T-Rex session above is still a fresh stance on physics
r10. The decisions' full text is in
[BEHAVIOR_RECIPES_PLAN.md](BEHAVIOR_RECIPES_PLAN.md) §6.2, and their record
is §9 of
[investigations/TREX_TAIL_SATURATION_HABIT_2026_10.md](investigations/TREX_TAIL_SATURATION_HABIT_2026_10.md)
and §29 of the stance record.*

*2026-11-06: the maintainer's stance-landing decision (no decision id yet:
the next records change numbers it, as D-D68 on 2026-11-27). The T-Rex
stance recipe whose three r10 phase-critic screen runs passed the
six-heading certificate ("LTSB": the lateral lean, the settled leg reference
with `leg_home_pose` 1.0 / 0.05, the stance stagger penalty, the per-foot
centre-of-pressure band and mirror-KL PPO; task `1e5964b6`) is the
committed stance, and the screens never count.
The next T-Rex session is its certification: two fresh seeds on Colab L4,
one session each, the SB3 notebook with `REPO_REF` set to the full SHA of
the commit that put the recipe on `main`, and these LTSB certification
settings for the first session (`environments/shared/tests/test_ltsb_stance_recipe.py`
checks them against the notebook; since 2026-11-23 it is retired and
nothing checks them, the note of that date below, and section 3's note of
2026-11-27 gives the r12 sessions' own settings):*

```python
SPECIES = "tyrannosaurus_rex"
EMBODIMENT = "anatomical"
ALGORITHM = "ppo"
N_ENVS = 4
BEHAVIOR = "stance"
SEED = 44
RUN_ID = "trex_stance_r10_ltsb_s44"
TRUNK_FROM = ""
RETRAIN_FROM = ""
CRITIC_PHASE = True
QUICK_TEST = False
```

*The second session is the same with `SEED = 43` and
`RUN_ID = "trex_stance_r10_ltsb_s43"`: seeds no r10 screen used (42, 60 and
80 did). `BEHAVIOR = "stance"` (the older `stand` of the rows above is
refused). `RUN_ID` is explicit: `""` re-enters the run this runtime
resolved last. `TRUNK_FROM` does not matter for `BEHAVIOR = "stance"` (the
root target always trains here; `select_trunk` skips it); `""` makes the
trunk record state no trunk. `CRITIC_PHASE = True` on the launch and on
every resume: a resume with it off is refused, but a fresh launch with it
off would train the switch-off recipe `054ab483` without a warning. Before
training, the resolve cell's line starting `Critic phase on:` must name
`stance`; at the first checkpoint, `01_stance/stage_config.json` must record
`run.hyperparameters_sha256` `sha256:c64211e8…` and `task_fingerprint.json`
`1e5964b6…`, else the run is stopped and relaunched under a new `RUN_ID`.
Neither run starts from a screen run's weights: a run whose stage record
loads, resumes or widens a screen's checkpoint, or names a screen's run folder
or run id, never counts (the stance-landing decision of 2026-11-06, D-D68,
`environments/shared/run_exclusions.py`).
A seed the hop watch stops is restarted on a new seed, not resumed. The stage
trains 12M steps, rolls the six-heading certificate on its robust-best handoff
and writes `gate_verdict.json` and the bundle; both runs stay in
`logs/tyrannosaurus_rex/anatomical/ppo/`, the second run's bundle counts the
first, and re-running the first run's publication cell counts the second in
its own record (it does not: the status of 2026-11-08 below; the publish cell
of 2026-11-26 refuses a `complete` run). Then the fresh-seed audit of each
handoff pair (`stance_gate_report.py --species tyrannosaurus_rex
--embodiment anatomical --model … --vecnorm … --seed 7042 --out-dir
<scratch>`, never the stage directory, which the tool refuses, as any
directory inside a run), and a docs PR with the outcome.
Since decision D-D80 the handoff is the checkpoint the certificate's
statistic chose on its selection grid (seeds 2042-, `models/handoff_choice.json`);
a tie keeps the robust-best rule's order, which can hand off a shallow early
checkpoint (a known limit), so the audit and the handoff's step count stay
the guards. Later
sessions on the certified stance (`recover`, `walk`, `hunt`) leave
`CRITIC_PHASE = False`: the switch writes `critic_phase = true` into every
chain node, and recovery's phase (settle step 140) against the stance's
(200) is a refused load. The decision's record is §30 of the stance
record.*

*Status 2026-11-08: the certification is done, and the committed T-Rex
stance is certified on `main` on two seeds. Both sessions were launched on
2026-11-07 at 03:23 and 03:24 UTC on `820dbda` (clean) on Colab L4s with the
settings above, and both passed: `trex_stance_r10_ltsb_s44` (judged
2026-11-08 03:04 UTC) and `trex_stance_r10_ltsb_s43` (judged 04:21 UTC),
each clean on 40/40 seeds at every heading of its certificate (bound 0.928).
The second's first session ended after its final save, before its
certificate, most likely at Colab's ~24 h cap, and was resumed in place with
`RESUME_STAGE = "stance"`, which trained nothing and judged the stage. Its
bundle (04:36 UTC) counts both runs (replication 2, not provisional); the
first's (03:19 UTC) reads replication 1, as section 2 explains. The
2026-11-06 note's "re-running the first run's publication cell counts the
second in its own record" does not hold: the notebook has no such cell (it had
none then; the publish cell of 2026-11-26, D-D73, refuses a `complete` run, so
this still holds), so the first run's own record keeps the count it was
published with (section 2's note of 2026-11-08). Neither hop watch tripped
(unsupported duty 0.0 at every evaluation); the handoffs are the robust-best
checkpoints at 10,850,000 and 11,350,000 of 12,001,280 steps
(`01_stance/handoff_in_training.json`), not shallow early ones; and the
fresh-seed audit of each handoff pair (seeds 7042–7081, on CPU at
`820dbda`, each run twice with byte-identical reports) passes 40/40 seeds at
every heading, bound 0.928 (rewards 4487.1 and 4480.7 against the statue's
4467.7). The sessions on the certified stance (`recover`, `walk`, `hunt`)
leave `CRITIC_PHASE = False` (above). Which comes first, and which run is
its trunk, are the maintainer's: both runs cover the stance, so
`TRUNK_FROM = "auto"` would pick `trex_stance_r10_ltsb_s44`, the greater
directory name on the tie (inferred from `select_trunk`, not run), so the
next session pins `TRUNK_FROM` to the run the maintainer chooses. This
records change keeps the stance-landing decision's date citation; its number
is still to be assigned (D-D68 since 2026-11-27). The record is §31 of the
stance record.*

*Note 2026-11-23 (decision D-D59's amendment): the hunt reward code left the
T. rex environment, which moved its stance task again, so
`environments/shared/tests/test_ltsb_stance_recipe.py`, which checked the
settings above against the notebook and the committed stance against the
screen's recorded task, is retired; the settings stay as the record of the
finished certification.*

*Note 2026-10-18 (decision D-D38): where §2, this section and §8 record
`BEHAVIOR = "stand"` or a `stand` session, they give the setting as it was
typed then. The stance stage's recipe label is now `stance`, its own id:
type `BEHAVIOR = "stance"` for the same chain (the stance stage alone), also
to re-enter a run started with `"stand"`, which is now refused with a
pointer to `"stance"`.*

*Note 2026-12-10 (decision D-D82): the stance stage's label and id are now
`hold`; type `BEHAVIOR = "hold"`. `"stand"` and `"stance"` are refused with
a pointer to `"hold"`, as `"walk"` is with one to `"locomote"`, and a run
started before this change does not re-enter (start a new run, section 1's
note of this date). Where §2, this section and §8 record `"stance"`,
`"walk"`, `"recovery"` or `"locomotion"`, a gate kind or a digest of before
this change, they give it as it was then. The digests that moved with the
rename (stage ids mapped; `configs/digest_snapshot.generated.txt` against
its copy at `d847cc7`, the tree before the rename): the T. rex hold gate
`d26c34e6` → `0c960901` (its task `2624c86a` and recipe `c64211e8` are
unchanged); the recover task digests, T. rex `28615658` → `353fc9e0`,
Compsognathus anatomical `67cdf03c` → `0738056f` and robot `f65caef8` →
`952745e9`; the gate digests of the other hold stages declaring a renamed
kind, Allosaurus `264a3bff` → `52585349`, Compsognathus anatomical
`4df04357` → `a6f38946` and robot `62930e3f` → `c1844777`, Triceratops
robot `182fd039` → `7a128e9f` and Velociraptor `3db02ead` → `091a95c2`,
and the adult Triceratops `db8d909a` → `73eef1ea` (against its copy at
`acb6186`: #725 added the adult after `d847cc7`); and of the recover
stages, T. rex `a27ce071` → `ed56fae5` and both Compsognathus `0ce8c1a3` →
`6bdfce9e`. Every `stage_config_view` and behavior recipe digest moved too
(38 and 88, and the adult's 4 and 11), and so did the file digests of both
Compsognathus recovery calibrations, restamped, not re-measured
([RECOVERY_CALIBRATION.md](../environments/compsognathus_longipes/RECOVERY_CALIBRATION.md)).
No hold or locomote task digest, no hyperparameter digest and no plant
digest moved; the steps of the 2026-11-27 note above use the new digests.*

*Note 2026-12-10 (decision D-D82's third change): the digests that moved
with the key rename (`configs/digest_snapshot.generated.txt` against its
copy at `103322e`): the gate digests of the nine hold stages, every one
declaring `min_clean_hold_lcb` (was `min_clean_stance_lcb`): the T. rex
`1a2fa8ca` → `6ebb324c`, Allosaurus `713f736b` → `a43f731f`, Brachiosaurus
`904dc20e` → `276a21f7`, Compsognathus anatomical `a6f38946` → `dc3acaf4`,
Compsognathus robot `f490c5ff` → `7299e5d5`, Dibothrosuchus `90f18ce7` →
`d1f50a4d`, Triceratops anatomical `32d571d4` → `60aaa3b8`, Triceratops
robot `7a128e9f` → `54b2e377` and Velociraptor `091a95c2` → `d42e5d56`; and
the `stage_config_view` digests (PPO and SAC) of those nine, 18 in all. No
task, recipe, hyperparameter, calibration or plant digest moved.*

Notes:

- **The runtime image moved (by 2026-09-14).** Colab's L4 image went from Python
  3.12.13 / numpy 2.0.2 / jax 0.7.2 (the r11 parent `20260815_205206`, 2026-08-15)
  to Python 3.13.15 / numpy 2.1.3 / jax 0.11.1 (already the image of the
  2026-09-14/15 runs `20260914_123816` and `20260915_160239`), and both first
  attempts at session 1 (`20260919_170528`, `20260919_190251`) died with a kernel
  restart
  inside the widen tool's self-verification: an SB3 archive's schedule members
  embed the saving interpreter's bytecode and a bare `PPO.load` executes it
  (KNOWN_ISSUES, "SB3 archives are bound to the interpreter that saved them").
  Since the loader change of 2026-09-19 every load goes through
  `policy_loading.load_sb3_model`, and a preflight cell loads a real archive
  before anything is trained (at the time right before the widen cell, on the
  `WIDEN_FROM` parent's root handoff; since consolidation PR-14a right after the
  resolve cell, on the trunk run's root handoff when there is one). Two earlier
  T-Rex seed-44 widen sessions of 2026-09-18 at `22c1fc8` (`20260918_230155`,
  `20260918_230335`) were the first to load the older-image archive and left
  the same stray. The four stray run directories are still on Drive
  (2026-09-23; each holds only
  `provenance.json` and four unverified model files under `01_stance/models/`)
  and should be deleted (no longer: nothing on Drive is moved or deleted
  since 2026-11-26, D-D76): `select_trunk` lists them as refused, which is
  harmless but noisy (session 1 re-ran beside them without harm). What the
  2026-09-20 run printed, in order: the preflight line `SB3 archive load preflight: loading
  the WIDEN_FROM parent's root handoff .../20260815_205206/stage1/models/robust_best_model.zip
  (saved by Python 3.x; this runtime is Python 3.13; bytecode members:
  clip_range, learning_rate, lr_schedule) ... a kernel death HERE means this
  image cannot load SB3 archives` followed by `SB3 archive load preflight
  passed: archives load back on this runtime through load_sb3_model.`; the
  widen cell's `Widened 'stance' (PPO) into .../01_stance` block, whose
  `num_timesteps inherited` line names `report: .../01_stance/widen_report.json`
  and which closes with `The chain loop will JUDGE this node (no verdict yet);
  parent run '20260815_205206' is untouched.` (the two dead sessions never
  reached it; that report's `schedule_members_source` read
  `parent_stage_config` and its `schedule_members_restated` named
  `learning_rate` and `lr_schedule`, the parent's `clip_range` being a
  constant); the chain loop's `JUDGE` branch
  rolling the 40-episode panel (seeds 3042–3081) and writing
  `01_stance/gate_verdict.json`; then the recovery node's freeze and 3M
  training. The settings are unchanged: `BEHAVIOR="stand"`,
  `WIDEN_FROM="20260815_205206"`, `WIDEN_MAX_REVISION_GAP=2`, `SEED=44`,
  `REPO_REF="main"` (`ac409f8`, which carries the loader change).
- **Continuing session 1 (2026-09-20; done 2026-09-21).** On 2026-09-20 run
  `20260920_010912` held the widened seed-44 stance with a passed
  `gate_verdict.json` and no bundle: the
  chain loop's `save_run_bundle` raised `ResultBundleError: best_eval_reward
  must be a finite number for canonical stage 1` right after the verdict,
  because a widened root never trained in its run and so has no
  `evaluations.npz` curve for `best_eval_reward` to summarize (the JUDGE
  branch leaves it unmeasured). The result schema now accepts that null for a
  stage whose deliverable record names `widened_from_run_id` (CHANGELOG
  2026-09-20, "A widened root's run bundle writes"; on `main` since #546, so
  `REPO_REF = "main"` carries it). The run was finished in place on
  2026-09-20 from 21:38 UTC (provenance `sessions[1]`, commit drift
  `ac409f8` → `25132fc`) with, in a fresh runtime: `SEED = 44`,
  `BEHAVIOR = "stand"`, `WIDEN_FROM = ""`
  (the widened stance already exists; the widen cell must not run again),
  `TRUNK_FROM = ""` (the reuse candidate is this run itself), and in the
  storage cell `RUN_ID = "20260920_010912"` in place of `""` (a
  configuration-cell knob since consolidation PR-14a), so the storage
  cell re-enters the run directory. The chain loop then printed `Reusing this
  run's certified 'stance': robust_best_model (...)`, froze the recovery
  resolution from that handoff (`Freezing the recovery_quality/v1 resolution
  for 'recovery' ...`; `02_recovery/gate_resolution.json` at 21:42 UTC),
  trained recovery 3M (verdict PASS at 01:16 UTC on 2026-09-21) and wrote the
  bundle with the stance's `best_eval_reward` as `null`. A fresh run with
  `TRUNK_FROM = "20260920_010912"` instead would reuse the stance across runs
  and record it under `ancestors/`, leaving `20260920_010912` without a
  bundle; prefer the in-place continuation while the run has no `complete`
  bundle. Once it has one, a later node goes in a fresh run whose `TRUNK_FROM`
  names it (the optional session 7; since consolidation PR-14a the notebook
  refuses an in-place session into a complete run before training). Session 2 (compsognathus widen)
  ran on `25132fc`, which carries the fix, and wrote its bundle in one pass.
- Sessions 1 and 2 widened through the notebook's `WIDEN_FROM` knob and widen
  cell, which left with consolidation PR-14a (D-D14). A widen is now a
  command-line step into a run id the notebook has not opened yet: `python -m
  environments.shared.scripts.widen_checkpoint ... --to-stage-dir
  <LOG_BASE>/<species>/<embodiment>/<algo>/<new run id>/01_hold` (`<new run id>` a new
  timestamp id `YYYYMMDD_HHMMSS` that no run uses yet, `--max-revision-gap N`
  for a parent more than one revision behind, `--label` when the session sets
  `RUN_LABEL`; on Colab, the three steps of
  [PLANT_CONTRACT.md](PLANT_CONTRACT.md#widening-a-checkpoint-across-a-policy-interface-bump)
  — section 1, a scratch cell that mounts Drive, never the storage cell, then
  the tool from `/content/mesozoic-labs` — before the storage cell runs for
  that id), then the notebook with `RUN_ID` set to that new run id, `SEED` to the
  parent's recorded `run.seed` and `TRUNK_FROM = ""`. The storage cell
  refuses any other `SEED` before it writes anything (D-C14), so nothing is
  minted under a wrong seed, and its `Run directory:` line reads "re-entering
  run" with the widened root's directory; since ROW-4/6 the chain loop judges
  the widened root before it consults any trunk (D-C13, amended by the cleanup
  plan's decision 6 (b); the resolve cell no longer refuses a trunk), and
  refuses a root widened into a run that already holds it as an `ancestors/`
  record when the root is an ancestor of `BEHAVIOR`'s node, naming a new run
  id.
- A widened root is judged in its new run and every node below it trains
  there (T-Rex `stand` = re-panel stance, then recovery 3M, at the time; T-Rex
  `walk` would train locomotion 8M instead). Since decision D-D35 (2026-10-16)
  that chain is `recover`, and `stand` was stance only on every model (its
  label was `stance` from decision D-D38, which refuses `stand`, and is `hold`
  since decision D-D82), as it
  always was for velociraptor, brachiosaurus and dibothrosuchus (no recover
  node).
- Otherwise leave `TRUNK_FROM = "auto"`.
- A parent `gate_verdict.json` is optional for widening (the r11 and r1 parents
  have none; backfilling first is NOT needed); the parent stage directory must
  hold `stage_config.json` with a run block and a stamped VecNormalize sidecar.
  The widened node gets no verdict, so the chain loop JUDGES it in the new run.
- Any chain can be split across Colab sessions on purpose: a later `locomote`
  session reuses a certified hold automatically (session 5 relies on this).
- **Fallback (not needed)**: the widened seed-44 panel passed the duty rail
  (0.0069 / UCB 0.0117), so the fresh T-Rex stance with `SEED = 45` held in
  reserve (about 13 h for the stance alone) is not run.

Not recommended yet: direction/terrain pilots (evaluation only, D-D9; command
line only from the notebook-only PR-12 slice on, with `--checkpoint` /
`--vecnormalize` naming the pair, [TRAIN_DIRECTION_AND_TERRAIN.md](TRAIN_DIRECTION_AND_TERRAIN.md);
one T-Rex `follow_direction` pilot pointed at the September walker's locomotion
checkpoint pair is harmless but disposable; since decision D-D62 no committed
path produces a walker a pilot can start from, section 1's note of
2026-11-24). T-Rex hunting is removed (decision D-D59). Never
re-judge or republish a pre-Phase-C run in place (KNOWN_ISSUES, Phase C entry).

---

## 4. Consolidation: the remaining PRs

**Status: released 2026-09-20 in the notebook-first order of decision D-D13**
(PR-3, PR-4, PR-5, PR-6, the notebook-only PR-12 slice, PR-14, then PR-7 .. PR-11,
the rest of PR-12, PR-13, PR-15). **Paused after PR-10 on 2026-10-05** by the
maintainer: PR-11 .. PR-13, the rest of PR-12 and PR-15 wait until one or two
species walk well (the consolidation plan's status table).
[CONSOLIDATION_PLAN_2026_09.md](CONSOLIDATION_PLAN_2026_09.md) carries the
per-PR file lists, the breaks / mitigation / validation blocks, the target
architecture table and, in its status table, which PRs have landed and the net
removal still ahead; PR-8 follows the deferred cleanup (the maintainer's choice
of 2026-10-02). Sizes: S < 200 changed lines, M < 800, L < 2,000, XL above. No
remaining PR changes the on-disk format or the reuse of the canonical chain, both
r11 parents or the r13 run `20260914_123816`; `TRUNK_FROM` (default `"auto"`) and
`RETRAIN_FROM` (empty default) keep their names and defaults (PR-12 Breaks).

**Cleanup outside the sequence.** [CLEANUP_PLAN_2026_09.md](CLEANUP_PLAN_2026_09.md) orders the cleanup left
after #558 and its follow-up (#559): the backend retirement behind a frozen MJX interface core (D-D17), the rest
of D-D21's 0.3.9 gate, and the deferred PRs, which the maintainer chose on 2026-10-02 to finish before PR-8
(its §3.1 item 5). Its §2 lists the decisions, with the outcome of each one taken, and its §3.4 the cleanup each
later consolidation PR needs first. Its §5.1 records the 2026-09-25 eval-only check of the three certified
walkers: each survived the plane in every episode, but only 1 of 39 flat-heightfield episodes reached full
horizon, so no terrain pilot or terrain node should start before the heightfield-contact investigation.

The plan's status table says which PRs below have landed; it holds the rows of PR-3 .. PR-7, the PR-12 slice
and PR-14a .. PR-14c (landed by `0.3.9`), whose sections the plan's §3 keeps as pointers to `20ab100`.

| PR | One-line goal | Size (net) | Prerequisites / decision |
|---|---|---|---|
| PR-8 | One behavior env, part 2: one terrain selector (`terrain_sampler` kwarg, `terrain_contact` family), command constants imported from `command_frame`, delete `BehaviorVecNormalize` | M (about −170) | PR-7; D-D3 |
| PR-9 | Phase D through the reserved hook: `command_config` replaces the five numeric kwargs, the controller is owned by `BaseDinoEnv`, identity = task fingerprint (source-hash identity deleted) | M (about −150) | PR-7, PR-8; D-D1, D-D2; acceptance = no committed `task_sha256` moves and `plant_contract --check` clean on every species |
| PR-10 | One command-column primitive in the canonical warm-start path (`policy_loading.neutralize_command_columns` + `assert_command_blind`, called by `_create_or_load_model` on `initialize_next_stage`) | S/M (about +180) | PR-9; D-D3 |
| PR-11 | Manifest nodes: `follow_direction`, `follow_direction_difficult_terrain`, `difficult_terrain` stage TOMLs with `extends`, `[[stages]]` entries after `locomote` (planned after the hunt node `behavior`, which decision D-D59 removed), trained by `train_base` | M (about +370) | PR-9, PR-10; D-D1, D-D5, G1 |
| PR-12 (rest) | Delete the parallel trainer, checkpoint module, the 66 TOMLs and their tests; `BEHAVIOR` dropdown gains `follow \| terrain` | XL (about −5,300 less the slice) | PR-11; D-D8, D-D9; `EpisodeManifestRecorder` must survive as an info key |
| PR-13 | Register the gate kind (`none/v1` for pilots, then `terrain_command/v1`) with an evidence writer in the `write_recovery_evidence` pattern; delete `behavior_certification.py` and the certificate schema | L (about −400) | PR-11, PR-12; D-D6, G4 |
| PR-15 | Docs fold (a residual pass for PR-8 .. PR-13), pin budget; the CHANGELOG half and the notebook-cell helper are done (the plan's PR-15 section) | M (about −290) | PR-14c |

---

## 5. Decisions taken 2026-09-17

The decisions of record are the D-D and G rows of [BEHAVIOR_RECIPES_PLAN.md](BEHAVIOR_RECIPES_PLAN.md) §6.2
(the D-A, D-B and D-C series keep their rows in §6.1), mirrored with the consolidation's rationale in
[CONSOLIDATION_PLAN_2026_09.md](CONSOLIDATION_PLAN_2026_09.md) §6 and §7; the cleanup plan's own decisions are
the rows of its §2. Each row carries its dated amendments. This section restated them until cleanup CU-17;
that text is at commit `ace8112`. The operational choices of 2026-09-20 are under
[Branch and validation rules](#branch-and-validation-rules), the one of 2026-09-26 (the stale PRs #527 and #498
closed, each with a comment) is the cleanup plan's §2 row 19, and G1..G4 are summarized under
[The final goal and the goal decisions](#the-final-goal-and-the-goal-decisions).

---

## 6. Lessons learned (2026-09-12 .. 2026-09-23)

1. A publication step that can disconnect the runtime stays off by default until
   every input it needs exists: `PUBLISH_CERTIFIED = True` would have killed the
   first widen session after the stance passed (fixed by #542).
2. Reuse is decided by per-node files, not run-level summaries (the r13 run's
   run-level records are stale, yet auto-trunk reuses it). Offline check: compare
   the node's `task_sha256` and `gate_sha256` with `derive_stage_task_fingerprint`
   and `gate_config_sha256(gate_config_view(...))` at the checkout.
3. The stance duty rail is the binding constraint at r13: seed 43 passed reward
   and horizon and failed unsupported duty (0.0323 / UCB 0.0350 vs 0.02). A failed
   panel is a measured deficit; re-rolling it does not help, another seed does.
4. Widening beats retraining whenever the parent's physics digest, `nq`/`nv`/`nu`,
   `action_dim` and obs + 3 match and the crossed revisions were fingerprint-only;
   the July velociraptor and brachiosaurus runs fail those conditions and are
   fresh starts. Check the identity gate offline before booking Colab time.
5. Split long chains across Colab sessions on purpose now that
   `TRUNK_FROM = "auto"` picks the certified stance up (brachiosaurus: 6M + 16M).
6. A feature built beside reserved hooks instead of through them (the pilots
   ignored `BaseDinoEnv._draw_episode_command`, `GATE_KINDS`,
   `find_certified_ancestor` and the stage TOML loader) costs more to fold back
   than it saved; the design of record had already named hook, kwargs and gate.
7. A node added in place to a run whose bundle is already `complete` never
   reaches the run-level records: the chain loop's bundle write refused it
   after the node had trained and halted "Run all" (2026-09-23); since
   consolidation PR-14a the resolve cell (or, for a node it cannot predict,
   the chain loop) refuses such a session before anything is trained or
   written, and names the fix. Train later
   nodes in a fresh run whose `TRUNK_FROM` names that run. A `partial` bundle
   is rebuilt by the next node trained or judged in it; a session that only
   reuses a complete run's nodes writes nothing into it (the zero-action cell
   no longer rewrites a complete run's copy either), while one that only
   reuses a `partial` run's nodes in a new runtime records a session in its
   `provenance.json` and stops at the bundle-verification cell (§8, "Verify the
  result bundle"; KNOWN_ISSUES, LOW); and
   per-node artifacts are written immediately.
8. Two seeds at a stance bar of two is reachable only by widening the r11
   parents or training fresh r13 seeds; backfilling the r11 verdicts does
   nothing for reuse (rules 3 and 6 refuse pre-Phase-C archives).
9. A collapse backstop whose floor sits below what the untrained or the
   warm-started policy already scores arms on initialisation and ends the stage
   at the first exploration dip, and no run record says it stopped early
   (dibothrosuchus `20260923_020654`, 2026-09-23). Replay the shipped
   `evaluations.npz` through `EvalCollapseEarlyStopCallback` before reading an
   early stop as a collapse.
10. A cell that runs after the bundle is sealed must not write under
   `RUN_DIR`. The curves cell's saved PNGs stopped every completed "Run all" of
   sessions 1–3 at the cleanup cell's bundle check, so no runtime was
   auto-released and the three bundles stopped validating, unnoticed for three
   sessions (found 2026-09-23 while mapping PR-14). The pin that executes the
   curves cell covers it; a new post-seal cell needs the same.

---

## 7. Open questions and risks

### Open choices of 2026-11-26

*2026-11-27 (D-D78): the choices that the maintainer's decisions of
2026-11-26 recorded as D-D70 to D-D78 and their changes (#704, #705) left
open, as they stand after #703, and (question 14) the walk pilot that #703's
choices wait on (D-D62, and its decisions of that day, D-D64 to D-D66). Each
names the models it affects and where the behaviour is today; the older
questions follow. One choice was settled by the order of events before this
list was recorded: whether to seal run `20261121_175147` and train a second
r11 T. rex seed before #703, or to retrain the T. rex stance afresh after
it. #703 comes first, so every T. rex stance trains afresh on physics r12,
and the seal D-D73 (2) decided now needs the pinned `REPO_REF` of section
3's note of this date and gives a record only.*

1. **Sealing run `20261121_175147` (the T. rex; the target of any run that
   never wrote a bundle, all models).** (a) Is the seal still wanted? D-D73
   (2) seals it with the publish cell, the option that read "Sealing 175147
   then takes a short Colab session with no training", while
   `20261121_175142` and `20261121_175427` stay as they are. Since #703 a
   seal needs `REPO_REF` pinned to `2c1039f4c`, and the sealed bundle is a
   record only, which no r12 seed counts and no later node can start from
   (section 3's note of 2026-11-27, the T. rex's step 4). The run records no
   target, so the publish cell trusts `BEHAVIOR`, and only
   `BEHAVIOR = "stance"` (the label at that pin) seals it; a longer chain could continue in it only
   at that pin, on r11. (b) If its `stage_config.json` records the switch-off recipe
   `054ab483`, not `c64211e8`, seal it all the same? (c) Should the storage
   or the resolve cell record the session's target at first write, a library
   change, so the cell can check every run?
2. **Late replicates into a complete bundle (the T. rex and Velociraptor
   holds, the two that declare `certification_seeds = 2`).** The publish
   cell refuses every `complete` run, and only the hand-typed
   `save_run_bundle(chain_results(), model_id=MODEL_ID)` its message gives
   counts a late replicate into one. Should `PUBLISH_RUN = True` do so when
   the replication record is the only change, as the writer allows? On
   `main` it would not reopen the 2026-11-08 choice to leave
   `trex_stance_r10_ltsb_s44` at replication 1: that run is stranded.
3. **How the publish cell ends (all models).** Left `True` in a session
   that trains, it refuses the run the chain loop completed and stops Run
   all before the auto-disconnect, so the GPU stays allocated. (a) Keep the
   raise (today), (b) call `halt()` and then raise, or (c) print that the
   run is published and skip? (d) Should it flush Drive itself on success
   (`drive.flush_and_unmount()`), which its pinned rule that it releases
   nothing forbids today?
4. **`sim_dt` in verdicts (both Compsognathus models).** The chain loop's
   same-run REUSE branch re-enters a verdict without the control step, so a
   summary it writes for a reused Compsognathus node shows half the sim time
   (the publish cell takes the step from the task's env). Add `sim_dt` to
   `gate_verdict._PERSISTED_STAGE_RESULT_KEYS`? It moves no digest, but
   every new `gate_verdict.json` changes.
5. **Three publish-cell rules to confirm (all models).** (a) It publishes
   any verdict judged in the run, even one whose task or gate digest no
   longer matches the checkout (the chain loop raises on such a node).
   (b) It refuses a run holding a judged node the bundle would leave out
   (off the chain, or below the failed node), which then needs a hand-typed
   call. (c) It is a subsection of section 6, so sections 7–9 keep the
   numbers that docs, tests and records cite.
6. **Run ids (every model; the storage cell,
   [DRIVE_LAYOUT.md](DRIVE_LAYOUT.md#run-ids)).** (a) Refuse an id that
   another model holds only under the other algorithm, which the banner only
   names today? (b) Refuse re-entering a run when another model's run has
   the same id (the stray Velociraptor run `stance6_r10LTSB_s60` stays,
   D-D76)? (c) Keep a new id to ASCII letters (`café_s42` is refused)?
   (d) Make a new id start with a letter or digit (`-s42` is allowed)?
   (e) Search the trees under the ids D-D33 retired, which the rules skip,
   and give `widen_checkpoint --to-stage-dir` and the command line's
   `--output-dir`, which check no id, the same check?
7. **Each species' robot design (D-D75).** Two species have a robot
   model: the Compsognathus, revision B, and the Triceratops, the 60 cm
   design its build adopted (the build's D41); the T. rex's 75 cm and 60 cm
   bodies are paused studies, the Velociraptor's and the Dibothrosuchus's
   concepts are on paper, and the Brachiosaurus and the Allosaurus have none
   ([hardware/README.md](hardware/README.md)). Which design, if any, does
   each other species adopt?
8. **The Compsognathus scans (both embodiments, scanned apart).** (a) Keep
   the repository's 20 ms debounce, which is one control step at their
   0.02 s and so no debounce at all, or floor it at two steps (40 ms), the
   count it has on the other five models? (b) Both hold stages start at
   `log_std_init` −2.0, which D-D26 puts at the anatomical plant's noise
   cliff: should the default grid reach further than 0.5 below the learned
   value for them?
9. **The Allosaurus scan's horizon.** Keep the locomote stage's full 3000 steps,
   about three times the T. rex's cost, or default to a shorter
   `--horizon`? On the live locomote stage a course completion no longer ends the
   episode, so it costs no stand.
10. **How a scan is read (all models).** (a) The answer: the largest value
    at which every episode stood (the headline today), or the largest below
    the first failure (recorded beside it)? (b) The bar: 120/120 (today), a
    per-stream bar or a confidence bound? (c) Add a fresh-seed panel at the
    answer (for example seeds 7042–7081; pilot 3's check found 1 fall in 160
    fresh-seed episodes at its −2.0)? (d) Lift-offs from the touch sensors
    (today) or from the costlier floor-truth recorder pilot 3's probe used?
    (e) Centre the grid on the largest learned `log_std` (today) or on the
    mean?
11. **A hold probe's warning (the six models whose hold stage declares no
    filter probe: every model but the T. rex).** Every hold stage that
    does not declare `hold_probe_filter_hz` logs "hold_probe_filter_hz
    entry is not a number: None; ignoring it" at its end
    (`environments/shared/reporting/stage_artifacts.py`). Removing it
    changes training's log output: may a later change do so?
12. **The run index's reads (all models).** An index row of a
    certification-tree run reads each stage's `stage_config.json` once, so
    its `never counts` marker covers every `run_exclusions` rule, at one
    small Drive read per stage per run on every rebuild (after every
    bundle). Keep it, or mark in the index only what `provenance.json` and
    the verdicts show, and every rule on the page?
13. **What promotion waits for (D-D77; the T. rex and Velociraptor holds,
    and any other model's).** D-D77 has promotion into `results/` wait
    until the T. rex physics-r11 and the Velociraptor physics-r5 holds
    certify, and note 24 retired both plants, so neither hold can certify
    on `main` now. Does promotion wait for the same two models' holds on
    their current plants (T. rex physics r12, Velociraptor r6), for another
    set, or for none? And does one seed, `provisional` under
    `certification_seeds = 2`, meet "certify", or must two seeds?
14. **The locomote pilot (every model; #703's D-D62 and D-D64 to D-D66,
    outside the decisions above).** Five of #703's choices wait on "the
    pilot", a learned locomote policy that no record names: the walk profile's bars, provisional
    (D-D62 (16)) and "to be frozen from a pilot"; a quadruped pair's
    touchdown phase as a gait measure, which no module computes and which is
    "the pilot's to promote" (D-D62 (16)); whether `longest_stop_s` becomes
    a bar, per panel or per episode (D-D65 (2)); the collapse drop fraction,
    0.5 on the T. rex, Velociraptor, Brachiosaurus and Dibothrosuchus
    locomote stages, where from a reference walker's level a return to standing stops
    the Velociraptor's locomote run on 84.7% of evaluation seeds, seed 42 included
    (D-D66 (3)); and whether a
    quadruped's start overshoot is charged (D-D66 (4)). Which locomote run is the
    pilot: the first learned locomote policy of any model, or a chosen model's? Does
    it train in the screen tree (`RUN_KIND = "screen"`, as the 2026-11-24
    note in section 3 puts a pilot, so it never certifies or becomes a
    trunk) or in the certification tree, judged at the provisional bars?
    And which model pilots first? The figures are in
    [KNOWN_ISSUES.md](KNOWN_ISSUES.md) (the locomote gate's entry, and the D-D66
    update of the `collapse_peak_floor` entry).

### Earlier questions and risks

- Does a widened stance reproduce its panel under the new interface? Answered
  yes, to every printed digit: T-Rex seed 44 (r11 → r13, session 1, 2026-09-20:
  3408.3 ± 88.5, full-horizon 1.0000, duty 0.0069 / UCB 0.0117 on both sides)
  and compsognathus seed 42 (r1 → r2, session 2, 2026-09-21: 2801.6 ± 51.2,
  full-horizon 1.0000, duty 0.0131 / UCB 0.0141 on both sides).
- Settled 2026-09-19: the canonical `alg_cls.load` path had never crossed an
  interpreter boundary (the r13 run warm-started from its own stance under one
  image), and the first cross-interpreter load — the widen tool's
  self-verification of the r11 parent under the 3.13 image — killed the
  kernel. Every load now goes through `policy_loading.load_sb3_model`;
  `behavior_checkpoint._load_ppo`'s own `custom_objects` guard is redundant
  with it and goes with PR-12 as planned.
- Two dated task-fingerprint valves (`allow_unfingerprinted`, the schema-v1 valve)
  may be dead on r13 species (~60-line follow-up once no r11 parent is left to
  widen, which holds since 2026-09-20: the seed-44 parent is widened and the
  seed-42 parent's widen is superseded); task lineage may need
  `parent_normalization_sha256` (~15 lines).
- `EpisodeManifestRecorder` (per-episode terrain manifests) must survive PR-12 as
  an info key under `train_base`'s Monitor/DiagnosticsCallback;
  `read_recipe`'s allowed-`[env]`-keys check (the species constructor's
  signature since PR-9 deleted `canonical_env_parameters`) must be re-homed
  in `load_stage_config` by PR-11, before `read_recipe` goes with PR-12.
- PR-8 moves single-template recipes from a Bernoulli `flat_probability` draw to
  balanced blocks: a distribution change to state in the decision record.
- PR-9 touches five species constructors and the fingerprint carve-out
  (`MJXEnvConfig` and the MJX reward kernels left with cleanup PR-B, D-D17);
  acceptance = no committed `task_sha256` moves (`test_phase_c_interface.py`)
  and `plant_contract --check` reports no interface change, on every species.
  PR-9 leaves the frozen MJX interface core untouched.
- CI: PR-3 (#546) dropped the SB3-free suites from the `test-sb3` job (the `test`
  matrix already runs them) and moved the full six-species and
  four-notebook-parameter sets to the nightly schedule and the `full-ci` label,
  keeping one real-PPO smoke per body of work on every PR; the union coverage
  gate `fail_under = 70` read 90 percent on its CI runs and is re-measured again
  after PR-12/PR-13. *2026-09-30 (cleanup CU-9, #574): with the certification
  scripts and harnesses counted, the union reads 19,626 statements, 2,405
  missed, 88 percent on #574's CI (87.75 measured locally; 91.24 before).*
  *2026-10-01 (cleanup CU-14a, #581): the `test` matrix is six jobs, three
  Pythons × {shared, species}; the plant-contract job no longer re-runs its
  tests; pull requests and pushes skip the robot's six real-training
  parametrisations of `test_compsognathus_longipes_training.py` (the cleanup plan's
  decision 10 (a)), which the nightly schedule and `full-ci` still run.*
- The SB3 notebook's Drive-mount block and `_ACTIVE_RUN_ID` memo are still
  candidates for D-D7-style moves (the JAX notebook, which carried copies of
  both, left with cleanup PR-B).
- The plan's per-event `command_tracking/v1` statistic and the
  worst-of-heading-bins floor have no implementation anywhere (D-D6's second
  kind is new work). *2026-11-27: D-D61 (#703) implemented
  `command_tracking/v1`
  (`environments/shared/curriculum/command_tracking_gate.py`: walk and
  follow profiles, per-event settle and dwell, and the follow profile's
  paired reference comparison), and every committed walk declares it
  (D-D62); only the worst-of-heading-bins floor, if it is still wanted, has
  no implementation.*
- Totals uncertainty: PR-12's −5,300 depends on D-D5 and on how much of
  `test_behavior_species_training` survives; band 9,000–12,000 lines.
- Velociraptor: [investigations/VELOCIRAPTOR_STAGE1_BASIN_INVESTIGATION.md](investigations/VELOCIRAPTOR_STAGE1_BASIN_INVESTIGATION.md)
  (2026-07-20) left a pending Commit B validation; the fresh r10 stance run
  (session 3, `20260922_125248`, 2026-09-22) is the first data since: PASS
  under `reward_and_length/v1` with a thin length margin (section 2). The
  Commit B validation itself is still unrecorded.
- **Dibothrosuchus and Brachiosaurus walks.** On 2026-12-12 the two
  locomote configurations stopped paying the persistent diagonal touchdown
  history. Both walks and their direction and terrain tasks have new task
  fingerprints. Use fresh training for those tasks. Inspect actual footfalls
  and command tracking, including the three-legged skid seen in the old
  Dibothrosuchus re-run (section 3, session 4). Whether a gait emerges
  within the 12M and 16M step budgets remains open.
- A gait gate without reward changes (2026-09-28): today's rewards pay the
  hoppers (T-Rex's walk reward pays forward speed and an unconditional alive
  bonus while airborne, and nothing pays alternation; the audit's §5), so the
  gait plan warns that a gait gate alone turns each retrain into an 8 h FAIL,
  and recommends pairing the gate with per-species reward revisions
  ([GAIT_QUALITY_PLAN_2026_09.md](GAIT_QUALITY_PLAN_2026_09.md) GQ-5, open).
- The T-Rex stance on r8 (2026-10-07): one config trained into two basins
  (seed 44 escaped the early hop regime between 5.0M and 6.0M, seed 42 locked
  into a 12.5 Hz hop at 6.5M), and why is not established at n = 2. Whether
  the D-D27 start (`log_std_init = -1.5`) changes that split and whether the
  learning rate the recipe's falsified prediction names matters are open;
  whether a certified stance must be heading-robust (both r8 stances fall
  when spawned 90° off their training heading) was decided on 2026-10-07 and
  carried out on 2026-10-11 for the T-Rex and the anatomical compsognathus
  (heading-free observations, D-D31, and the six-heading certificate, D-D32)
  ([investigations/STANCE_HACK_AUDIT_2026_10.md](investigations/STANCE_HACK_AUDIT_2026_10.md)
  §9 and §10; [KNOWN_ISSUES.md](KNOWN_ISSUES.md)).
- Phase B items deferred by the maintainer on 2026-09-13 stay deferred
  ([BEHAVIOR_RECIPES_PLAN.md](BEHAVIOR_RECIPES_PLAN.md) §10).

---

## 8. How to continue

### First steps in a new session

1. Start a new run with the new names (section 1's notes on decision D-D82's
   second and third changes): a run from before decision D-D82's second or
   third change is not resumed, re-entered or reused as a trunk.
2. Read this file; then [CONSOLIDATION_PLAN_2026_09.md](CONSOLIDATION_PLAN_2026_09.md)
   if touching code, [BEHAVIOR_RECIPES_PLAN.md](BEHAVIOR_RECIPES_PLAN.md) §4–§6
   for the design and decision ids, and the Phase C entry of
   [KNOWN_ISSUES.md](KNOWN_ISSUES.md) ("Training / RL") before any widen session.
3. Continue with the next PR in the order the plans set: the deferred cleanup of
   [CLEANUP_PLAN_2026_09.md](CLEANUP_PLAN_2026_09.md) §3.1 item 5, then the consolidation sequence of
   [section 4](#4-consolidation-the-remaining-prs) from PR-8, on the session branch, one PR at a time,
   restarting the branch from `main` after each merge; the consolidation plan's status table says which have
   landed. A PR records the landing of the one before it only in the two places the one-landing-record rule
   names ([README.md](README.md#conventions)): that table and the CHANGELOG entry. On 2026-10-05 the
   maintainer paused the sequence after PR-10 until one or two species walk well (the status table's
   "Pause after PR-10" row): the next work is training the walkers, and PR-11 resumes in a later session.
4. Check Drive for run directories newer than 2026-09-17 (through the Drive
   connector when the maintainer has attached one) and update
   [section 2](#2-certified-checkpoints-on-drive) here (the survey stays frozen).
   Each model's `reports/INDEX.md` lists its runs by state (#705,
   [DRIVE_LAYOUT.md](DRIVE_LAYOUT.md#the-reports-tree)), once the Drive
   summary notebook's last cell has built it (section 3's note of
   2026-11-27).
5. Before any cleanup PR, read [CLEANUP_PLAN_2026_09.md](CLEANUP_PLAN_2026_09.md): §2 for the decisions,
   with the outcome of each one taken, §3 for the PR order and §3.5 for the KNOWN_ISSUES entries each PR
   closes, §4 for the retirement's acceptance checks (its frozen MJX interface core is deleted: see §4.1's last amendment), and §7 for the
   do-not-do list. On any change that claims to move no digest,
   run `python -m environments.shared.harnesses.digest_snapshot --block-optional-backends --check`
   from the repository root, with the canonical MuJoCo: it compares the full
   run with the committed golden, `configs/digest_snapshot.generated.txt`,
   and names every line that moved; CI's plant-contract job runs the same
   check on every pull request (D-D22). A PR that moves a digest on purpose
   regenerates the golden with `--write` and commits it in its own diff. To
   compare a checkout older than the golden, run the harness by file path,
   with `PYTHONPATH` set to the checkout it measures, on the base and the
   head, and `diff` the two outputs (the cleanup plan's §4.4). A refactor of
   reward, info or termination code also diffs `--exact` (bit-exact: the 21
   stages and the behavior recipes) on the base and the head, on one machine:
   the golden's `reward` lines are rounded and cannot see an ulp (CU-11).
6. Before any gait work, or any training session that builds on an audited
   node (section 2) or is session 4 or 5, read
   [GAIT_QUALITY_PLAN_2026_09.md](GAIT_QUALITY_PLAN_2026_09.md) and its evidence,
   [investigations/GAIT_AUDIT_2026_09.md](investigations/GAIT_AUDIT_2026_09.md).
   The plan's §2 lists the decisions GQ-1..GQ-18, all open on 2026-09-28
   (GQ-6 and GQ-7 taken for the hold stage only on 2026-10-06, as D-D23; its §11); its
   §6 puts every gait code PR after the 0.3.9 cut and, by the maintainer's
   choice of 2026-10-02, after the deferred cleanup (the cleanup plan's §3.1
   item 5); its §10 is a prompt for continuing the gait work in a fresh
   session.

### Branch and validation rules

- Automated sessions develop on the branch the session names, restart it from
  `origin/main` after each merge, commit with clear messages, push to that
  branch when the work is complete, and never push elsewhere.
- Before a push: `ruff check .` and `ruff format --check environments/`, with the
  pinned ruff (0.16.9; on the whole tree it would also format the notebooks and
  the Python blocks in Markdown files outside `environments/`, which CI never
  checks);
  `mypy environments/ --ignore-missing-imports` with SB3 and torch installed, as
  the SB3 job runs it, reporting no errors (D-D18); `pytest environments/shared/tests/`
  in chunks; `pytest environments/<species>/tests/`; the notebook checks (every
  code cell parses, as `.github/workflows/python-ci.yml` does; an edited notebook
  round-trips through `json.dump` with `indent=1`, the plan's §5 PR process); the
  SB3 job for trainer changes. The review container is a venv with SB3 2.9.0,
  torch and mujoco 3.10.0, without JAX (no test uses it since the frozen MJX
  interface core was removed, `configs/plant_versions.toml` note 23) and
  without IPython (since the notebook-only PR-12 slice deleted
  `test_behavior_notebook.py` no test needs it).
- Operational choices of 2026-09-20 (moved from section 5 by cleanup CU-17): the
  full six-species and four-notebook-parameter SB3 sets run nightly and under
  the `full-ci` label (PR-3); if a PR run drops the union coverage gate below
  70, the measured number and a proposed floor are reported rather than the
  floor lowered; the session results (`gate_verdict.json`, `widen_report.json`,
  `hold_gate_report.json`) are read from Drive through the maintainer's Drive
  connector when a session ends.
- Never write an AI model or vendor name into repository files; cite PR numbers,
  branch names or "the maintainer".

### Doc conventions (from [README.md](README.md))

The conventions are kept once, in [README.md](README.md#conventions): where a new
document goes, how a dated one is corrected, how decision ids are used, links,
the root README's scope and the one-landing-record rule.

### The widened-interface template note

[investigations/TREX_STANCE_WIDENED_INTERFACE_2026_09.md](investigations/TREX_STANCE_WIDENED_INTERFACE_2026_09.md)
is a template with placeholders for Sessions 1 (seed-42 widen of
`20260810_145546`), 1b (recovery freeze re-roll), the seed-44 repeat, 2 (the C½
walker) and 3 (stand). The Drive survey changed what was still
needed: Session 1 is **superseded** (seed 42 is already certified at r13 by
`20260914_123816`), Session 2 is **superseded** by that run's certified
locomotion, the seed-44 repeat is section 3's session 1 (`BEHAVIOR="stand"`, so
recovery trains in the same run), and Sessions 1b and 3 are **covered** by that
recovery node (the chain loop freezes the resolution from the widened handoff
first). Its §6 (appended 2026-09-19) records these supersessions; its §7
(2026-09-20) and §8 (2026-09-23) record the seed-44 run `20260920_010912`, whose
results fill the §1–§3 seed-44 columns (from the shipped `widen_report.json`,
`gate_verdict.json`, `stance_gate_report.txt` and `02_recovery/gate_resolution.json`);
the seed-42 columns stay empty with a pointer to `20260914_123816`.

### Where things live

| What | Where |
|---|---|
| Design of record, decision series | [BEHAVIOR_RECIPES_PLAN.md](BEHAVIOR_RECIPES_PLAN.md) |
| Consolidation sequence, per-PR file lists, target architecture | [CONSOLIDATION_PLAN_2026_09.md](CONSOLIDATION_PLAN_2026_09.md) |
| Remaining cleanup, the backend retirement and its frozen core, open cleanup decisions | [CLEANUP_PLAN_2026_09.md](CLEANUP_PLAN_2026_09.md) |
| Gait audit of the certified nodes (2026-09-28), the gait-quality plan and its open decisions GQ-1..GQ-18 | [investigations/GAIT_AUDIT_2026_09.md](investigations/GAIT_AUDIT_2026_09.md), its evidence files in [investigations/gait_2026_09/](investigations/gait_2026_09/README.md); [GAIT_QUALITY_PLAN_2026_09.md](GAIT_QUALITY_PLAN_2026_09.md) |
| Stance-hack audit (2026-10-06) and the floor-truth hold gate `hold_quality/v2` (D-D23) | [investigations/STANCE_HACK_AUDIT_2026_10.md](investigations/STANCE_HACK_AUDIT_2026_10.md); `environments/shared/gait/` (the measurement), `environments/shared/curriculum/stance_gate_v2.py` (the statistic) |
| Digest snapshot (every plant, policy, stage, recovery and behavior digest and the 21 stages' reward, info and termination captures, one value per line; `--exact` for a same-machine A/B) | `environments/shared/harnesses/digest_snapshot.py`; its committed golden, which CI checks, `configs/digest_snapshot.generated.txt` |
| Drive state as surveyed 2026-09-17 | [investigations/DRIVE_RUN_SURVEY_2026_09.md](investigations/DRIVE_RUN_SURVEY_2026_09.md) |
| Bundle layout, `gate_verdict.json`, `ancestors/` records | [RESULT_BUNDLES.md](RESULT_BUNDLES.md) |
| The Drive tree, each model's run reports and run index, the run-ID and placement rules | [DRIVE_LAYOUT.md](DRIVE_LAYOUT.md); `environments/shared/scripts/run_report.py`, `environments/shared/reporting/run_index.py` |
| The locomote warm-start noise scan (D-D72) | `environments/shared/scripts/warm_start_noise_scan.py` |
| Plant identities and the widen contract | [PLANT_CONTRACT.md](PLANT_CONTRACT.md), `configs/plant_versions.toml` |
| Reuse rules 1–7, trunk selection, widen and backfill tools | `environments/shared/ancestors.py` (`find_certified_ancestor`, `select_trunk`); `environments/shared/scripts/widen_checkpoint.py`, `environments/shared/scripts/backfill_gate_verdict.py` |
| Gate digests and task fingerprints | `environments/shared/curriculum/gate_schema.py` (`gate_config_view`, `gate_config_sha256`), `environments/shared/task_fingerprint.py` (`stage_task_fingerprint`, the stage-level helper every derivation site calls, and `FINGERPRINT_BACKEND`; `derive_stage_task_fingerprint` beneath it) |
| Policy loading: SB3 archive loads, the VecNormalize sidecar lookup and the SB3 import helper | `environments/shared/policy_loading.py` (`load_sb3_model`, `load_sb3_checkpoint`, `resolve_vecnorm_path`) |
| One `stage_config.json` reader, the repository root, the sha256 pattern and the record field validators | `environments/shared/config.py` (`read_recorded_stage_config`, over `file_io.read_json_object`); `environments/shared/paths.py` (`REPOSITORY_ROOT`; `plant_contract.constants` binds it and is the patch point); `environments/shared/record_fields.py` (`SHA256_DIGEST_PATTERN`, `is_sha256_digest`, the validators) |
| The notebook, its pins, the changelog | [notebooks/sb3_training.ipynb](../notebooks/sb3_training.ipynb); `environments/shared/tests/test_sb3_notebook_pins.py`; [CHANGELOG.md](../CHANGELOG.md) |
