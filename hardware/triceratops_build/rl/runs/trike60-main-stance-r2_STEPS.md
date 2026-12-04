<!-- Step sheet for the 60 cm robot's second stance round on the main pipeline (model triceratops_horridus/robot): two
runs, seeds 42 and 43, started together. Decisions D66 (a full round on two seeds in place of short trials) and D67
(its settings: Colab as before; in stance.toml spin_penalty_weight 0.02 -> 0.2 and smoothness_weight 0.02 -> 1.0, and
checkpoint_archive_every_timesteps = 100000; hop watch off; D60's sixteen bars unchanged, with the report-only "sound
but tight" reading of 2.7 fixed before the run), DECISION_LOG.md; F32 (the first round's result, section 0); and, as
in the first round, D60 (the bars), D61 (the notebook as it is, a second session if the cap stops a run) and main's
decision D-D80 (the handoff choice of 2.1). Its form follows the first round's sheet
(runs/trike60-main-stance1_STEPS.md, FINAL 29 Nov 2026), section by section. "cell N" is the 0-based cell index in
notebooks/sb3_training.ipynb and "line L" a line of that cell's source. The two lines a stop prints before the
runtime disconnects, "Flushing Google Drive writes..." and "Disconnecting runtime in 5 seconds...", are not the
notebook's: environments/shared/notebook_runtime.py prints them (:42, :46).

THE COMMIT OF SECTION 1, filled in on 4 Dec 2026 after the settings pull request, kuds/mesozoic-labs#712, merged:
  15738acce6311a8e400efb16bb5a08e649193c1b (15738acc), main's merge commit of the pull request ("Merge pull
  request #712 ...", 4 Dec 2026, 01:07 UTC; its parents are 3b6b4576 and the pull request's head fe7d8176), used in
  sections 1, 2.1, 2.7, 3.1, 3.4, 3.8 a, 4.2 and 8.4.
  If main moves before the run, I first run every check of the record below again at the newer commit (2.7's
  validation with a clone of it as --repo included). If any digest of 2.1 moves, or any other check differs, I tell
  you, and nothing runs until it is settled (a moved digest is then corrected in 2.1). I add a dated record of these
  checks. Only then do I send you that commit and the sheet again, with the commit in section 1, 3.1, 3.4, 3.8 a,
  4.2, 2.7's clone and 8.4. The dated records of 15738acc (the record below, 2.1's "Checked again at 15738acc" and
  2.7's "Again on 4 Dec 2026") stay as written.
  Words in angle brackets (<name>, <steps>, <N>, <path> and the like) stand for what the screen shows, as in the
  first sheet.

THE LEAD'S CHECKS BEFORE USE.
Done on 3 Dec 2026, on the settings pull request's tree (not on main yet): first at its commit ebbc894a, which is main
3b6b4576 with the change, then at its head fe7d8176, after two review commits the same day (f6ff029d, fe7d8176). The
change touches no notebook and no library code. At fe7d8176 its 15 files are:
    - the robot's stance.toml and locomotion.toml;
    - the digest snapshot;
    - three shared test files (two tests and the golden rollout's capture module,
      environments/shared/tests/none_stage_rollout_golden.py) and a test fixture;
    - the robot's env test (environments/triceratops_horridus/tests/test_robot_env.py), which now pins the walk's
      three stand weights: drift 0.5, smoothness 1.0, spin 0.2;
    - five documents (CHANGELOG.md, docs/NEXT_STEPS.md, docs/ROADMAP.md, docs/TRICERATOPS_ROBOT_PORT_2026_11.md and the
      robot's README) and two website files.
Since ebbc894a, stance.toml has changed in one comment only: its parsed values are equal (tomllib). The snapshot,
locomotion.toml and the notebook have not changed.
  - The values of 2.2 and 2.3 against its stance.toml at fe7d8176, key by key: "22 values checked (16 bars, 6
    backstop), 0 differ"; the six other values of 2.3: "6 other values checked, 0 differ"; the two weights of
    section 1: "2 env weights checked, 0 differ"; and the file's whole curriculum key set against the sheet's: "file
    curriculum keys 28, sheet keys 28", none on one side only. Read with Python's tomllib: [curriculum] holds 28 keys
    (the first round's 27 and checkpoint_archive_every_timesteps); [env] differs from 3b6b4576's only in the two
    weights; [stage], [ppo] and [sac] are unchanged.
  - The three digests of 2.1: the robot stance's task_sha256 and gate_sha256 in the pull request's
    configs/digest_snapshot.generated.txt, and the measurement, task and gate in the header of a one-seed zero-action
    stance_gate_report.py run on that tree (its verdict is FAIL, as one seed is fewer than the 40 the bound needs; only
    the header is read): "5 digests checked, 0 differ", at ebbc894a and again at fe7d8176.
  - The notebook names and lines, at ebbc894a, on that tree's notebook (unchanged since 3b6b4576), with the first
    sheet's lists: "88 strings checked, 0 missing"; the library lines and the notebook lines added after its reviews:
    "25 more strings checked, 0 missing"; the D-D80 strings: "26 D-D80 strings checked, 0 missing". The notebook and
    the library code are not among the pull request's files, so these were not run again at fe7d8176. The lines this
    sheet quotes that the first did not (the run index block of 3.8 c, the zero-action lines of 3.8 e and 4.6 b, the
    wrong-SEED refusal of 8.3, the drifted-environment line of 4.6 b and its seven field names, and 4.2's two
    refusals, the resume's task refusal and the judge's), in the notebook and library code at fe7d8176: "19 new
    strings checked in the source, 0 missing"; the printed lines of 3.8 c-e against the local runs' logs (below): "22
    printed lines checked in the local runs' logs, 0 missing"; and those quotations in this sheet: "13 quotations
    checked in the sheet, 0 missing". The wrong-SEED line of 8.3 is the lead's record of a local run (no log of it
    was kept); its source (provenance.py, the field order and the (recorded, new) pair) was read. The
    drifted-environment line and the judge's task refusal were checked in the source only: no run printed them.
  - The tool of 2.7 (rl/analysis/stance_sound_but_tight.py, sha256
    a65cf8a774a0b1a1676a942115d59634f8b251df59740d61372b2c300903830a): its validation with this copy (2.7), the six
    certificates reproduced with 0 differences and read as listed there, and the six negative controls given no
    reading (exit 3); the six certificates also read against the pull request's stance.toml at fe7d8176 (gate digest
    unchanged): the same outcomes. Its unit tests (rl/tests/test_stance_sound_but_tight.py): "65 passed".
  - The changes against the first sheet in 3.8 c-e and 8.3 were taken from local runs of the notebook's cells 3, 4, 6,
    8, 9, 11 and 13 (not on Colab: Drive was a local stand-in holding the first round's two runs, rebuilt from their
    downloaded files) for both new RUN_IDs at 3b6b4576 with D67's stance.toml (the lead's mapping, 3 Dec 2026).
Again at the commit of section 1, 15738acc, 4 Dec 2026 (01:08-01:20 UTC, after main was fetched at 01:08; on a
fresh clone of it and on its files taken with git archive; the lead's sandbox):
  - Its files are the pull request's head's: git diff fe7d8176 15738acc is empty, and nothing else had merged into
    main since 3b6b4576 (git log --first-parent). git diff --stat 15738acc^1 15738acc lists the same 15 files as
    above ("15 files changed, 230 insertions(+), 205 deletions(-)").
  - Every check above again on it, from its committed stance.toml, snapshot and notebook: "22 values checked (16
    bars, 6 backstop), 0 differ", "6 other values checked, 0 differ", "2 env weights checked, 0 differ", "file
    curriculum keys 28, sheet keys 28" (none on one side only); "5 digests checked, 0 differ" (the task digest
    unchanged, sha256:1a48efc9..., 2.1); "88 strings checked, 0 missing", "25 more strings checked, 0 missing", "26
    D-D80 strings checked, 0 missing"; "19 new strings checked in the source, 0 missing", "22 printed lines checked
    in the local runs' logs, 0 missing", "13 quotations checked in the sheet, 0 missing".
  - 2.7's validation with the clone of 15738acc as --repo (01:17:39-01:18:08 UTC, the tool at a65cf8a7...): the six
    certificates "REPRODUCED" with 0 differences and the same readings and exits as 2.7 lists; the six negative
    controls exit 3. All 51 output files are the same as the 19:10 run's on 3 Dec, but for the clone's stance.toml
    path, printed in the "bars" line and "toml" field of 14 runs' reports and summaries (28 files; on 3 Dec a clone
    of 3b6b4576, or for the six pr_ runs the pull request's worktree). neg_toml prints its altered copy's path on
    both days, and the three one-line controls print no stance.toml path. The tool's unit tests, run on the build
    branch (its copy of main's code is 3b6b4576's, whose gate code the pull request does not change): "65 passed"
    (01:18 UTC).
  - main's own CI on 15738acc: all 14 jobs passed (lint, build, plant-contract, plant-identity (windows),
    colab-install, deploy, the six test jobs on Python 3.11-3.13, test-sb3 and coverage), the last at 02:31 UTC; read
    at 02:35 UTC, when main was still 15738acc.
Reviews: one independent check, 3 Dec 2026: 17 findings (16 low, 1 medium), all applied in this draft, the
overlapping fixes to the tool of 2.7 as one; the dated note on D67's wording ([7]) is the lead's, in DECISION_LOG.md.
A second independent check of those fixes, 3 Dec 2026: 10 findings (9 low, 1 medium: the remedy for a FAIL that names
only the handoff choice was left to be chosen after the result), all applied in this draft. A third, narrow check of
those fixes, 3 Dec 2026: 6 findings, two of them the same (5 low, 1 medium: the re-judgment then fixed in 2.5 could not
run in the notebook without deleting a file from the run's folder, which this sheet forbids; 2.5 now counts such a run
as no seed, with nothing deleted), all applied in this draft. A fourth check of those fixes, 3 Dec 2026: 2 findings
(2.7's note on the 18:51 copy's sixth control; the handoff choice's times labelled as measured or estimated in 3.8 f
and 4.6 e-f), both applied. A check of the sheet as filled in for 15738acc, 4 Dec 2026: 7 findings, all low, all
applied. A narrow check of those fixes, 4 Dec 2026: 1 finding (low: the file count of the 4 Dec record and the
control neg_toml), applied, with three wording changes taken from findings it did not confirm (what happens if a check
other than 2.1's digests differs at a newer commit, the dated records that stay, and 2.7's validation lead-in). A
recheck of those, 4 Dec 2026: no finding confirmed; two wording changes taken from findings it did not confirm (which
runs print the clone's stance.toml path; a moved digest of 2.1 also stops the round until it is settled). A last
check of those, 4 Dec 2026: 1 finding (low: two of the one-line controls print a path, the report JSON's, though no
stance.toml path), applied.
-->

# Triceratops 60 cm: the robot's second stance round on the main pipeline, two seeds, on Colab. The steps.

*** FINAL, 4 Dec 2026. It runs only on the main commit of section 1, 15738acc (or one I send you later). ***

Everything here is a simulation on Google's computers. Nothing touches the robot. The policy this trains reads
simulator state the robot's own sensors do not give, so it cannot run on the robot as it is (the robot's README,
"Training").

Three rules for the whole sheet (as before):
  - If a line on screen differs from the line written here, stop (below) and tell me. Send me the line (a screenshot
    is fine).
  - Never change REPO_REF, SPECIES, EMBODIMENT, BEHAVIOR, ALGORITHM, N_ENVS, SEED, RUN_ID or CRITIC_PHASE of either run
    because an error message seems to suggest it. Never delete, move or edit anything in a run's folder on your
    Drive. I tell you when something changes.
  - A run keeps its settings; a run is never extended. A second session only finishes the same run (section 4).
What "stop" means in this sheet: until the run reaches its training (in a second session, the training of the rest
or, when nothing is left to train, the line that says so), stop means menu Runtime > Interrupt execution, then change
nothing and tell me. That point is, in a first session, the line "Timesteps: 11,000,000" of section 6 (3.8 f); in a
second session, the line in section 5 that starts "Checkpoint steps:" or "Nothing to resume:" (4.6 d). Once that line
has appeared, never interrupt the run: let it go on, and send me any line that differs. A red error stops the
notebook by itself; then follow section 5. Two runs train at once from the start (section 8): interrupt or release
only in a tab whose name and RUN_ID line you have checked (8.1).


## 0. BACKGROUND

    What the first round found, and what was decided since. Each figure names its file and date, and is labelled as
    in the first sheet: simulation (a result in the simulator), measured (a time or size read from a run's files),
    exploratory (scouting in the sandbox: short runs or re-reads, nothing judged), estimate or projection. Nothing in
    this section is a verdict of this round.

  0.1  THE FIRST ROUND (F32; runs/trike60-main-stance_MIDRUN_2026-11-30.md, its verdict sections, 30 Nov 2026). Two runs
       on Colab L4 runtimes, seeds 42 and 43 (trike60-main-stance1 and trike60-main-stance2), at main 3b6b4576, 11M
       steps each, under the first sheet.
       - Both certificates FAIL (simulation): 0/40 seeds clean at every heading, and 0/40 episodes clean at each of the
         six headings. Reward 1499.2 (seed 42) and 1499.3 (seed 43) an episode at every heading, against the statue's
         1500.0, and full horizon 1.0 at every heading: no falls, both rails held, the bars failed.
       - The judged checkpoints: robust_best_model in both, the 800,000-step save of seed 42 and the 600,000-step save
         of seed 43 (best_model was the same save in both, so the handoff choice rolled two grids).
       - They step in place (simulation; the certificate's 0 degree cell, medians of 40 episodes, seed 42 / seed 43):
         touchdowns 7.6 / 5.8 a foot a second (bar 0.25); all four feet down on 32 % / 52 % of the window's steps (bar
         98 %); the body slides 66 / 50 mm over the window (bar 0.8 mm); settle peak floor force 2.98 / 2.57 body
         weights (bar 1.23). Seed 42 also fails the lightest foot's load share (0.127 against 0.17) and the turn (34.5
         degrees against 25; 38/40 episodes).
       - The time (measured, from the runs' files on Drive): seed 42 trained 11,001,856 steps in 78,781 s (21.9 h,
         139.7 steps a second); seed 43's training ended 22.2 h after its provenance.json (seed 42's, 22.0 h). The
         handoff choice ran 59.6 and 59.0 min; the evaluations and the certificate after it 36.3 and 36.0 min to the
         verdict, and the bundle's manifest was written about a minute later. The verdicts came 23.6 h (seed 42) and
         23.8 h (seed 43) after each run's provenance.json, minutes inside Colab's cap of about 24 hours; both ended
         in their first session. (gate_verdict.json's duration_seconds, 22.9 h and 23.1 h, runs from the start of
         training to the end of the choice only.)
       Both runs count as seeds, so the two-seed reading of the first sheet's 8.4 was: neither seed passes these bars
       (simulation, main 3b6b4576; the MIDRUN file, "The two-seed reading").

  0.2  THE DIAGNOSTIC (D64, D65; runs/trike60-main-stance-diag_RESULTS.md, 1 Dec 2026; report only, simulation, in the
       sandbox from a throwaway clone; nothing trained, nothing certified, both FAIL verdicts stand).
       - Under the rule as written: seed 43 passed every check and answered S to all three questions (the stepping
         stops with the command filtered, the mean pose held, or the noise off); seed 42 stopped at the reproduction
         check V1 (one median 3.25 % apart against 2 %). With one seed through the checks, no reading about the cause.
       - Under a changed rule (your decision D65, labelled "changed after a result": seed 42 read at 5 %), the two
         seeds agree on one question only: with the policy's mean pose held from the first step, the stepping stops on
         both checkpoints.
       - No policy panel passes: none of either seed has more than 3 clean episodes of 40 (the statue 40/40). Where
         the stepping stopped, each panel still fails at least one of the window displacement (0.8 mm), the settle
         peak force (1.23 body weights) and, in seed 42, the lightest foot's load share (0.17); seed 42's pose held
         from reset fails the load share only (median 0.085), seed 43's the displacement only (median 1.75 mm).

  0.3  SCOUTING, 3 Dec 2026 (exploratory: in the lead's sandbox, on main 3b6b4576's code and the first round's weights
       unless said; nothing judged; its files stay in the sandbox's scratch area and are not committed; F32 and D67
       quote it).
       (a) Re-pricing the first round's recorded evaluations. On each run's own in-training evaluation panel (the same
           40 episodes at every evaluation, D-D80), the zero-action statue scores 1499.997 (seed 42's panel) and
           1499.996 (seed 43's) and outranks every recorded evaluation (to 9.9M and 9.5M steps), by 0.78 and 0.68 an
           episode over the best (1499.218 at 800,000 steps, 1499.314 at 600,000): the stepping is not the reward's
           optimum on that panel. Re-pricing the recorded reward terms with smoothness x50 and spin x10, D67's
           weights, raises standing still's lead over the best evaluation from 600,000 steps on (all stepping) from
           0.78 and 0.68 to 5.03 and 4.11 an episode. Over every recorded evaluation its lead is smaller, 4.06 and
           2.85: the best re-priced evaluations are earlier ones that barely step (seed 42's at 300,000 steps, both
           front feet unloaded together 0.041 of the time; seed 43's at 100,000, 0.003). Read from each
           run's gate_progress.npz as copied at 18:00 UTC on 30 Nov 2026 (evaluations to 9,900,000 and 9,500,000
           steps). This is arithmetic on recorded terms, not a training run: it does not show what a policy trained
           under the new weights does.
       (b) Short trainings, seed 42, at the first round's weights, each read on 40 episodes at 0 degrees from seed
           3042 with the build's report-only probe (rl/analysis/stance_floor_probe.py) against D60's bars:
           - a policy trained 4,096 steps: 40/40 clean (median slide 0.15 mm, settle peak 1.06 body weights). Its
             command is near zero (its varying part about 0.002 rms), so it is close to the statue. On its run's
             own selection grid (the handoff choice of 2.1: the 40 seeds from 2042 at all six headings) its saves
             were 40/40 seeds clean at every heading.
           - a policy trained 20,000 steps: 0/40 clean. All 40 episodes reach the horizon without stepping (median
             touchdown rate 0, all-feet support 1.0), and it fails three bars only: window displacement 40/40 (median
             2.25 mm, worst 3.78 mm; bar 0.8 mm), settle peak force 40/40 (median 1.46, worst 1.93 body weights; bar
             1.23) and the lightest foot's load share 14/40 (median 0.172, worst 0.158; bar 0.17). Its full
             six-heading certificate (the 40 seeds from 3042, rolled with main's stance_gate_report.py at 3b6b4576,
             15:22-15:38 UTC) reads the same at every heading: 0/40 seeds clean; with those three bars not applied,
             40/40 (the positive control of 2.7).
           - the same run's 40,000- and 60,000-step saves: 0/40 at 0 degrees, failing the window displacement and
             settle peak bars in all 40 episodes (median slide 9.9 and 15.4 mm), and starting to step (median
             touchdowns 0.04 and 0.12 a foot a second, under the 0.25 bar; at 60,000 steps all-feet support fails
             2/40 and touchdowns 1/40).
           One seed, one short run: it suggests that the three tight bars fail before any stepping, within 20,000 steps
           of training, but it is not a result about either seed of this round.

  0.4  THE DECISIONS (DECISION_LOG.md, 3 Dec 2026).
       - D66: config settings first (not new reward terms on main, and not the bar review first); then, in chat the
         same day, a full 11M-step round on two seeds in place of short trials.
       - D67: Colab as before, with the settings merged into main by a pull request you merge (PR
         kuds/mesozoic-labs#712, opened by me). In the robot's stance.toml spin_penalty_weight 0.02 -> 0.2 and
         smoothness_weight 0.02 -> 1.0, nothing else in its task or recipe changed. With them
         checkpoint_archive_every_timesteps = 100000, so that every 100,000-step checkpoint is kept (2.3): it was in the
         plan put to you that day, not in the question; it moves no task, gate or recipe digest, and it is in the merged
         settings (PR #712, merged into main as 15738acc); dropping it now would take a new commit of main and a new
         sheet. Hop watch off: each seed trains 11M steps.
         D60's sixteen bars unchanged, with the report-only "sound but tight" reading fixed here before the run (2.7);
         D40's revision still follows (D60). Seeds 42 and 43; this sheet.
       - What the pull request also changes (its own text and files): the walk's stand block (locomotion.toml,
         [commands.stand_weights]) restates smoothness 1.0 and spin 0.2, as main's rule D-D62 has it (a walk's zero
         command pays its stance's weights), so the walk's task digest moves (e3b19d6d -> 2a6093ab). The walk is not
         trained in this round.
       - The robot's env test (test_robot_env.py) now pins the walk's three stand weights (drift 0.5, smoothness 1.0,
         spin 0.2). A stance trained before the change, as the first round's (task sha256:1c41ef61...), is not to be
         resumed or re-judged on the new main. This is the pull request's rule, not a guard in the code: the task
         refusal stops only the resume of a stance cut off during training, while one cut off after its final save would
         be judged on the new main's task and get a FAIL (4.2). A re-judgment of the first round's runs under revised
         bars (D54) runs on a checkout of 3b6b4576 with those bars (the robot's README, "Training"; the pull request's
         CHANGELOG entry). At its head, fe7d8176, the pull request changes 15 files, none of them the notebook or
         library code.
       - The statue at the new weights (simulation, 3 Dec 2026, on the pull request's tree):
         zero_action_baseline.py --stage 1 --episodes 40 --seed 3042 printed "reward 1499.99 +/- 0.00 ... (40 of 40
         episodes reached the horizon)" (1500.00 at the old weights; exact means 1499.9887 against 1499.9967). Its
         zero command costs no smoothness, and spin about 0.009 an episode. The out-of-sample statue (seeds
         3082-3161) was not re-measured.


## 1. WHAT RUNS

    When:         once the banner above reads FINAL, at the commit of The code, below (PR kuds/mesozoic-labs#712,
                  the stance settings of D67, merged into main as 15738acc on 4 Dec 2026, 01:07 UTC).
    The purpose:  train the stance of the robot model triceratops_horridus/robot (stand on four feet at the home
                  pose for 20 s) again, with two reward weights raised (D67: spin_penalty_weight 0.02 -> 0.2,
                  smoothness_weight 0.02 -> 1.0; the first round stepped in place, F32, section 0). Use the main
                  pipeline's notebook, notebooks/sb3_training.ipynb at REPO_REF, as it is (D61), and judge each run
                  with main's six-heading stance certificate under the same sixteen bars as the first round (D60,
                  unchanged). Two runs, seeds 42 and 43, started together, each in its own copy and session
                  (section 8). The stance only, hop watch off (D67). The walk is a later session with a sheet of its
                  own.
    The code:     one commit of main, 40 characters, used both in the address (3.1) and in REPO_REF (3.4):
                    15738acce6311a8e400efb16bb5a08e649193c1b (15738acc, main after PR #712, merged 4 Dec 2026).
                  It holds D67's stance settings and main's decision D-D80 (the handoff choice of 2.1), which this
                  sheet describes. Do not use "main" itself: main can move between my check and your run; if it
                  does, I send you a new commit. Do not use 3b6b4576, the first round's commit: its stance has the old
                  weights, another task (2.1). If you already started a session on it, change nothing and tell me
                  first.
    The machine:  Hardware accelerator L4 GPU (the runtime type stays Python 3): the notebook's own setting (its file
                  asks for an L4). The times below are the first round's, measured on a Colab L4 (section 0;
                  runs/trike60-main-stance_MIDRUN_2026-11-30.md).
    The length:   11,000,000 steps, the stance's budget, per run. The first round, on this notebook and the L4,
                  trained seed 42 in 21.9 h (11,001,856 steps in 78,781 s, 139.7 steps a second) and ended seed 43's
                  training 22.2 h after its provenance.json. The new weights change two reward terms, not the
                  simulation, so I expect about the same (an expectation, not a measurement). After training, in the
                  same session, the handoff choice (2.1) ran 59-60 min in both runs. That was two grids, because
                  best_model and robust_best_model were one checkpoint; if they differ here, it is three grids, about
                  1.5 h (an estimate). Then the notebook's evaluations and the certificate took 36 min to the
                  verdict, and the bundle about a minute more.
                  Both verdicts came 23.6 h and 23.8 h after each run's provenance.json, minutes inside Colab's cap of
                  about 24 hours (the notebook's section 5). So this round sits at the cap. A third grid, a slower
                  runtime, or a PASS (which goes on into the notebook's section 8, not timed on this robot) can take
                  a run past it. Section 4 then finishes the run in a second session, most likely one that trains
                  nothing ("Nothing to resume: ... its final pair", 4.6 d). Be ready for it in both runs, at about the
                  same time. The kept checkpoints (2.3) add about 214 MB a run (an estimate, 8.2: 105 more pairs of
                  about 2.03 MB) to what the bundle hashes when it is
                  written: minutes, not timed. With the hop watch off, nothing stops a run early but the collapse
                  backstop (2.3). (D61's route stands: the notebook as it is, a second session if the cap stops a run.
                  If you want to change D61 now, tell me before the run.)
    Drive:        My Drive / mesozoic-labs / logs / triceratops_horridus / robot / ppo / trike60-main-stance-r2-s42
                  My Drive / mesozoic-labs / logs / triceratops_horridus / robot / ppo / trike60-main-stance-r2-s43

    The settings, all in the notebook's cells of section 1 and section 2 (3.4 and 3.5 below):
      REPO_REF the commit above, SPECIES "triceratops_horridus", EMBODIMENT "robot", BEHAVIOR "stance",
      ALGORITHM "ppo", N_ENVS 4, SEED 42 or 43 (by run), QUICK_TEST False, CRITIC_PHASE False, RUN_ID
      "trike60-main-stance-r2-s42" or "trike60-main-stance-r2-s43" (by run); everything else as the notebook has it.


## 2. HOW THE STANCE IS JUDGED, FIXED BEFORE THE RUN

  2.1  THE RULE, for each run on its own. The stance passes if and only if the notebook's certificate for it, main's
       six-heading stance certificate (gate kind stance_quality_heading/v1), gives the verdict PASS under the bars in
       configs/triceratops_horridus/robot/stance.toml at the commit of the session that judges it: the run's commit,
       which a resume keeps (4.2 pins the second session to it). The bars are listed in 2.2. A PASS counts only if
       stance.toml at the judging commit holds exactly the sixteen values of 2.2, the values of 2.3 and the two
       weights of section 1, and the head of the certificate's own report (01_stance/stance_heading_report.txt) names
       this measurement, task and gate:
         measurement  floor-truth/v2 (sha256:b77dd6fa03130218e26c85e9d5ba6b13e7d4f99d8d3b9f5db80a6f0da870a6b3)
         task         sha256:1a48efc96c67402c8907c568a9670e6493b410053777118f1975aea37eda37f1
         gate         sha256:182fd039fee0c91083e4dd4c2b438ac2d107e2efdd6da9d04bf8b99468438b9d
       (the measurement and gate are the first round's, and the statue panels' of 2.2; the task is new with the two
       weights (the first round's was sha256:1c41ef61...). All three are the head of a one-seed zero-action
       stance_gate_report.py run on the settings pull request's tree, 3 Dec 2026; the task and gate are also the robot
       stance's task_sha256 and gate_sha256 lines of that tree's configs/digest_snapshot.generated.txt. Checked again at
       15738acc, 4 Dec 2026: the same.)
       I check all of it against that commit and that report before anything else is read, and if any of it differs,
       no pass is claimed and I tell you.
       Nothing is judged during training. When training ends, still in the same session, the notebook chooses the
       checkpoint it hands on (main's decision D-D80). Each different one of robust_best_model, best_model and the
       final save stage1_final (two or three; two saves of one policy count once) is played on a selection grid of
       its own: the 40 seeds from 2042 (2042-2081) at the same six headings, scored by these same bars. They are
       ranked: a pass first, then the higher 95 % lower bound on seeds clean at every heading, then more headings
       passing, then the higher bound of the weakest heading; on a tie robust_best_model, then best_model, then
       stage1_final. The first is recorded in 01_stance/models/handoff_choice.json, so the checkpoint certified can
       be any of the three. The selection grid only picks: the "passed" values in handoff_choice.json are never the
       verdict. The certificate is then rolled once, on that checkpoint. It plays the 40 seeds from 3042 at six
       headings (-90, -45, 0, 45, 90 and 180 degrees, the whole scene turned), which share no seed with the grid
       (the code refuses a choice that does). An episode is clean only if it reaches the
       1000-step horizon and clears every per-episode bar of 2.2. At each heading the clean episodes must give a
       95 % lower bound of at least 0.80 and the panel must clear the two rails; and a seed counts as clean only if
       it is clean at all six headings, with the same 0.80 bound over the 40 seeds (37 clean seeds pass, 36 fail).
       The verdict is shown in three places, all written by one judgement:
         - on screen, in the notebook's section 6:
             stance: gate PASSED (stance_quality_heading/v1); handoff <path>.zip
           (<path> ends in the chosen checkpoint's name, 3.8 f), or, on a FAIL, three plain lines (3.9):
             stance failed its curriculum gate: <the bars it failed>.
             Flushing Google Drive writes...
             Disconnecting runtime in 5 seconds...
           (Colab may print a line of its own about Drive between the last two), after which the runtime is
           released; a red "RuntimeError: stance failed its curriculum gate: ..." may or may not show after that;
         - in the run's folder, 01_stance/gate_verdict.json, "passed": true or false;
         - at the end of 01_stance/stance_heading_report.txt, "GATE: PASS" or "GATE: FAIL" with the bars it failed
           (one exception, 3.9: when the handoff choice is refused, the report's own GATE line can read PASS while
           the other two read FAIL; the verdict is then FAIL).
       If they disagree, no pass is claimed, and I tell you. In one case the screen line is not printed: a second
       session that finds the stance already judged (4.6 d, "a gate verdict"). Then gate_verdict.json and the end of
       stance_heading_report.txt decide, read as above, and the result bundle is written afterwards with the
       notebook's publish cell, with you, before anything is claimed.

  2.2  THE BARS: sixteen keys (D60: the twelve approved as written and the four guards added at the T. rex's
       values), unchanged since the first round (D67). Beside each, the statue's value: the robot doing nothing (zero
       action) in simulation, worst heading, seeds 3042-3081 / out of sample 3082-3161, 28 Nov 2026, re-run at these
       sixteen keys on 29 Nov 2026 with the same values (design record §8, "Built in commit 5", at 5bfea296). It
       shows where each bar sits; it is not this run's result. The statue was measured at the first round's weights.
       The new weights change its reward only, not its motion (zero action): its 40-episode mean at 0 degrees, seeds
       3042-3081, went from 1499.997 to 1499.989 (3 Dec 2026, simulation; section 0). Every other statue value stands.

       Per-episode bars (the window is steps 24-999 of the 1000; the settle is steps 5-23):
         key                                value      in plain words                                     statue
         min_all_feet_support               0.98       all four legs down on at least 98 % of the         1.000 / 1.000
                                                       window's steps
         max_touchdown_rate                 0.25       at most 0.25 touchdowns per foot per second        0 / 0
         max_actuator_saturation_fraction   0.10       the most saturated drive commanded at the end      0 / 0
                                                       of its range (|action| >= 0.99) on at most 10 %
                                                       of the window's steps
         max_settle_airborne_substeps       0          no 1 ms physics step in the settle with every      0 / 0
                                                       leg unloaded
         max_settle_peak_floor_force_bw     1.23       peak floor force in the settle at most 1.23        1.068 / 1.124
                                                       body weights (nominal, 125.08 N)
         max_window_displacement_m          0.0008     the body moves at most 0.8 mm across the floor     0.000196 m /
                                                       over the window (about 19.5 s)                     0.000426 m
         min_foot_load_share                0.17       the lightest foot carries at least 17 % of the     0.2153 /
                                                       floor load (an even share is 25 %)                 0.2155
         max_foot_contact_fraction          0.02       one leg touching another (any part of either) on   0 / 0
                                                       at most 2 % of the window's 1 ms physics steps
                                                       (guard, D60)
         max_phantom_support_fraction       0.05       touch reading a load the floor does not carry on   0 / 0
                                                       at most 5 % of the window's steps (guard, D60)
         max_nonfoot_load_fraction          0.02       at most 2 % of the window's floor load on parts    0 / 0
                                                       that are not a leg (guard, D60)
         max_episode_yaw_change_deg         25.0       the heading turns at most 25 degrees over the      0.594 / 0.658
                                                       episode (guard, D60)                               degrees
       The bound, the panel and the split:
         min_eval_episodes                  40         seeds per heading, and seed groups                 40 / 80 seeds
         min_clean_stance_lcb               0.80       the 95 % lower bound on clean episodes (2.1)       40/40, 0.928 /
                                                                                                          80/80
         min_avg_reward                     900.0      rail (D52, D40's number): mean episode reward      1500.0 /
                                                                                                          1500.0
         min_full_horizon_fraction          0.95       rail (D52, D40's number): share of episodes that   1.000 / 1.000
                                                       reach the horizon
         settle_steps                       24         the split between the settle and the window, not   settled by
                                                       a bar                                              step 6 / 8
       The reward rail's statue values are at the first round's weights; with the new weights the statue reads
       1500.0 at 0 degrees to one decimal (1499.99, section 0); out of sample not re-measured.
       Not taken (D60): a reward rail relative to the statue (min_avg_reward_statue_ratio) and the other candidate
       checks. Not part of D60: the four sole bars stay out (they cannot be measured on this foot), and the hop watch
       stays off (D67: your choice; each seed trains 11M steps).

  2.3  THE COLLAPSE BACKSTOP, which can stop training early (stance.toml, the six collapse keys):
         collapse_peak_floor_reference   1500.0      the statue's stance reward (1499.99 with the new weights;
                                                     unchanged, D67)
         collapse_peak_floor_fraction    0.45        so the floor is 675.0
         collapse_peak_warmup_timesteps  1000000
         collapse_min_evals              10
         collapse_patience               10
         collapse_drop_fraction          0.5
       In plain words: the peak is the highest median of five evaluations in a row, all from step 1,000,000 on. Once at
       least 10 evaluations have run and that peak is at least 675, ten evaluations in a row each more than 50 % below
       it (about 1,000,000 steps at one evaluation every 100,000) stop the training. A line starting
       "EvalCollapseEarlyStop: stopping training at step" then appears. The notebook still makes the choice of 2.1 (the
       stopped final save is one of the candidates) and rolls the certificate on the checkpoint it chose, and that
       verdict decides, as in 2.1. Since D-D80 every evaluation during training starts the same 40 episodes (the
       evaluation reseeded with SEED + 1000, so 1042 for seed 42 and 1043 for seed 43: the same starts, plant draws
       and delay; the robot's sensor noise repeats only while each earlier episode lasts as many steps as in the other
       evaluations), so the peak and the drops compare the same starts; the rule and its numbers are unchanged.
       Also fixed in stance.toml, and checked with the rest: gate_schema_version 1, gate_kind
       "stance_quality_heading/v1", timesteps 11000000, statue_constants_physics_revision 1 (the physics revision
       the 1500.0 was measured on), required_consecutive 3 (in the file's words, "scheduler hysteresis only"; this
       certificate is rolled once, after training) and checkpoint_archive_every_timesteps 100000 (D67: beside the
       newest five, the newest checkpoint of every 100,000-step interval is kept, which at the notebook's
       100,000-step cadence is every one, 110 pairs a run; in no task, gate or recipe digest). In [env], the two
       weights of section 1: spin_penalty_weight 0.2 and smoothness_weight 1.0.

  2.4  NOT PASSED. A run's stance has not passed if any of these holds:
         (a) the verdict is FAIL (a FAIL whose reasons name only the handoff choice is a fault of the run, not a
             verdict on the bars: 3.9 and 2.5);
         (b) the backstop stopped training and the verdict after it is FAIL. A stop followed by PASS is still the
             certificate's pass under 2.1; I report the stop beside it;
         (c) the run ends with no verdict: no gate_verdict.json in 01_stance after section 4, for example when a
             second session cannot finish the stance. Then nothing is judged and nothing about the bars is read from
             the run; I tell you what happened and put the next step to you.

  2.5  WHAT FOLLOWS. D40's revision of the stance bars with you follows this round whatever its verdicts (D54, D60,
       D67), with both seeds' readings (8.4). A stance that fails on its bars keeps this verdict: no bar of 2.2 is
       changed before or during its judging, and it is not read again under these bars. It leads to that revision.
       Whether revised bars are then applied to this run's checkpoints, which D54 allows after a failed stance without
       training again, is part of that revision, decided with you then; it would be a new verdict under new bars, not
       this one. It would also make the handoff choice again, by the revised bars (2.1), so it could fall on another of
       the three checkpoints; it trains nothing, but it costs the choice's time (about 1 h for two grids, measured in
       the first round, 0.1; about 1.5 h for three, an estimate, section 1) and the certificate's on Colab again. A FAIL
       whose only reasons are about the handoff choice (3.9) is not a verdict on the bars: nothing about the bars is
       read from it, so it gives D40's revision nothing on them (the revision still follows this round, D60). How it
       counts is fixed now, before the run: such a run counts as no seed in 8.4's reading. Nothing is deleted from its
       folder for it (the notebook judges a run again only once its gate_verdict.json is removed, and this sheet removes
       nothing). Whether it is then judged again or trained again is decided with you after this round, and any verdict
       that gives is reported as outside this sheet's two-seed reading. A passed stance keeps its verdict: main
       publishes it and it is not re-judged; changing its bars later means training the stance again, and any walk built
       on it (D54). The 0.8 mm drift bar is kept; if a stance that looks sound fails on it, it is revised after this
       round (D60). Each FAIL on the bars goes to D40's revision with its 2.7 reading ("sound but tight" or "not
       sound"), the tight bars it failed, and their median and worst value per heading (8.4). The reading does not
       decide whether a run is a stance that looks sound in D60's sense, nor which bar is revised: that is decided with
       you in the revision. The reading of 2.7 is not a second reading under these bars: it changes no verdict.

  2.6  WHAT ONE RUN SHOWS. If a run passes, its certificate is the pass for this stance at the main commit of
       section 1: the bundle publishes it as certified (the stance declares no number of certification seeds, so
       main's default of one applies). It certifies one checkpoint, the one handoff_choice.json names: the best of
       up to three on the 40 seeds from 2042 (2.1). The certificate's 40 seeds from 3042 played no part in that
       choice, and that same checkpoint is the one the walk later starts from. Each run is one seed; the two are read
       together as 8.4 says, and no claim about the robot goes beyond them. The robot doing nothing also passes these
       bars in simulation (2.2; again at 0 degrees with the new weights, 3.8 e), and every limit but one sits with a
       margin beyond the statue's value (the settle's airborne bar, 0, equals it; min_eval_episodes, 40, is the
       panel's size, as the statue's was). So a PASS shows only that the trained policy, in simulation, stays within
       limits that standing still also meets; it may stand less cleanly than the statue and still pass. The four
       guards have not been shown to refuse a cheat stance on four feet (the robot's README, "Training"). Nor is it a
       like-for-like comparison with the build's own runs: it uses SB3's Tanh activation, not the build's ELU (D43),
       and at 4 environments an update takes half the build's samples (the robot's README, "Training"). Its reward is
       not comparable with the first round's: the spin and smoothness weights differ (another task, 2.1).

  2.7  THE "SOUND BUT TIGHT" READING (report only, D67), fixed before the run. It changes no verdict, certifies
       nothing, counts no seed and is never a pass: a FAIL stays FAIL (2.4), and nothing is published from it.
       For which runs: a run whose verdict is FAIL on the bars (2.4 a). Not a FAIL that names only the handoff choice
       (3.9), not a run with no verdict (2.4 c), and not a PASS.
       What it reads: the run's own certificate, 01_stance/stance_heading_panel_selected.csv (240 rows: each of the 40
       seeds from 3042 at each of the six headings, with each bar's value) and 01_stance/stance_heading_report.json.
       It applies main's stance_quality_heading/v1 rule to them twice, through the repository's own gate code
       (main's evaluate_stance_heading_gate on the table as main's strict reader reads it; the tool re-implements no
       part of the rule):
         (a) with every bar of 2.2. This must reproduce the certificate exactly: the bars' gate digest against the one
             the table records; the horizon, control step, protocol, heading grid and seed block; the report's gate,
             task, checkpoint and normalisation digests against the table's; every episode's clean flag, reasons and
             horizon flag; and the report's whole result block, value for value. If anything differs, or (a) cannot
             be computed at all, the reading is void: there is no reading, and I tell you why.
         (b) with three per-episode bars not applied: max_window_displacement_m 0.0008, max_settle_peak_floor_force_bw
             1.23 and min_foot_load_share 0.17, each set to None, as the gate skips an optional bar that is not
             declared. Everything else stays as in 2.1-2.2: the 1000-step horizon, the other thirteen keys (all-feet
             support and touchdowns among them, so a policy that steps still fails), the 0.80 bound at each heading,
             the bound over the 40 seeds clean at every heading (37 pass, 36 fail), and both rails.
             Which three: D67's question named the drift and settle force bars as the tight ones; the load share bar
             is my addition, fixed here before the run, as the third bar the 20,000-step scout fails (0.3 b). Without
             it set aside, that scout reads NOT SOUND, 26/40 seeds clean at every heading (simulation, exploratory: a
             two-bar copy of the tool in the sandbox, 3 Dec 2026).
       The reading: PASS if (a) passes (a run judged FAIL cannot; the tool also prints it for a passing certificate);
       SOUND BUT TIGHT if (a) fails and (b) passes; otherwise NOT SOUND ("not sound" below: the run fails more than
       the three tight bars).
       What it does not say: how far over the three bars a policy is. A run can read "sound but tight" far over them.
       The first round's seed 43 checkpoint (600,000 steps), rolled with the observation noise off in the diagnostic
       (1 Dec 2026; another task, a diagnostic, not a certificate), reads SOUND BUT TIGHT: 38/40 seeds clean at every
       heading with the three bars not applied (bound 0.851), yet its median window displacement is 12.1 mm, 15 times
       the bar (worst 34.5 mm), and its median settle peak 2.00 body weights (worst 3.50). So the report always gives
       each tight bar's median and worst value per heading next to the bar, the statue's and the 20,000-step scout's
       (section 0.3; both simulation, the six-heading certificates on the 40 seeds from 3042 read by the tool on
       3 Dec 2026, each heading the same to the last digit; zero action moves the same under either weights):
         bar                                    statue: median / worst      20,000-step scout: median / worst
         window displacement <= 0.8 mm          0.105 / 0.196 mm            2.25 / 3.78 mm
         settle peak floor force <= 1.23 BW     1.007 / 1.068 BW            1.462 / 1.933 BW
         lightest foot's load share >= 0.17     0.224 / 0.215               0.172 / 0.158
       Unmeasured values: an unmeasured (NaN) value of one of the three bars fails that bar in (a), as the gate fails
       any unmeasured value; in (b) the bar is not applied at all, so it cannot fail the episode. The tool counts such
       cells and prints a NOTE with the count ("NOTE: <N> (episode, tight bar) cells are unmeasured; ..."), and I give
       the count with the reading. None arose in the six certificates of the validation below.
       How it is run: after the verdict, never during training, by me, in a throwaway clone of main at 15738acc (the
       run's judging commit, whose stance.toml gives the bars), on the run's 01_stance/stance_heading_panel_selected.csv
       and 01_stance/stance_heading_report.json downloaded from your Drive, and only after their sha256 match the
       run's artifact_manifest.json (section 7). They are read as data: nothing in them is executed, and no checkpoint
       is loaded. The command, with Python in isolated mode, from hardware/triceratops_build on this repository's
       build branch (the clone of main has no hardware/ folder and serves only as --repo), with the copy of the tool
       validated below (sha256 a65cf8a774a0b1a1676a942115d59634f8b251df59740d61372b2c300903830a, checked with
       sha256sum before the reading; a reading made with any other copy is reported as a change after the sheet):
           python -I -B rl/analysis/stance_sound_but_tight.py --repo <clone> <cert dir> --out <summary.json>
       (<clone> the clone of 15738acc; <cert dir> the folder holding the two downloaded files; <summary.json> the
       summary it writes). It exits 0 for PASS or SOUND BUT TIGHT, 1 for NOT SOUND (its failing exit) and 3 for no
       reading; nothing else exits 1 (a mistyped command exits 2, from Python's argument parser, with no reading).
       No reading is one of two kinds:
         - (a) computed but not reproduced: it prints its report with "(a) reproduction with every bar: NOT
           REPRODUCED (...)" and the problem found, and its last line reads
             READING: <word>  (NOT VALID: (a) did not reproduce)
         - (a) not computed or compared at all: the only line it prints on standard output is
             READING: none  (NOT VALID: <why>)
           for a missing table or report JSON (both are required under their own names, so a report Drive saved as
           "stance_heading_report (1).json" counts as missing), a report JSON with no result block, another gate kind in
           stance.toml, a table main's strict reader refuses, a grid main's gate refuses (a missing, repeated or
           off-grid cell), or any other error (its traceback comes first, on standard error).
       What it does not check, and section 7 does first: that the certificate's checkpoint and normalisation digests
       are those of the chosen pair, and its task against the run's records (the tool checks the report's digests
       against the table's only).
       The validation (3 Dec 2026, in the sandbox, with a clone of main 3b6b4576 as --repo): everything below but the
       unit tests and the 4 Dec re-run (its own item) was run at 19:10-19:11 UTC with the tool as it stands here, sha256
       a65cf8a774a0b1a1676a942115d59634f8b251df59740d61372b2c300903830a (one run of every certificate and control, its
       log kept in the sandbox), and gave the same output files, byte for byte, as the two previous copies: 70ff33a2...
       at 18:51 UTC and 2c25d930... at 17:52 UTC (which did not run the sixth negative control). One file differs by a
       line: at 18:51 the sixth negative control was run by hand, outside the script that appends each run's exit code,
       so that file lacks the closing "exit 3"; its one READING line and its empty standard error are the same. Earlier
       drafts of the tool were run at about 15:27-15:39 and 16:19 UTC; on the six certificates, their outputs at 16:19
       are the same, line for line, as at 17:52.
         - (a) reproduced all six certificates, each printing "(a) reproduction with every bar: REPRODUCED (binding
           problems 0, clean-flag mismatches 0, reason-text mismatches 0, reached-horizon mismatches 0, JSON result
           differences 0)":
             the first round's two certificates, fetched from Drive (seed 42, 800,000 steps; seed 43, 600,000): FAIL
             with every bar and FAIL with the three not applied (0/40 seeds both ways; each still fails all-feet
             support and touchdowns in all 40 episodes at every heading): "READING: NOT SOUND", exit 1, both;
             the diagnostic's two noise-off certificates (1 Dec 2026, another task): seed 42 "READING: NOT SOUND",
             exit 1; seed 43 "READING: SOUND BUT TIGHT", exit 0 (0/40 seeds with every bar, 38/40 with the three not
             applied, bound 0.851; the other 2 episodes at each heading fail the settle's airborne bar);
             the positive control, the 20,000-step scout's certificate (section 0.3): 0/40 with every bar, 40/40 with
             the three not applied (bound 0.928): "READING: SOUND BUT TIGHT", exit 0;
             the statue's certificate (zero action, 40 seeds from 3042; neither of its two files carries a checkpoint
             or normalisation digest): 40/40 both ways (bound 0.928): "READING: PASS", exit 0.
         - Six negative controls, all copies of the seed 43 noise-off certificate, each given no reading (exit 3):
             one clean flag flipped in the table: "(a) reproduction with every bar: NOT REPRODUCED (binding problems
             0, clean-flag mismatches 1, ...)", last line "READING: SOUND BUT TIGHT  (NOT VALID: (a) did not
             reproduce)";
             read against a stance.toml with min_foot_load_share 0.16: "binding: gate_sha256: CSV sha256:182fd039...
             vs TOML sha256:3448338d... (the bars are not the ones scored)", although the report's result block
             matched (JSON result differences 0); the same last line;
             no report JSON beside the table: the one line "READING: none  (NOT VALID: <cert
             dir>/stance_heading_report.json does not exist: (a) must reproduce the report's result block)";
             the table without its last row: the one line "READING: none  (NOT VALID: the table is not the complete
             grid of its seed block x the six headings: 1 of 240 (seed, heading) cells are missing (+180 deg: 1); a
             heading that was not measured fails the certificate and never falls back to another heading)";
             the report JSON's checkpoint digest changed to 64 zeros: "binding: checkpoint_sha256: JSON
             sha256:0000... vs CSV sha256:da41641d... (the two files are not one certificate)", and the same last
             line as the first;
             the report JSON without its result block: the one line "READING: none  (NOT VALID: <cert
             dir>/stance_heading_report.json has no result block: (a) has nothing to reproduce)".
         - This round's bars: the settings pull request's stance.toml at fe7d8176 (the two weights and the archive
           key) has the same gate digest, 182fd039..., and all six certificates read against it give the same
           reproduction, reading and exit as above.
         - Again on 4 Dec 2026, with a clone of 15738acc (the commit of section 1) as --repo and the same copy of the
           tool, 01:17:39-01:18:08 UTC: every reproduction, reading and exit as above, and every output file the same
           but for the stance.toml path.
         - The tool's unit tests, rl/tests/test_stance_sound_but_tight.py (its helpers, the NaN rule, the reading
           and the bound over the 40 seeds in (b), each no-reading case listed above and its exit, the digest checks
           between the table and the report, with a stand-in for main's gate code; and one test on main's own gate
           code, that setting the three bars to None removes exactly those bars): "65 passed", 19:11 UTC.
       I report the reading with the verdict, for each run that fails on the bars, as 8.4 says.


## 3. THE STEPS

  3.1  Open this address (the commit of section 1; if I send you a newer commit, its address with it):
         https://colab.research.google.com/github/kuds/mesozoic-labs/blob/15738acce6311a8e400efb16bb5a08e649193c1b/notebooks/sb3_training.ipynb
       Expect a notebook titled "Mesozoic Labs — Stable-Baselines3 Training".

  3.2  Menu File > Save a copy in Drive, twice: name one copy "trike60-main-stance-r2-s42" (seed 42) and the other
       "trike60-main-stance-r2-s43" (seed 43). Each run works in its own copy, and uses it again for its second
       session if section 4 is needed. Do not open or run the first round's copies (trike60-main-stance1, -stance2).

  3.3  In each copy: menu Runtime > Change runtime type. Runtime type: Python 3. Hardware accelerator: it should read
       L4 GPU, the notebook's own setting; if not, choose L4 GPU. Save. If L4 GPU is not offered, run nothing and tell
       me. If Colab later says it cannot connect to a GPU, close that message (never choose to connect without a GPU),
       run nothing, and tell me.

  3.4  In each copy, section "1. Setup & Installation", its first code cell ("# Install dependencies ..."). Set
       REPO_REF to the commit of section 1 (15738acce6311a8e400efb16bb5a08e649193c1b).
       REPO_REF is a form field: type the 40 characters without quotation marks into the REPO_REF box beside the
       code, or edit the code line so that it reads REPO_REF = "<the 40 characters>", with the quotation marks.

  3.5  In each copy, section "2. Configuration", the code cell that starts "# ===== SPECIES SELECTION =====". Set
       exactly (a value in quotation marks below is written with them in the code line, for example RUN_ID =
       "trike60-main-stance-r2-s42"):
         SPECIES            "triceratops_horridus"     (changed; in the menu)
         EMBODIMENT         "robot"                    (changed; in the menu)
         RUN_ID             "trike60-main-stance-r2-s42" in seed 42's copy, "trike60-main-stance-r2-s43" in seed
                            43's copy (changed: a name of its own makes section 4 simpler)
         SEED               42 in seed 42's copy (as the notebook has it); 43 in seed 43's copy (changed)
       and check that these read as the notebook has them:
         ALGORITHM          "ppo"
         N_ENVS             4                          (D61: keep 4; do not raise it)
         VERBOSE            0
         QUICK_TEST         False                      (off)
         USE_GOOGLE_DRIVE   True
         AUTO_DISCONNECT    True
         BEHAVIOR           "stance"                   (in the menu)
         TRUNK_FROM         "auto"
         RETRAIN_FROM       ""
         RUN_LABEL          ""
         RUN_KIND           "certify"
         CRITIC_PHASE       False                      (off: the notebook's default; the robot's README does not
                                                        ask for it)
       SEED is not shown on screen before training (only in the training summary at the end, "Seed:           42" or
       "Seed:           43", 11 spaces after the colon), so before Run all check that each copy's code line reads
       exactly SEED = 42 or SEED = 43, and send me a screenshot of section 2's code cell in each copy, with the RUN_ID
       and SEED lines. Send each run's "Seed:" line with its end lines of 3.9.

  3.6  Leave every other cell as it is, in particular RESUME_STAGE = None (section 5's code cell), PUBLISH_RUN =
       False (section 6, "Publish this run (opt-in)") and MANUAL_NODE = None (section 7).

  3.7  First 8.2 (compute-unit balance, Drive space and the screenshots of 3.5), and wait for my go. Then note the
       date and time, and menu Runtime > Run all in seed 42's tab. Allow Google Drive when the storage cell asks.
       Start seed 43's Run all, in its own tab, once seed 42's zero-action step (3.8 e) has printed its "Copied to
       run:" line, so that only one new zero-action record is written; note that time too. Once both runs are going,
       read the usage rate in Colab's resources panel (for the 2 active sessions) and send it to me with seed 43's
       start time. Keep both tabs open, and the computer awake and on power, until the end lines of 3.9 in both. If
       a tab closes, reopen the same copy, run nothing, and tell me.

  3.8  Check these lines as they appear, in each tab:
       (a) Section 1:
             Repository ref: <the commit of section 1>; commit: <the same 40 characters>
           (both read 15738acce6311a8e400efb16bb5a08e649193c1b).
           Send me the line. If either differs from the commit of section 1, stop. Then:
             Colab setup complete (EGL rendering enabled).
       (b) Section 2:
             Model: Triceratops horridus (Robot)
             Algorithm: PPO
             Quick test mode: False
             Behavior recipe: stance
             Critic phase: off
       (c) Section 3, the storage cell (seed 42's tab; in seed 43's tab, -s43 in place of -s42 throughout):
             Google Drive mounted. Logs will be saved to: /content/drive/MyDrive/mesozoic-labs/logs
             RUN_ID 'trike60-main-stance-r2-s42' starts a NEW run of Triceratops horridus (Robot): species triceratops_horridus, embodiment robot, algorithm PPO, run tree ppo/ (certification).
             Run directory: /content/drive/MyDrive/mesozoic-labs/logs/triceratops_horridus/robot/ppo/trike60-main-stance-r2-s42 (new run: RUN_ID names no existing run)
           The RUN_ID line comes between two rows of "!" with the line "SPECIES and EMBODIMENT select the model,
           never RUN_ID: stop here if this is not the run the id is meant for." under it, and the Run directory line
           is followed by "Provenance: .../trike60-main-stance-r2-s42/provenance.json" and "Trunk run: auto (...)".
           Then a block "Run index (.../triceratops_horridus/robot/reports/INDEX.md), first lines:" of 10 lines. It
           ends with two rows, the first round's runs, expected:
             | trike60-main-stance2 | ppo | failed | — | — | — | — | [report](<ppo/trike60-main-stance2/report.md>) |
             | trike60-main-stance1 | ppo | failed | — | — | — | — | [report](<ppo/trike60-main-stance1/report.md>) |
           It is only read: change nothing; if it names other runs, send it to me. After a restart of the session the
           mount line reads "Drive already mounted at /content/drive; ...", which is fine. Check the RUN_ID in the
           line letter by letter, ending s42 or s43 as the tab's name does. If it says "RE-ENTERS the existing run"
           instead, stop and tell me.
       (d) Section 3, the resolve cell:
             Behavior 'stance' -> deliverable 'stance'; chain: stance
           and in the table under it the row marked * is stance, with gate stance_quality_heading/v1. Then a line
           that starts "Trunk record:". Write down the TRUNK_FROM value it names (expected: TRUNK_FROM = ""); section 4
           needs it. Before it, "Trunk (auto) under ...: scanned 0 run(s) for nothing (the root is trained here)" and
           "skipped: the target is the root of its chain and is never reused across runs: it trains here" are
           expected (the stance is the root, so the first round's runs are not scanned; seen in the local runs of
           3 Dec 2026 with them in the model folder).
       (e) Section 4, the zero-action step. The table row "Triceratops horridus (Robot)" reads 1500.0 and ends
             OK — the statue passes the stance gate
           in both tabs. Below the table, in the run that reaches the step first (seed 42's, as 3.7 has it):
             Saved: .../triceratops_horridus/robot/zero_action_baselines/<date>_<time>.json
             Copied to run: .../trike60-main-stance-r2-s42/zero_action_baseline.json
           (a new record, for the new weights: the record keeps the stance's settings beside the numbers). In the
           other run:
             Unchanged: .../zero_action_baselines/<the same date_time>.json holds the same baseline apart from its time; no new record
             Copied to run: .../trike60-main-stance-r2-s43/zero_action_baseline.json
           A second "Saved: ..." there is also fine; send it to me. "CHECK GATE" in the row instead: stop and tell
           me.
       (f) Section 6: a line "Behavior 'stance' -> stance; chain: stance" (the loop's own, shorter than 3.8 d's), then
             # Node stance (stage 1): Stance — gate stance_quality_heading/v1
           then a line "Not reusing 'stance' from ...: ... has no stage directory for 'stance' ..." (expected for a
           new run), and a few lines later
             Timesteps: 11,000,000
           Then many hours with little on screen. Nothing to judge mid-run, and from here on nothing is interrupted
           (What "stop" means, above). Expected, and not a reason to change anything:
             - a long UserWarning that PPO is "primarily intended to run on the CPU" when it runs on a GPU: keep the
               L4 and change nothing;
             - lines that start "EvalCollapseEarlyStop:": let it run. One that reads "EvalCollapseEarlyStop:
               stopping training at step" is 2.3's backstop: let it run to the end lines of 3.9;
             - a line that starts "BaselineProgress:" and says the policy "has never beaten the zero-action
               baseline", from about 35 % of the steps on: a warning only. Standing still already scores about the
               stance's top reward here, so a trained policy may never beat it; nothing is judged mid-run. Let it
               run.
           When training ends, the handoff choice of 2.1 runs: about 1 h (two grids, as in the first round) or about
           1.5 h (three; an estimate, section 1) with nothing new on screen. Let it run. Then:
             Final model saved to: .../01_stance/models/stage1_final.zip
           and, a few lines later,
             Selected checkpoint: <name>
           where <name> is robust_best_model, best_model or stage1_final. Any of the three is expected (2.1), and so
           is "Loaded best model for next-stage: .../<name>.zip" (the words of main's
           environments/shared/reporting/stage_artifacts.py, which the notebook calls, for whichever was chosen).
           Send me the "Selected checkpoint" line. Then the certificate and the result bundle: about 40 min (37 min
           in the first round, a few minutes more for hashing the kept checkpoints, not timed) with little on
           screen. Let it run to the end lines of 3.9.
           Not expected, but not a reason to interrupt either: a line that starts "Stage 1's handoff could not be chosen
           by the gated statistic" or "Handoff choice for stage 1: candidate", each with a traceback under it, or a line
           ".../01_stance/models/handoff_choice.json is ignored: ...". After either of the first two, the notebook tries
           the choice once more, after the "Eval (final model)" and "Best model eval:" lines and before "Selected
           checkpoint": up to about 1.5 h more (an estimate, section 1) with nothing new on screen, and the line may
           appear again. The third, if it comes, comes just before "Selected checkpoint" and may repeat during the
           certificate. Let it run to the end lines of 3.9 and send me these lines with them.

  3.9  THE END, in section 6, in each tab:
         PASS:  stance: gate PASSED (stance_quality_heading/v1); handoff .../01_stance/models/<name>.zip
                with the same <name> as the "Selected checkpoint" line (3.8 f); then section 8 prints "Result
                bundle verified: canonical-valid" (the notebook's word for a complete, checked bundle) and
                "Training complete!", and section 9 releases the runtime.
         FAIL:  three plain lines, not red:
                  stance failed its curriculum gate: <the bars it failed>.
                  Flushing Google Drive writes...
                  Disconnecting runtime in 5 seconds...
                Colab may print a line of its own about Drive between the last two. Then the runtime is released.
                A red "RuntimeError: stance failed its curriculum gate: ..." may or may not show after that;
                either way gate_verdict.json and the end of stance_heading_report.txt decide (2.1). Every file
                and the bundle were written to Drive first. It is a result, not a fault: change nothing, and send
                me the lines. One exception: if the reasons after "stance failed its curriculum gate:" name no bar
                of 2.2 and only the handoff choice (they start "stage 1 records no valid handoff choice", "stage 1's
                handoff choice" or "stage 1's handoff was chosen"), the choice failed and the bars were not judged:
                the judge sets the certificate's bar results aside when the choice is refused, so the end of
                stance_heading_report.txt may read PASS or FAIL and says nothing here. That is a fault of the run,
                not a result (2.5): change nothing, and send me the lines.


## 4. IF THE SESSION CAP STOPS THE STANCE: THE RESUME

    Use this section, for the run it happens to, when the Colab session cap stops its stance before the end lines of
    3.9 (D61): a disconnect with no red error about 24 hours after the time you noted for it in 3.7. If the runtime
    is lost earlier with no red error, tell me first; it is usually the same resume, and I tell you. Any stop with a
    red error goes to section 5 first: tell me, and wait for me before a resume. If the PASS line of 3.9 ("stance:
    gate PASSED ...") appeared before the disconnect, the stance is judged and its bundle written: do not resume;
    download the notebook copy (section 6) and tell me.
    This is the notebook's own resume, section "5. Resume an Interrupted Node (Colab runtime cap)". A stance cut off
    during training has its periodic checkpoints (one every 100,000 steps, every one kept:
    checkpoint_archive_every_timesteps 100000, D67; the notebook's own text still says the newest five) and no final
    pair; the resume continues from the newest intact one, so up to about 100,000 steps are trained again (the steps
    since that checkpoint), more if the newest checkpoint was cut off (4.6 d). A stance cut off after training, during
    the handoff choice or the certificate (2.1), has its final pair: the resume then trains nothing ("Nothing to
    resume: ... its final pair ...", 4.6 d), and section 6 makes the choice if it was not finished, then rolls the
    certificate. The first round ended minutes inside the cap (section 1), so a second session is likely, most likely
    one that trains nothing. Both runs may need one at about the same time: do them one tab at a time, each after
    8.1's checks.

  4.1  Open the same copy of the notebook (3.2). First 8.1's checks: the name at the top of the tab, and section 2's
       RUN_ID and SEED lines. If its runtime is still connected, or its output still growing, release nothing and run
       nothing: tell me which copy (8.1). Otherwise, before you run anything: File > Download > Download .ipynb, and
       send it to me. It holds the first session's outputs, the first session's log, which Run all replaces. It starts
       in a fresh runtime. Check that the copy holds no cell you added; if one is left, delete it (click in it, then
       menu Edit > Delete selected cells) and tell me. Then menu Runtime > Change runtime type: L4 GPU, as in 3.3,
       with the same rule if it is not offered or cannot connect. Change nothing on Drive.

  4.2  Section 1: REPO_REF = the 40 characters of the first session's "Repository ref" line (3.8 a), even if main
       has moved, so that the code and the bars cannot move between the two sessions (typed as in 3.4). The notebook
       allows this (its section 5, step 1: pinning the git_commit the stance's stage_config.json records, which is
       that commit). A stance started and resumed at the commit of section 1, 15738acc, with its own SEED meets
       neither of D-D80's resume refusals, nor the task refusal below. If a first session ran at 3b6b4576 (the first
       round's weights), do not resume it: tell me first (section 1). Resumed at 15738acc instead, a stance trained
       at 3b6b4576 and cut off during training is refused with a red error that says "... was trained on a
       different task than it is being resumed into ...": section 5. One cut off after its final save is not
       refused: section 5 prints "Nothing to resume: ..." and section 6 judges it on 15738acc's code, rolling the
       certificate (and the handoff choice, if needed) under 15738acc's task, and writes a FAIL into the run ("...
       stance report rolled task ..., but the stage ran task ..."). So never resume it. The storage cell's red
       "ResultBundleError: run directory already belongs to a different run: ..." is section 5 too, if SEED or
       another setting differs from the first session (8.3).

  4.3  Section 2: every value as in 3.5, unchanged (RUN_ID the run's own, "trike60-main-stance-r2-s42" or
       "trike60-main-stance-r2-s43", the interrupted run; RUN_LABEL ""; SPECIES, EMBODIMENT, BEHAVIOR, SEED, RUN_KIND,
       QUICK_TEST and CRITIC_PHASE as there; RETRAIN_FROM ""), except one: TRUNK_FROM = the value the first session's
       "Trunk record:" line named (3.8 d; expected ""), never "auto". That is the notebook's step 1.

  4.4  Section 5's code cell, the one that starts "# ===== RESUME AN INTERRUPTED STAGE": set
         RESUME_STAGE = "stance"
       (The chain loop's message for a cut-off stance names it by its stage number, RESUME_STAGE = 1: the same node.)

  4.5  Note the date and time, then menu Runtime > Run all. Allow Google Drive. Keep the tab open and the computer
       awake and on power, as in 3.7.

  4.6  Check:
       (a) Section 1: "Repository ref: <the 40 characters of 4.2>; commit: <the same 40 characters>"; send it to me.
       (b) The storage cell (seed 42's run; -s43 for seed 43's):
             RUN_ID 'trike60-main-stance-r2-s42' RE-ENTERS the existing run of Triceratops horridus (Robot): ...
             Run directory: ... (re-entering run 'trike60-main-stance-r2-s42': holds 01_stance; bundle status none)
           then, after the Provenance line, the run index block (3.8 c), which may now also list this round's runs
           and end "... (<N> more lines)"; it is only read. Near the Run directory and Provenance lines, a line with
           the words "with a drifted environment (<names>); keeping the originally captured values and recording the
           drift in the provenance sessions record" may also appear, perhaps starting "WARNING:" or "resuming run
           trike60-main-stance-r2-s42" (-s43 for seed 43's). It means this runtime's Python, system or package
           versions are not the first session's: the run keeps the first session's values and records the change.
           If every name in the brackets is python_version, platform or dependency_versions, it is expected: let it
           run and send me the line. If a name is repository_commit, repository_dirty, repository_patch_sha256 or
           hardware, stop. In the zero-action step (3.8 e), "Unchanged: ..." and "Run copy unchanged: ... holds the
           same baseline apart from its time" are expected here; "Saved: ..." and "Copied to run: ..." are also fine
           (send them to me). The row must still end "OK — the statue passes the stance gate".
       (c) The resolve cell: "Trunk record:  ... names TRUNK_FROM = "<the value of 3.8 d>", this session's trunk."
       (d) Section 5:
             Resuming 'stance' (stage 1) from .../01_stance/models
             Newest intact periodic checkpoint: .../stage1_<steps>_steps.zip
             Matched VecNormalize:              .../stage1_vecnormalize_<steps>_steps.pkl
             Checkpoint steps: <steps> of 11,000,000 — remaining budget: <rest>
           "WARNING: skipping ..." lines between the first two lines are fine (the cell falls back to an older intact
           checkpoint), and so is a line "(<N> newer candidate(s) skipped as incomplete/corrupt — see warnings above)"
           just before "Checkpoint steps:". The cell takes the newest intact step; the older kept checkpoints change
           nothing here.
           With REPO_REF as in 4.2 no "WARNING: 'stance' recorded git_commit ..." line should appear; if one does,
           let it run and send me the line (I then check the bars at the judging commit, 2.1). If the cell instead
           says "Nothing to resume: 'stance' already holds", it depends on what follows:
             - "... its final pair ...": the first session had finished training (the cap struck during the handoff
               choice or the certificate); let it run, and expect (f);
             - "... a gate verdict ...": the first session had also judged the stance; there is no "Judging" line
               after it. Let it run, change nothing (not RUN_ID, whatever a message says), and send me every line
               from here to the end; a red error then goes to section 5.
       (e) After "Checkpoint steps:", section 5 trains the rest: a block between two lines of "=" with "Node stance
           (stage 1): Stance (ppo)", "Timesteps: <rest>" and "VecNormalize loaded from: ...", then hours with little on
           screen. When training ends, the handoff choice (2.1) runs, about 1 h more for two grids (measured in the
           first round, 0.1) or about 1.5 h for three (an estimate, section 1), with nothing new on screen, and then
           "Final model saved to: .../stage1_final.zip". Expected, and not a reason to change anything: the GPU
           UserWarning, lines that start "EvalCollapseEarlyStop:" or "BaselineProgress:" (3.8 f), and "WARNING: the
           final pair of 'stance' is incomplete ..." (the cap struck during the final save). Let it run. The handoff
           choice's lines of 3.8 f that are not expected are not a reason to interrupt here either: let it run and send
           them.
       (f) Section 6: the line "Behavior 'stance' -> stance; chain: stance" and the "# Node stance ..." header, as in
           3.8 f; then "Not reusing 'stance' from ...: .../01_stance has no gate_verdict.json, so its gate verdict is
           unknown: ..." (expected: the stance is trained but not yet judged; do nothing it suggests); then "Judging
           'stance': ... holds trained checkpoints but no gate verdict." Then the final model's evaluation lines ("Eval
           (final model): ...", "Best model eval: ..."). If the choice was not finished, or failed (in the first
           session, or at the end of section 5's training), it is made next: about 1 h for two grids (measured in the
           first round, 0.1) or about 1.5 h for three (an estimate, section 1), with nothing new on screen. Then
           "Selected checkpoint: <name>" (robust_best_model, best_model or stage1_final, as in 3.8 f; the choice's lines
           of 3.8 f that are not expected are not a reason to interrupt), then the certificate and the bundle, about 40
           min (as in 3.8 f), and the end as in 3.9.

  4.7  Tell me it happened, with these lines. If the cap stops the second session too, tell me before a third.


## 5. MESSAGES THAT MEAN: STOP AND TELL ME

    Any red error other than the FAIL lines of 3.9; any line that starts "Refusing"; "CHECK GATE" in the zero-action
    table; "RE-ENTERS" in the first session; a "Repository ref" commit other than the one of section 1 or, in a
    second session, other than the first session's; "Result bundle is publishable but not complete"; anything else
    in red except pip's dependency warnings and the lines 3.8 f and 4.6 b, e and f list as expected or as not a
    reason to interrupt.
    If, without RESUME_STAGE set, section 6 says the stance "holds checkpoints but no completed stage ... an
    interrupted node", the stance was cut off: change nothing, tell me and wait; I send you to section 4.
    Do not change any value, do not delete anything. Send me the line, with the run's name (8.1). Leave the tab and
    the runtime as they are until I answer; I tell you when to release it. If you must release it before I answer,
    first check the tab's name and RUN_ID line (8.1; never release a run whose output is still growing), then do as
    the notebook itself says before deleting a runtime:
      1. Download the notebook (File > Download > Download .ipynb).
      2. Menu Insert > Scratch code cell (a cell beside the notebook that is not saved in it). Paste this line into
         it, run it, and wait until it finishes:
           from google.colab import drive; drive.flush_and_unmount()
      3. If you used a normal code cell instead, delete it now (click in it, then menu Edit > Delete selected
         cells): the copy must keep only the notebook's own cells (3.6), as the second session runs all of them.
      4. Menu Runtime > Disconnect and delete runtime, and tell me you did.
    Deleting the runtime without that flush can lose the end of a file the run was still writing to Drive.


## 6. WHAT TO SAVE AND SEND ME

    - Leave both run folders on Drive as they are; I read them there:
        My Drive / mesozoic-labs / logs / triceratops_horridus / robot / ppo / trike60-main-stance-r2-s42 /
        My Drive / mesozoic-labs / logs / triceratops_horridus / robot / ppo / trike60-main-stance-r2-s43 /
    - Send me, after each session of each run, under the run's name: the notebook copy with its outputs (File >
      Download > Download .ipynb), which is that session's training log; its "Repository ref" line; the end lines of
      3.9 with the "Seed:" line; and any line from section 5.
    - What each folder holds, for the record (docs/DRIVE_LAYOUT.md in the repository):
        the run: provenance.json, plant_identity.json, trunk_run.json, zero_action_baseline.json, training_summary.txt
          and the result bundle (artifact_manifest.json, collected_results.csv, and summary.json when the stance is
          certified);
        01_stance/, among its files: stage_config.json (the recipe, the commit the stance trained at, and the evaluation
          seed during training, run.evaluation_seed 1042 for seed 42 or 1043 for seed 43), task_fingerprint.json,
          plant_identity.json, gate_verdict.json, the certificate (stance_heading_report.txt,
          stance_heading_report.json, stance_heading_panel_selected.csv) and its sidecar handoff_in_training.json,
          evaluation_selected.csv, evaluation_final.csv, the training logs (progress.json, evaluations.npz,
          diagnostics.npz, eval_episodes.csv, train_episodes.csv, gate_progress.npz, policy_probe.npz, tensorboard/),
          stage_summary.txt, figures/, replays/ and models/ (the checkpoints: all 110 periodic pairs,
          stage1_<steps>_steps.zip with stage1_vecnormalize_<steps>_steps.pkl from 100,000 to 11,000,000 steps, about
          224 MB a run, about 214 MB more than the first round's five (estimates, 8.2), D67; best_model,
          robust_best_model and stage1_final with their normalisation files; and handoff_choice.json: which of
          robust_best_model, best_model and stage1_final the choice of 2.1 picked, and how each did on the selection
          grid 2042-2081);
        beside the runs, in .../triceratops_horridus/robot/: reports/ (each run's report and the model's run index)
          and zero_action_baselines/ (this round adds one record, for the new weights, 3.8 e).


## 7. WHAT I DO WITH IT (not for you to do)

    - Each run folder copied into my working storage, and every file checked against the sha256 that
      artifact_manifest.json records for it.
    - First the record, run by run: the commit of each session (each "Repository ref" line, and stage_config.json's
      git_commit); the sixteen keys of 2.2, the values of 2.3 and the two weights of section 1 in stance.toml at the
      judging commit, line by line, and the measurement, task (the new one) and gate the certificate's report names
      (2.1); SEED 42 or 43 by run, N_ENVS 4, CRITIC_PHASE off; in stage_config.json, run.evaluation_seed 1042 or
      1043 and the 28 curriculum values (the archive key included); in 01_stance/models/handoff_choice.json, the
      gate digest of 2.1, the task, the selection seeds 2042-2081 and the checkpoint it names, which must be the one
      the certificate's report scored; the bundle's status. Any difference is told to you before anything is read.
    - Then the verdict as 2.1 reads it, quoted from the tools' own output (gate_verdict.json and the last lines of
      stance_heading_report.txt), with each heading's result. For a FAIL that names only the handoff choice (3.9),
      nothing about the bars is read or reported from these lines: it counts as no seed (2.5, 8.4).
    - Then, for a run that fails on the bars, the "sound but tight" reading (2.7), on the certificate's two files
      only, with each tight bar's median and worst value per heading.
    - The checkpoints are files from outside the repository, so I treat them as untrusted. Each is opened only after
      its sha256 matches artifact_manifest.json, and only through the repository's own loaders, main's
      environments/shared/policy_loading.py (load_sb3_model, load_sb3_checkpoint), the path the notebook itself uses;
      never with PPO.load, VecNormalize.load or pickle.load called directly. load_sb3_model puts its own values (the
      stage config's, or the loader's own inference values) in place of the schedules the archive stores, instead
      of unpickling them, but SB3 still unpickles the archive's other members, so a model archive, like the
      normalisation file, is a pickle. The sha256 check shows that each file is the one the bundle sealed, not that
      it is safe; the folder is read only from your own Drive, and the files are opened only in a throwaway
      working copy. The reading of 2.7 opens no checkpoint.
    - Then D40's revision of the bars with you (2.5). The walk needs a certified stance, then the warm-start noise
      scan on it, then a session of its own (the robot's README, "Training"; main's docs/NEXT_STEPS.md). Whether it
      waits for the revision is yours to decide then: no decision sets that order, and a revision after a walk
      trains the stance and the walk again (D54).


## 8. TWO RUNS AT ONCE (D67): SEEDS 42 AND 43

    D67: two seeds of this stance, each in its own run, both started together (3.7). Start neither until I tell you
    this sheet is FINAL.

  8.1  KEEPING THE TWO RUNS APART (for both runs, throughout):
       - The two tabs and copies: trike60-main-stance-r2-s42 is seed 42, trike60-main-stance-r2-s43 is seed 43; the
         names differ only in the last character. Before you do anything in a tab (interrupt, release, Run all, a
         second session), check the name at the top of the tab, and check section 2's code lines read RUN_ID =
         "<that run's id>" and SEED = <42 or 43>.
       - If a copy's runtime is still connected, or its output is still growing, that run has not been stopped by
         the cap: run nothing and release nothing in it, and tell me which copy. Interrupt or release only in the
         tab of the run I name. (This comes before 4.1's release step, for both runs.) A stop under "What stop
         means" or section 5 you make yourself, at once, in the tab you are working in, after checking its name and
         RUN_ID line; anything else only in the tab of the run I name.
       - Never end or terminate a session from a Colab dialog or from Colab's list of sessions, even if Colab offers
         it to free a GPU: that would stop the other run. Close the dialog, run nothing, and tell me.
       - Write every note under the run's name (r2-s42 or r2-s43): the start time of 3.7, the "Trunk record" value
         of 3.8 d, the lines you send. Start every message and screenshot to me with the run's name, and wait for my
         answer to name the run before you act on it (the stops above excepted).

  8.2  BEFORE EITHER RUN STARTS, send me three readings:
       - In Colab's resources panel, your remaining compute-unit balance. With no runtime connected yet, the panel
         shows no usage rate; that is expected, so do not connect one to read it (the rate comes in 3.7, once both
         runs are going). The first round's two sessions ran about 23.7 h and 23.9 h each (an estimate, not a
         reading: 23.69 h and 23.83 h from each session's first record, stance1's mistyped attempt at 22:01:25 UTC
         and stance2's provenance.json at 22:44:21 on 29 Nov 2026, to each bundle's provenance.json at 21:42:51 and
         22:33:51 on 30 Nov, plus the few minutes each session began earlier; when each runtime disconnected was not
         recorded; runs/trike60-main-stance_MIDRUN_2026-11-30.md, "Timing against the session cap" and its
         verdict sections). At the 2.33 units an hour each you read on 29 Nov 2026 with both runs going (2666.16
         available then), that is about 110 units (arithmetic, not a Colab reading). This round projects about
         110-115 units, up to about 120 if both runs need a second session (a projection).
       - Your free Google Drive space (Google Drive's Storage page). The two run folders need about 0.55 GB in all,
         most of it the kept checkpoints (about 224 MB a run, 2.3 and section 6), against about 0.12 GB for the first
         round's two (an estimate from the first round's files and the size of one checkpoint pair, about 2.03 MB).
         I tell you whether it is enough before you start.
       - The screenshots of 3.5, one for each copy.

  8.3  WHAT DIFFERS BETWEEN THE TWO RUNS, and nothing else:
       - In the files, the values that follow from SEED: SEED 43 (provenance.json training_seed, stage_config.json
         run.seed); run.evaluation_seed 1043, not 1042 (2.3, sections 6 and 7); and in provenance.json the
         checkpoint-selection and publication seeds 1043 and 3043, so seed 43's 30-episode final and selected
         evaluations (evaluation_final.csv, evaluation_selected.csv) start at 3043. The selection grid of the
         handoff choice (2042-2081) and the certificate's seeds (3042-3081) are the same for both runs: the code
         fixes them (environments/shared/constants.py:43 and :34), not SEED; the provenance's certification_panel
         stays 3042.
       - The wrong SEED in a second session is refused: the storage cell (section 3) stops, after its RE-ENTERS and
         Run directory lines and before anything is written, with a red error that starts "ResultBundleError: run
         directory already belongs to a different run: {'training_seed': (43, 42), ..." (SEED 42 typed into seed 43's
         run; the same refusal with (42, 43) guards the opposite mix-up). Either is section 5. A swap in the first
         sessions (each RUN_ID with the other's SEED) is not refused, since neither run exists yet: hence 3.5's
         screenshots.
       - Both runs write into the model's folder on Drive (.../triceratops_horridus/robot/): each into its own run
         folder; zero_action_baselines/ (one new record for the round, 3.8 e) and reports/ (each run's report and
         the model's run index, written when a run ends). Nothing else is shared, and neither run writes into the
         other's folder.

  8.4  THE TWO-SEED READING, fixed before either run starts:
       - Each run is judged on its own by 2.1-2.4, under the same bars and with the same checks (I check each run's
         judging commit, report and files as 2.1 and section 7 say).
       - A run counts as a seed only if it ends with a verdict on the bars that 2.1's checks admit. It counts as no
         seed if it ends with no verdict (2.4 c), with a FAIL that names only the handoff choice (3.9), or with 2.1's
         checks failing ("no pass is claimed"). Nothing that follows a handoff-only FAIL (a judgment again or a run
         trained again, decided with you after this round) enters this reading (2.5).
       - Both count, both PASS: the stance passes these bars on two of two seeds, in simulation, at 15738acc, with
         2.6's limit (standing still also passes these bars). No claim about the real robot, and none beyond these
         two seeds.
       - Both count, one PASS and one FAIL: one seed of two passes, so passing is not shown to be reliable at these
         bars. The passed run keeps its certificate (2.5, 2.6).
       - Both count, both FAIL: neither seed passes these bars.
       - One counts: a one-seed result only, with no two-seed verdict. Its PASS keeps its certificate (2.6); its
         FAIL on the bars is read as 2.5 says.
       - Neither counts: no reading; I put the next step to you.
       - Each FAIL on the bars also carries its 2.7 reading, "sound but tight" or "not sound" (or none, if (a) does
         not reproduce or cannot be computed; I tell you why), with the tight bars it failed and each tight bar's
         median and worst per heading. It changes no count and no verdict. Both seeds' readings go to D40's revision
         as they are (2.5), a "sound but tight" reading on one seed alone as one seed's reading. Whether either run
         is the case D60 names (a stance that looks sound failing the 0.8 mm drift bar) is decided with you there,
         not by the reading.
       - D40's revision follows whatever the verdicts (2.5, D60, D67); it waits until both runs are judged or have
         ended with no verdict, unless you want it sooner.
       - Which run the walk later starts from is not decided here; the walk's own sheet names it. (Left to
         TRUNK_FROM "auto", the notebook takes the run whose certified stages cover the most of the chain, and on a
         tie the greatest run directory name, so trike60-main-stance-r2-s43 if both pass; the first round's runs hold
         no certified stance and are not candidates. The walk's sheet pins it instead.)
       - The result bundle's replication record (which certified runs of the same recipe count as replicates in
         summary.json; if both pass, the run whose bundle is written first counts one, the later one two; the first
         round's runs never count, failed and on another task) is bookkeeping, not part of this reading.
