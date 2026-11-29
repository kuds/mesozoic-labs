<!-- Step sheet for the 60 cm robot's first stance on the main pipeline (model triceratops_horridus/robot, on main since
PR kuds/mesozoic-labs#708). Decisions D54 (review the stance bars, then run), D60 (the bars) and D61 (the notebook as
it is, resumed in a second session if the cap stops it), DECISION_LOG.md; and main's decision D-D80 (PR #710, the
handoff choice of 2.1) as it stands at the commit of section 1. Its form follows the own-sensors sheet
(runs/trike60-ownsensors_STEPS.md). Every notebook name and line below was checked against
notebooks/sb3_training.ipynb at 3b6b4576 (main of 29 Nov 2026); "cell N" is the 0-based cell index in the .ipynb file
and "line L" a line of that cell's source. The two lines a stop prints before the runtime disconnects, "Flushing
Google Drive writes..." and "Disconnecting runtime in 5 seconds...", are not the notebook's:
environments/shared/notebook_runtime.py prints them (:42, :46), checked there at 3b6b4576.

THE LEAD'S CHECKS BEFORE USE, at the commit of section 1, 3b6b4576be686c7dff047a21f0d1399eabed550f (3b6b4576, main
after PR #710), 29 Nov 2026:
  - The values of 2.2 and 2.3 against stance.toml, key by key: "22 values checked (16 bars, 6 backstop), 0 differ";
    the five other values of 2.3: "5 other values checked, 0 differ"; and the file's whole stance key set against
    the sheet's: "file curriculum keys 27, sheet keys 27", none on one side only.
  - The notebook name check (every notebook name and line this sheet quotes, found in notebooks/sb3_training.ipynb):
    "88 strings checked, 0 missing"; and the lines the library prints (notebook_runtime.py, zero_action_baseline.py,
    trunk_record.py, early_stopping.py, stance_report.py, the bundle audit's "canonical-valid", baseline_watch.py,
    ancestors.py) with the notebook lines added after the reviews: "25 more strings checked, 0 missing". SB3's GPU
    warning (3.8 f) is SB3's own (stable_baselines3/common/on_policy_algorithm.py; the same text in 2.9.0, the
    version Colab installs under the repository's constraints.txt, and in 2.9.2).
  - The three digests of 2.1: the robot stance's task_sha256 and gate_sha256 in the committed
    configs/digest_snapshot.generated.txt, and the measurement, task and gate in the header of a one-seed zero-action
    stance_gate_report.py run on that tree (its verdict is FAIL, as one seed is fewer than the 40 the bound needs;
    only the header is read): "5 digests checked, 0 differ".
  - The D-D80 lines and texts this sheet quotes (2.1, 2.3, 3.8 f, 3.9, 4, 5, 6), each found in the file that prints
    or states it (train_base.py, stage_artifacts.py, handoff_choice.py, constants.py, stance_heading_gate.py,
    checkpoints.py, gates.py, docs/DRIVE_LAYOUT.md, the robot's README, the notebook): "26 D-D80 strings checked, 0
    missing". The selection grid follows from two of them and the key-set check: HANDOFF_SELECTION_SEED_START 2042,
    one seed per episode, and the certificate's 40 episodes (min_eval_episodes; the stance declares no
    stance_report_episodes), so 2042-2081.
  - If main moves before the run, all five checks are run again at the commit the lead then sends.
  - Earlier: the sheet was checked at the PR head 5bfea296 and at f6d29060 (the merge of PR #708, sent to the owner on
    29 Nov 2026). Neither has D-D80, so neither is used now (section 1).
  - Reviews (29 Nov 2026, independent lenses on this sheet at 5bfea296): the second review's 29 findings, 1 high (the
    PASS line of 3.9 named the bundle status "complete", which the notebook prints as "canonical-valid"); a recheck
    of those fixes, 15 findings (2 high, both the stop rule missing the second session, which trains in section 5;
    4 medium; 9 low); a second recheck, 12 findings (1 high: the flush cell section 5 added would have stayed in
    the copy the second session runs; 3 medium; 8 low); a narrow recheck of those fixes, 8 low findings (some the
    same item from both lenses), no high or medium. All are fixed in this version.
  - The D-D80 update (29 Nov 2026): what D-D80 changes in this run was mapped at 3b6b4576 by two independent
    read-only lenses (the notebook and trainer flow, with scratch runs of the choice, the resume and the judge; and
    the documents), 26 items, 4 marked high (two issues, each raised by both lenses: the commit, and the checkpoint
    the certificate is rolled on); all are in this version. An independent review of the update (two lenses at
    3b6b4576): 18 findings (some the same item from both lenses), no high, 4 marked medium (three issues: the
    banner against section 1's "When", 2.5 against D60 on a handoff-only FAIL, and 4.2 on a stance started at
    f6d29060), all fixed; a narrow recheck of those fixes: no high or medium, 6 low wording items, all fixed in
    this version, which is marked FINAL.
  - Section 8 (D62, the second seed, 29 Nov 2026, written while seed 42 trained): an independent check by two lenses
    at 3b6b4576 found 14 items, 1 high (nothing made the owner confirm which run a tab belongs to before acting) and
    7 marked medium (among them the wrong-SEED refusal, which the storage cell gives, not the trainer), all fixed; a
    narrow recheck of those fixes found no high, 1 medium (4.1, section 5 and the stop rule did not point to 8.1's
    which-run checks) and 8 low, all fixed in this version.
-->

# Triceratops 60 cm: the robot's first stance on the main pipeline, on Colab. The steps.

*** FINAL, 29 Nov 2026. It runs only on the main commit of section 1, 3b6b4576 (or one I send you later). ***

Everything here is a simulation on Google's computers. Nothing touches the robot. The policy this trains reads
simulator state the robot's own sensors do not give, so it cannot run on the robot as it is (the robot's README,
"Training").

Three rules for the whole sheet (as before):
  - If a line on screen differs from the line written here, stop (below) and tell me. Send me the line (a screenshot
    is fine).
  - Never change REPO_REF, SPECIES, EMBODIMENT, BEHAVIOR, ALGORITHM, N_ENVS, SEED, RUN_ID or CRITIC_PHASE of this run
    because an error message seems to suggest it. Never delete, move or edit anything in the run's folder on your
    Drive. I tell you when something changes.
  - A run keeps its settings; a run is never extended. A second session only finishes the same run (section 4).
What "stop" means in this sheet: until the run reaches its training (in a second session, the training of the rest
or, when nothing is left to train, the line that says so), stop means menu Runtime > Interrupt execution, then change
nothing and tell me. That point is, in a first session, the line "Timesteps: 11,000,000" of section 6 (3.8 f); in a
second session, the line in section 5 that starts "Checkpoint steps:" or "Nothing to resume:" (4.6 d). Once that line
has appeared, never interrupt the run: let it go on, and send me any line that differs. A red error stops the
notebook by itself; then follow section 5. While two runs train (section 8), interrupt or release only in a tab
whose name and RUN_ID line you have checked (8.1).


## 1. WHAT RUNS

    When:         once the banner above reads FINAL, on main (PR kuds/mesozoic-labs#708 has merged), at the commit of
                  The code, below.
    The purpose:  train the stance of the robot model triceratops_horridus/robot (stand on four feet at the home
                  pose for 20 s) with the main pipeline's notebook, notebooks/sb3_training.ipynb at REPO_REF, as it
                  is (D61), and judge it with main's six-heading stance certificate under the bars you approved on
                  29 Nov 2026 (D60). One run, one seed, the stance only; section 8 adds a second seed in its own
                  run (D62). The walk is a later session with a sheet of its own.
    The code:     one commit of main, 40 characters, used both in the address (3.1) and in REPO_REF (3.4):
                    3b6b4576be686c7dff047a21f0d1399eabed550f (3b6b4576, main after PR #710, 29 Nov 2026).
                  It holds main's decision D-D80 (the handoff choice of 2.1), which this sheet describes. Do not use
                  "main" itself: main can move between my check and your run; if it does, I send you a new commit.
                  Do not use f6d29060, which I sent earlier, or the PR head 5bfea296: neither has D-D80, and a stance
                  judged there could not be handed on to the walk on today's main (its reuse refuses a six-heading
                  stance with no handoff choice). If you already started a session on either, change nothing and
                  tell me first.
    The machine:  Hardware accelerator L4 GPU (the runtime type stays Python 3): the notebook's own setting (its file
                  asks for an L4). The time below was scaled from main's own Colab stances: the T. rex's two ran on a
                  Colab L4 runtime; the Compsognathus robot's runtime type is not recorded.
    The length:   11,000,000 steps, the stance's budget. Training is projected at about 16-24 hours on Colab. This
                  is a projection, not a measurement on Colab: it scales a 4-CPU test machine's speed (517-525 steps
                  per second between evaluations and about 82 s an evaluation, timed over about 1 % of a stance on
                  29 Nov 2026) by main's Colab stances, about 15.6-17.0 h by the T. rex's and about 21.9-23.8 h by the
                  Compsognathus robot's (D61; the robot's README, "Training"). The factor between Colab and the test
                  machine depends on the model, so the real time can fall outside 16-24 h. After training, in the
                  same session, come two more steps. First the handoff choice (2.1): about 0.75-1.7 h, an estimate
                  from the robot's episode times, not timed (the robot's README, "Training"). Then about 0.8 h for
                  the certificate and the result bundle: the T. rex's figure on a Colab L4 (main's
                  docs/NEXT_STEPS.md); this robot's has not been timed. The whole session then projects to about
                  17-19 h by the T. rex's stances, 5 h or more inside the cap, and to about 24-26 h by the
                  Compsognathus robot's, at or past the cap (projections: 17.2-19.0 h and 23.8-26.3 h in the robot's
                  design record, "After this PR: main's decision D-D80 (29 Nov 2026)"; the robot's README,
                  "Training"). A Colab session lasts
                  about 24 hours (the notebook's section 5), so a second session is likelier than before: be ready
                  for it. The cap may stop the stance during training, possibly well before the end, or after it,
                  during the choice or the certificate; section 4 finishes it in a second session either way.
                  (D61 chose this route, the notebook as it is with a second session if the cap stops the stance,
                  on the 16-24 h of training alone. D-D80 adds the choice after training, and main keeps D61's
                  route: the robot's design record, "After this PR: main's decision D-D80 (29 Nov 2026)". If you
                  want to change D61 now, tell me before the run.)
    Drive:        My Drive / mesozoic-labs / logs / triceratops_horridus / robot / ppo / trike60-main-stance1

    The settings, all in the notebook's cells of section 1 and section 2 (3.4 and 3.5 below):
      REPO_REF the commit above, SPECIES "triceratops_horridus", EMBODIMENT "robot", BEHAVIOR "stance",
      ALGORITHM "ppo", N_ENVS 4, SEED 42, QUICK_TEST False, CRITIC_PHASE False, RUN_ID "trike60-main-stance1";
      everything else as the notebook has it.


## 2. HOW THE STANCE IS JUDGED, FIXED BEFORE THE RUN

  2.1  THE RULE. The stance passes if and only if the notebook's certificate for it, main's six-heading stance
       certificate (gate kind stance_quality_heading/v1), gives the verdict PASS under the bars in
       configs/triceratops_horridus/robot/stance.toml at the commit of the session that judges it: the run's commit,
       which a resume keeps (4.2 pins the second session to it). The bars are listed in 2.2. A PASS counts only if
       stance.toml at the judging commit holds exactly the sixteen values of 2.2 and the values of 2.3, and the head
       of the certificate's own report (01_stance/stance_heading_report.txt) names the same measurement, task and
       gate as the statue panels of 2.2:
         measurement  floor-truth/v2 (sha256:b77dd6fa03130218e26c85e9d5ba6b13e7d4f99d8d3b9f5db80a6f0da870a6b3)
         task         sha256:1c41ef61f85b44ccc182c8ae52773198c4be875188009295f43a60775de72c82
         gate         sha256:182fd039fee0c91083e4dd4c2b438ac2d107e2efdd6da9d04bf8b99468438b9d
       (the head of both statue panels' reports, 29 Nov 2026; the task and gate are also the robot stance's lines of
       configs/digest_snapshot.generated.txt at 3b6b4576, and the lead checks all three again before the run.)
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
       values). Beside each, the statue's value: the robot doing nothing (zero action) in simulation, worst heading,
       seeds 3042-3081 / out of sample 3082-3161, 28 Nov 2026, re-run at these sixteen keys on 29 Nov 2026 with the
       same values (design record §8, "Built in commit 5", at 5bfea296). It shows where each bar sits; it is not
       this run's result.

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
         min_foot_load_share                0.17       the lightest foot carries at least 17 % of the     0.2153 / 0.2155
                                                       floor load (an even share is 25 %)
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
         min_avg_reward                     900.0      rail (D52, D40's number): mean episode reward      1500.0 / 1500.0
         min_full_horizon_fraction          0.95       rail (D52, D40's number): share of episodes that   1.000 / 1.000
                                                       reach the horizon
         settle_steps                       24         the split between the settle and the window, not   settled by step
                                                       a bar                                              6 / 8
       Not taken (D60): a reward rail relative to the statue (min_avg_reward_statue_ratio) and the other candidate
       checks. Not part of D60: the four sole bars stay out (they cannot be measured on this foot) and the hop watch
       stays off (the implementer's choice; you did not ask for it).

  2.3  THE COLLAPSE BACKSTOP, which can stop training early (stance.toml, the six collapse keys):
         collapse_peak_floor_reference   1500.0      the statue's stance reward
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
       evaluation reseeded with 1042, SEED + 1000: the same starts, plant draws and delay; the robot's sensor noise
       repeats only while each earlier episode lasts as many steps as in the other evaluations), so the peak and the
       drops compare the same starts; the rule and its numbers are unchanged.
       Also fixed in stance.toml, and checked with the rest: gate_schema_version 1, gate_kind
       "stance_quality_heading/v1", timesteps 11000000, statue_constants_physics_revision 1 (the physics revision
       the 1500.0 was measured on) and required_consecutive 3 (in the file's words, "scheduler hysteresis only";
       this certificate is rolled once, after training).

  2.4  NOT PASSED. The stance has not passed if any of these holds:
         (a) the verdict is FAIL (a FAIL whose reasons name only the handoff choice is a fault of the run, not a
             verdict on the bars: 3.9 and 2.5);
         (b) the backstop stopped training and the verdict after it is FAIL. A stop followed by PASS is still the
             certificate's pass under 2.1; I report the stop beside it;
         (c) the run ends with no verdict: no gate_verdict.json in 01_stance after section 4, for example when a
             second session cannot finish the stance. Then nothing is judged and nothing about the bars is read from
             the run; I tell you what happened and put the next step to you.

  2.5  WHAT FOLLOWS. D40's revision of the stance bars with you follows this run whatever its verdict (D54, D60), and
       with section 8 seed 43's too (8.4). A
       stance that fails on its bars keeps this verdict: no bar of 2.2 is changed before or during its judging, and it
       is not read again under these bars. It leads to that revision. Whether revised bars are then applied to this
       run's checkpoints, which D54 allows after a failed stance without training again, is part of that revision,
       decided with you then; it would be a new verdict under new bars, not this one. It would also make the handoff
       choice again, by the revised bars (2.1), so it could fall on another of the three checkpoints; it trains
       nothing, but it costs the choice's 0.75-1.7 h and the certificate's time on Colab again. A FAIL whose only
       reasons are about the handoff choice (3.9) is not a verdict on the bars: nothing about the bars is read from it,
       so it gives D40's revision nothing on them (the revision still follows this run, D60). Whether this run is then
       judged again under these same bars, with the choice made again, or trained again, and in what order with the
       revision, I put to you then. A passed stance keeps its verdict: main publishes it and it is not re-judged;
       changing its bars later means training the stance again, and any walk built on it (D54). The 0.8 mm drift bar is
       kept; if a stance that looks sound fails on it, it is revised after this run (D60).

  2.6  WHAT ONE RUN SHOWS. If it passes, this run's certificate is the pass for this stance at the main commit of
       section 1: the bundle publishes it as certified (the stance declares no number of certification seeds, so
       main's default of one applies). It certifies one checkpoint, the one handoff_choice.json names: the best of
       up to three on the 40 seeds from 2042 (2.1). The certificate's 40 seeds from 3042 played no part in that
       choice, and that same checkpoint is the one the walk later starts from. It is one seed. Any claim about the robot
       beyond this run, for example that the 60 cm robot reliably learns this stance, needs at least a second seed:
       section 8 (D62) adds one, read as 8.4 says. The robot doing nothing also passes these bars in simulation (2.2,
       29 Nov 2026), and every limit but one sits with a margin beyond the statue's value (the settle's airborne bar,
       0, equals it; min_eval_episodes, 40, is the panel's size, as the statue's was). So a PASS shows only that the
       trained policy, in simulation, stays within limits that standing still also meets; it may stand less cleanly
       than the statue and still pass. The four guards have not been shown to refuse a cheat stance on four feet (the
       robot's README, "Training"). Nor is it a like-for-like comparison with the build's own runs: it uses SB3's Tanh
       activation, not the build's ELU (D43), and at 4 environments an update takes half the build's samples (the
       robot's README, "Training").


## 3. THE STEPS

  3.1  Open this address (the commit of section 1; if I send you a newer commit, its address with it):
         https://colab.research.google.com/github/kuds/mesozoic-labs/blob/3b6b4576be686c7dff047a21f0d1399eabed550f/notebooks/sb3_training.ipynb
       Expect a notebook titled "Mesozoic Labs — Stable-Baselines3 Training".

  3.2  Menu File > Save a copy in Drive. Name the copy "trike60-main-stance1". Work in that copy, and use the same
       copy for the second session if section 4 is needed.

  3.3  Menu Runtime > Change runtime type. Runtime type: Python 3. Hardware accelerator: it should read L4 GPU, the
       notebook's own setting; if not, choose L4 GPU. Save. If L4 GPU is not offered, run nothing and tell me. If
       Colab later says it cannot connect to a GPU, close that message (never choose to connect without a GPU), run
       nothing, and tell me.

  3.4  Section "1. Setup & Installation", its first code cell ("# Install dependencies ..."). Set REPO_REF to the
       commit of section 1 (3b6b4576be686c7dff047a21f0d1399eabed550f).
       REPO_REF is a form field: type the 40 characters without quotation marks into the REPO_REF box beside the
       code, or edit the code line so that it reads REPO_REF = "<the 40 characters>", with the quotation marks.

  3.5  Section "2. Configuration", the code cell that starts "# ===== SPECIES SELECTION =====". Set exactly (a value
       in quotation marks below is written with them in the code line, for example RUN_ID = "trike60-main-stance1"):
         SPECIES            "triceratops_horridus"     (changed; in the menu)
         EMBODIMENT         "robot"                    (changed; in the menu)
         RUN_ID             "trike60-main-stance1"     (changed: a name of its own makes section 4 simpler)
       and check that these read as the notebook has them:
         ALGORITHM          "ppo"
         N_ENVS             4                          (D61: keep 4; do not raise it)
         SEED               42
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

  3.6  Leave every other cell as it is, in particular RESUME_STAGE = None (section 5's code cell), PUBLISH_RUN =
       False (section 6, "Publish this run (opt-in)") and MANUAL_NODE = None (section 7).

  3.7  Note the date and time, then menu Runtime > Run all. Allow Google Drive when the storage cell asks. Keep
       this tab open, and the computer awake and on power, until the end lines of 3.9. If the tab closes, reopen the
       same copy, run nothing, and tell me.

  3.8  Check these lines as they appear:
       (a) Section 1:
             Repository ref: <the commit of section 1>; commit: <the same 40 characters>
           (both read 3b6b4576be686c7dff047a21f0d1399eabed550f).
           Send me the line. If either differs from the commit of section 1, stop. Then:
             Colab setup complete (EGL rendering enabled).
       (b) Section 2:
             Model: Triceratops horridus (Robot)
             Algorithm: PPO
             Quick test mode: False
             Behavior recipe: stance
             Critic phase: off
       (c) Section 3, the storage cell:
             Google Drive mounted. Logs will be saved to: /content/drive/MyDrive/mesozoic-labs/logs
             RUN_ID 'trike60-main-stance1' starts a NEW run of Triceratops horridus (Robot): species triceratops_horridus, embodiment robot, algorithm PPO, run tree ppo/ (certification).
             Run directory: /content/drive/MyDrive/mesozoic-labs/logs/triceratops_horridus/robot/ppo/trike60-main-stance1 (new run: RUN_ID names no existing run)
           The RUN_ID line comes between two rows of "!" with the line "SPECIES and EMBODIMENT select the model,
           never RUN_ID: stop here if this is not the run the id is meant for." under it, and the Run directory line
           is followed by "Provenance: .../trike60-main-stance1/provenance.json" and "Trunk run: auto (...)": all
           expected (the owner's first session, 29 Nov 2026). After a restart of the session the mount line reads
           "Drive already mounted at /content/drive; ...", which is fine. Check the RUN_ID in the line reads exactly
           trike60-main-stance1. If it says "RE-ENTERS the existing run" instead, stop and tell me.
       (d) Section 3, the resolve cell:
             Behavior 'stance' -> deliverable 'stance'; chain: stance
           and in the table under it the row marked * is stance, with gate stance_quality_heading/v1. Then a line
           that starts "Trunk record:". Write down the TRUNK_FROM value it names (expected: TRUNK_FROM = ""); section 4
           needs it. Before it, "Trunk (auto) under ...: scanned 0 run(s) for nothing (the root is trained here)" and
           "skipped: the target is the root of its chain and is never reused across runs: it trains here" are
           expected (the owner's first session, 29 Nov 2026).
       (e) Section 4, the zero-action table: the row "Triceratops horridus (Robot)" ends
             OK — the statue passes the stance gate
           "CHECK GATE" there instead: stop and tell me.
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
           When training ends, the handoff choice of 2.1 runs: about 0.75-1.7 h more with nothing new on screen.
           Let it run. Then:
             Final model saved to: .../01_stance/models/stage1_final.zip
           and, a few lines later,
             Selected checkpoint: <name>
           where <name> is robust_best_model, best_model or stage1_final. Any of the three is expected (2.1), and so
           is "Loaded best model for next-stage: .../<name>.zip" (the words of main's
           environments/shared/reporting/stage_artifacts.py, which the notebook calls, for whichever was chosen).
           Send me the "Selected checkpoint" line. Then the certificate and the result bundle: about 0.8 h
           (section 1) with little on screen. Let it run to the end lines of 3.9.
           Not expected, but not a reason to interrupt either: a line that starts "Stage 1's handoff could not be
           chosen by the gated statistic" or "Handoff choice for stage 1: candidate", each with a traceback under
           it, or a line ".../01_stance/models/handoff_choice.json is ignored: ...". After either of the first two,
           the notebook tries the choice once more, after the "Eval (final model)" and "Best model eval:" lines and
           before "Selected checkpoint": up to about 1.7 h more with nothing new on screen, and the line may appear
           again. The third, if it comes, comes just before "Selected checkpoint" and may repeat during the
           certificate. Let it run to the end lines of 3.9 and send me these lines with them.

  3.9  THE END, in section 6:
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

    Use this section when the Colab session cap stops the stance before the end lines of 3.9 (D61): a disconnect
    with no red error about 24 hours after the time you noted in 3.7. If the runtime is lost earlier with no red
    error, tell me first; it is usually the same resume, and I tell you. Any stop with a red error goes to section 5
    first: tell me, and wait for me before a resume. If the PASS line of 3.9 ("stance: gate PASSED ...") appeared
    before the disconnect, the stance is judged and its bundle written: do not resume; download the notebook copy
    (section 6) and tell me.
    This is the notebook's own resume, section "5. Resume an Interrupted Node (Colab runtime cap)". A stance cut off
    during training has its periodic checkpoints (one every 100,000 steps, the newest five kept) and no final pair;
    the resume continues from the newest intact one, so up to about 100,000 steps are trained again (the steps since
    that checkpoint), more if the newest checkpoint was cut off (4.6 d). A stance cut off after training, during the
    handoff choice or the certificate (2.1), has its final pair: the resume then trains nothing ("Nothing to resume:
    ... its final pair ...", 4.6 d), and section 6 makes the choice if it was not finished, then rolls the
    certificate. With the choice after training, a cap is likelier than before (section 1, The length).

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
       that commit). A stance started and resumed at the commit of section 1 with SEED 42 meets neither of D-D80's
       resume refusals. If your first session ran at f6d29060 (or 5bfea296), do not resume it: tell me first
       (section 1). Pinned to that commit as this step says, it is not refused, but it would finish without the
       handoff choice, which the walk on today's main cannot take. Resumed at 3b6b4576 instead, a stance cut off
       during training is refused with a red error that says ".../01_stance/stage_config.json records no
       run.evaluation_seed: the stage was trained before decision D-D80"; one cut off after its final save is not
       refused. That red error is section 5, and so is the storage cell's "ResultBundleError: run directory already
       belongs to a different run: ..." if SEED or another setting differs from the first session (8.3).

  4.3  Section 2: every value as in 3.5, unchanged (RUN_ID "trike60-main-stance1", the interrupted run; RUN_LABEL "";
       SPECIES, EMBODIMENT, BEHAVIOR, SEED, RUN_KIND, QUICK_TEST and CRITIC_PHASE as there; RETRAIN_FROM ""), except
       one: TRUNK_FROM = the value the first session's "Trunk record:" line named (3.8 d; expected ""), never "auto".
       That is the notebook's step 1.

  4.4  Section 5's code cell, the one that starts "# ===== RESUME AN INTERRUPTED STAGE": set
         RESUME_STAGE = "stance"
       (The chain loop's message for a cut-off stance names it by its stage number, RESUME_STAGE = 1: the same node.)

  4.5  Note the date and time, then menu Runtime > Run all. Allow Google Drive. Keep the tab open and the computer
       awake and on power, as in 3.7.

  4.6  Check:
       (a) Section 1: "Repository ref: <the 40 characters of 4.2>; commit: <the same 40 characters>"; send it to me.
       (b) The storage cell:
             RUN_ID 'trike60-main-stance1' RE-ENTERS the existing run of Triceratops horridus (Robot): ...
             Run directory: ... (re-entering run 'trike60-main-stance1': holds 01_stance; bundle status none)
       (c) The resolve cell: "Trunk record:  ... names TRUNK_FROM = "<the value of 3.8 d>", this session's trunk."
       (d) Section 5:
             Resuming 'stance' (stage 1) from .../01_stance/models
             Newest intact periodic checkpoint: .../stage1_<steps>_steps.zip
             Matched VecNormalize:              .../stage1_vecnormalize_<steps>_steps.pkl
             Checkpoint steps: <steps> of 11,000,000 — remaining budget: <rest>
           "WARNING: skipping ..." lines between the first two lines are fine (the cell falls back to an older intact
           checkpoint), and so is a line "(<N> newer candidate(s) skipped as incomplete/corrupt — see warnings above)"
           just before "Checkpoint steps:".
           With REPO_REF as in 4.2 no "WARNING: 'stance' recorded git_commit ..." line should appear; if one does,
           let it run and send me the line (I then check the bars at the judging commit, 2.1). If the cell instead
           says "Nothing to resume: 'stance' already holds", it depends on what follows:
             - "... its final pair ...": the first session had finished training (the cap struck during the handoff
               choice or the certificate); let it run, and expect (f);
             - "... a gate verdict ...": the first session had also judged the stance; there is no "Judging" line
               after it. Let it run, change nothing (not RUN_ID, whatever a message says), and send me every line
               from here to the end; a red error then goes to section 5.
       (e) After "Checkpoint steps:", section 5 trains the rest: a block between two lines of "=" with "Node stance
           (stage 1): Stance (ppo)", "Timesteps: <rest>" and "VecNormalize loaded from: ...", then hours with little
           on screen. When training ends, the handoff choice (2.1) runs, about 0.75-1.7 h more with nothing new on
           screen, and then "Final model saved to: .../stage1_final.zip". Expected, and not a reason to change
           anything: the GPU UserWarning, lines that start "EvalCollapseEarlyStop:" or "BaselineProgress:" (3.8 f),
           and "WARNING: the final pair of 'stance' is incomplete ..." (the cap struck during the final save). Let it
           run. The handoff choice's lines of 3.8 f that are not expected are not a reason to interrupt here either:
           let it run and send them.
       (f) Section 6: the line "Behavior 'stance' -> stance; chain: stance" and the "# Node stance ..." header, as in
           3.8 f; then "Not reusing 'stance' from ...: .../01_stance has no gate_verdict.json, so its gate verdict is
           unknown: ..." (expected: the stance is trained but not yet judged; do nothing it suggests); then
           "Judging 'stance': ... holds trained checkpoints but no gate verdict." Then the final model's evaluation
           lines ("Eval (final model): ...", "Best model eval: ..."). If the choice was not finished, or failed (in
           the first session, or at the end of section 5's training), it is made next: about 0.75-1.7 h with
           nothing new on screen. Then "Selected checkpoint:
           <name>" (robust_best_model, best_model or stage1_final, as in 3.8 f; the choice's lines of 3.8 f that are
           not expected are not a reason to interrupt), then the certificate and the bundle, about 0.8 h, and the end
           as in 3.9.

  4.7  Tell me it happened, with these lines. If the cap stops the second session too, tell me before a third.


## 5. MESSAGES THAT MEAN: STOP AND TELL ME

    Any red error other than the FAIL lines of 3.9; any line that starts "Refusing"; "CHECK GATE" in the zero-action
    table; "RE-ENTERS" in the first session; a "Repository ref" commit other than the one of section 1 or, in a
    second session, other than the first session's; "Result bundle is publishable but not complete"; anything else
    in red except pip's dependency warnings and the lines 3.8 f and 4.6 e and f list as expected or as not a reason
    to interrupt.
    If, without RESUME_STAGE set, section 6 says the stance "holds checkpoints but no completed stage ... an
    interrupted node", the stance was cut off: change nothing, tell me and wait; I send you to section 4.
    Do not change any value, do not delete anything. Send me the line. Leave the tab and the runtime as they are
    until I answer; I tell you when to release it. If you must release it before I answer, first check the tab's
    name and RUN_ID line (8.1; never release a run whose output is still growing), then do as the notebook
    itself says before deleting a runtime:
      1. Download the notebook (File > Download > Download .ipynb).
      2. Menu Insert > Scratch code cell (a cell beside the notebook that is not saved in it). Paste this line into
         it, run it, and wait until it finishes:
           from google.colab import drive; drive.flush_and_unmount()
      3. If you used a normal code cell instead, delete it now (click in it, then menu Edit > Delete selected
         cells): the copy must keep only the notebook's own cells (3.6), as the second session runs all of them.
      4. Menu Runtime > Disconnect and delete runtime, and tell me you did.
    Deleting the runtime without that flush can lose the end of a file the run was still writing to Drive.


## 6. WHAT TO SAVE AND SEND ME

    - Leave the whole run folder on Drive as it is; I read it there:
        My Drive / mesozoic-labs / logs / triceratops_horridus / robot / ppo / trike60-main-stance1 /
    - Send me, after each session: the notebook copy with its outputs (File > Download > Download .ipynb), which is
      that session's training log; its "Repository ref" line; the end lines of 3.9; and any line from section 5.
    - What the folder holds, for the record (docs/DRIVE_LAYOUT.md in the repository):
        the run: provenance.json, plant_identity.json, trunk_run.json, zero_action_baseline.json, training_summary.txt
          and the result bundle (artifact_manifest.json, collected_results.csv, and summary.json when the stance is
          certified);
        01_stance/, among its files: stage_config.json (the recipe, the commit the stance trained at, and the
          evaluation seed during training, run.evaluation_seed 1042),
          task_fingerprint.json, plant_identity.json, gate_verdict.json, the certificate (stance_heading_report.txt,
          stance_heading_report.json, stance_heading_panel_selected.csv) and its sidecar handoff_in_training.json,
          evaluation_selected.csv, evaluation_final.csv, the training logs (progress.json, evaluations.npz,
          diagnostics.npz, eval_episodes.csv, train_episodes.csv, gate_progress.npz, policy_probe.npz,
          tensorboard/), stage_summary.txt, figures/, replays/ and models/ (the checkpoints, and
          handoff_choice.json: which of robust_best_model, best_model and stage1_final the choice of 2.1 picked, and
          how each did on the selection grid 2042-2081);
        beside the run, in .../triceratops_horridus/robot/: reports/ (the run's report and the model's run index) and
          zero_action_baselines/.


## 7. WHAT I DO WITH IT (not for you to do)

    - The run folder copied into my working storage, and every file checked against the sha256 that
      artifact_manifest.json records for it.
    - First the record: the commit of each session (each "Repository ref" line, and stage_config.json's git_commit);
      the sixteen keys of 2.2 and the values of 2.3 in stance.toml at the judging commit, line by line, and the
      measurement, task and gate the certificate's report names (2.1); SEED 42, N_ENVS 4, CRITIC_PHASE off; in
      stage_config.json, run.evaluation_seed 1042 (a stance trained before D-D80 has none); in
      01_stance/models/handoff_choice.json, the gate digest of 2.1, the task, the selection seeds 2042-2081 and the
      checkpoint it names, which must be the one the certificate's report scored; the bundle's status. Any
      difference is told to you before anything is read.
    - Then the verdict as 2.1 reads it, quoted from the tools' own output (gate_verdict.json and the last lines of
      stance_heading_report.txt), with each heading's result.
    - The checkpoints are files from outside the repository, so I treat them as untrusted. Each is opened only after
      its sha256 matches artifact_manifest.json, and only through the repository's own loaders, main's
      environments/shared/policy_loading.py (load_sb3_model, load_sb3_checkpoint), the path the notebook itself uses;
      never with PPO.load, VecNormalize.load or pickle.load called directly. load_sb3_model puts its own values (the
      stage config's, or the loader's own inference values) in place of the schedules the archive stores, instead
      of unpickling them, but SB3 still unpickles the archive's other members, so a model archive, like the
      normalisation file, is a pickle. The sha256 check shows that each file is the one the bundle sealed, not that
      it is safe; the folder is read only from your own Drive, and the files are opened only in a throwaway
      working copy.
    - Then D40's revision of the bars with you (2.5). The walk needs a certified stance, then the warm-start noise
      scan on it, then a session of its own (the robot's README, "Training"; main's docs/NEXT_STEPS.md). Whether it
      waits for the revision is yours to decide then: no decision sets that order, and a revision after a walk
      trains the stance and the walk again (D54).


## 8. THE SECOND SEED (D62): SEED 43, RUN_ID trike60-main-stance2

    D62: a second seed of this stance, in parallel with the first, decided 29 Nov 2026 once the first had started.
    Do not start it until I tell you this section is checked.

  8.1  KEEPING THE TWO RUNS APART (for both runs, from now on):
       - The two tabs and copies: trike60-main-stance1 is seed 42, trike60-main-stance2 is seed 43. Before you do
         anything in a tab (interrupt, release, Run all, a second session), check the name at the top of the tab,
         and check section 2's code lines read RUN_ID = "<that run's id>" and SEED = <42 or 43>.
       - If a copy's runtime is still connected, or its output is still growing, that run has not been stopped by
         the cap: run nothing and release nothing in it, and tell me which copy. Interrupt or release only in the
         tab of the run I name. (This comes before 4.1's release step, for both runs.) A stop under "What stop
         means" or section 5 you make yourself, at once, in the tab you are working in, after checking its name and
         RUN_ID line; anything else only in the tab of the run I name.
       - Never end or terminate a session from a Colab dialog or from Colab's list of sessions, even if Colab offers
         it to free a GPU: that would stop the other run. Close the dialog, run nothing, and tell me.
       - Write every note under the run's name (stance1 or stance2): the start time of 3.7, the "Trunk record" value
         of 3.8 d, the lines you send. Start every message and screenshot to me with the run's name, and wait for my
         answer to name the run before you act on it (the stops above excepted).

  8.2  BEFORE SEED 43 STARTS: in Colab, where it shows them (the resources panel), read how many compute units an hour
       the L4 uses and your remaining balance, and send me both. The two runs together project to about 34-53 L4 hours
       (2 x 17-26 h, section 1; a projection), a little more for each run that needs a second session (its setup and
       up to about 100,000 steps trained again, section 4); seed 42 has already used part of its share. Colab's
       resources panel, read by the owner on 29 Nov 2026 with both runs going: Colab Pro+, 2666.16 compute units
       available, a usage rate of about 4.66 units an hour for the 2 active sessions (about 2.33 an hour each; the
       owner's first reading, about 1.7 an hour, is superseded). So the two runs project to about 80-125 units
       (2.33 x 34-53 h; a projection), under 5 % of the balance.

  8.3  WHAT CHANGES against sections 1-7, and nothing else:
       - A second Colab session, beside the first; the first goes on untouched. Use a separate copy of the notebook:
         in 3.2 name it "trike60-main-stance2", and use that copy for this seed's second session too.
       - 3.5: RUN_ID "trike60-main-stance2" and SEED 43 (changed from 42); every other value as in 3.5, and REPO_REF
         the same commit of section 1, 3b6b4576be686c7dff047a21f0d1399eabed550f. SEED is not shown on screen
         before training (only in the training summary at the end, "Seed: 43"), so before Run all check the code line
         reads exactly SEED = 43 and send me a screenshot of section 2's code cell with the RUN_ID and SEED lines;
         send the "Seed:" line with the end lines of 3.9.
       - The machine: a second L4 GPU session at the same time, about twice the compute units while both run. If
         Colab will not connect a second GPU session, run nothing in this copy and tell me (8.1: never end the other
         session to make room).
       - The lines: wherever the sheet shows trike60-main-stance1, this run shows trike60-main-stance2 (3.8 c, the
         Drive folder of sections 1 and 6, 4.3, 4.6 b). Check the RUN_ID letter by letter. Also expected: in the
         zero-action step (3.8 e), "Unchanged: .../zero_action_baselines/20261129_221234.json holds the same baseline
         apart from its time; no new record" in place of "Saved: ...", then "Copied to run:
         .../trike60-main-stance2/zero_action_baseline.json"; the table row is the same. (A "Saved: ..." line there
         instead is also fine; send it to me.) And in the storage cell of
         any session, of either run, that starts after the other run has ended: after the Provenance line (in a
         first session, after the Trunk run line), a block
         "Run index (.../triceratops_horridus/robot/reports/INDEX.md), first lines:" of up to 13 lines. It is only
         read; change nothing.
       - In the files, the values that follow from SEED differ: SEED 43 (provenance.json training_seed,
         stage_config.json run.seed); run.evaluation_seed 1043, not 1042 (2.3, sections 6 and 7); and in
         provenance.json the checkpoint-selection and publication seeds 1043 and 3043, so the 30-episode final and
         selected evaluations (evaluation_final.csv, evaluation_selected.csv) start at 3043. Section 7 reads SEED 43
         for this run. The selection grid of the handoff choice (2042-2081) and the certificate's seeds (3042-3081)
         are the same as the first run's: the code fixes them (environments/shared/constants.py:43 and :34), not
         SEED; the provenance's certification_panel stays 3042.
       - This seed's second session, if the cap stops it (section 4, after 8.1's checks): the same steps in this
         copy, with RUN_ID "trike60-main-stance2" and SEED 43. The wrong SEED is refused: the storage cell (section
         3) stops, after its RE-ENTERS and Run directory lines and before anything is written, with a red error that
         starts "ResultBundleError: run directory already belongs to a different run: {'training_seed': (43, 42),
         ...". The same refusal, with (42, 43), guards the opposite mix-up, SEED 43 in seed 42's run. Either is
         section 5.
       - Both runs write into the model's folder on Drive (.../triceratops_horridus/robot/): each into its own run
         folder; zero_action_baselines/ (seed 43 may add nothing there, above) and reports/ (each run's report and
         the model's run index, written when a run ends). Nothing else is shared, and neither run writes into the
         other's folder.

  8.4  THE TWO-SEED READING, fixed before seed 43 starts:
       - Each run is judged on its own by 2.1-2.4, under the same bars and with the same checks (I check each run's
         judging commit, report and files as 2.1 and section 7 say).
       - A run counts as a seed only if it ends with a verdict on the bars that 2.1's checks admit. It counts as no
         seed if it ends with no verdict (2.4 c), with a FAIL that names only the handoff choice (3.9), or with 2.1's
         checks failing ("no pass is claimed"). A handoff-only FAIL that is judged again under these same bars at
         3b6b4576 (2.5) counts with its new verdict; one trained again is a new run, which takes the place of the
         one it replaces in this reading, its SEED decided with you then (2.5).
       - Both count, both PASS: the stance passes these bars on two of two seeds, in simulation, at 3b6b4576, with
         2.6's limit (standing still also passes these bars). No claim about the real robot, and none beyond these
         two seeds.
       - Both count, one PASS and one FAIL: one seed of two passes, so passing is not shown to be reliable at these
         bars. The passed run keeps its certificate (2.5, 2.6).
       - Both count, both FAIL: neither seed passes these bars.
       - One counts: a one-seed result only, with no two-seed verdict. Its PASS keeps its certificate (2.6); its
         FAIL on the bars is read as 2.5 says.
       - Neither counts: no reading; I put the next step to you.
       - D40's revision follows whatever the verdicts (2.5, D60). I read D62 (a verdict needs two seeds) as meaning
         it waits until both runs are judged or have ended with no verdict; if you want it sooner, tell me.
       - Which run the walk later starts from is not decided here; the walk's own sheet names it. (Left to
         TRUNK_FROM "auto", the notebook takes the run whose certified stages cover the most of the chain, and on a
         tie the greatest run directory name, so trike60-main-stance2 if both pass; the walk's sheet pins it
         instead.)
       - The result bundle's replication record (which certified runs of the same recipe count as replicates in
         summary.json; if both pass, the run whose bundle is written first counts one, the later one two) is
         bookkeeping, not part of this
         reading.
