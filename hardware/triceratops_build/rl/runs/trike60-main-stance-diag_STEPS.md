<!-- Step sheet for the robot stance's diagnostic (model triceratops_horridus/robot): report-only probes on the two
checkpoints the first stances were judged on (runs trike60-main-stance1, seed 42, and trike60-main-stance2, seed 43, main
3b6b4576; both FAIL, read in runs/trike60-main-stance_MIDRUN_2026-11-30.md). It is next step 1 of that note. The owner
asked for this sheet on 1 Dec 2026; the diagnostic runs only after the owner's go on the FINAL sheet.

THE LEAD'S CHECKS BEFORE USE (1 Dec 2026), all in section 8: three rehearsals and three positive controls on a
policy made here, the last on the tools of 2349805b from a throwaway clone, with every value equal across them; an
independent check of the sheet and its tools (three lenses, 49 findings, 3 high), a narrow recheck of the fixes (two
lenses, 23 findings, none high), and a final check (4 low findings, none high or medium), all fixed; a smoke run of
the runner at 0eaf31f4, the tools as they stand. The tools for the run are those of the commit this sheet is FINAL
at; the runner records it.
-->

# Triceratops 60 cm: why the robot's stance steps in place. A diagnostic, report only. The steps.

*** FINAL, 1 Dec 2026. It runs only after you say go. ***

Everything here is a simulation. Nothing touches the robot, nothing is trained, and nothing is judged: no bar is
changed, no verdict is given or taken back, and the two runs' FAIL verdicts stand (stance sheet 2.5). It runs in my
own container, in a throwaway copy of the repository, not on Colab: it costs no compute units, and you have nothing
to do on Colab. Nothing on your Drive is changed: I only read files from it.


## 1. WHAT RUNS

  1.1  The two checkpoints the stances were judged on, each with its normalisation file. The sha256 values are those
       each run's 01_stance/models/handoff_choice.json names and its artifact_manifest.json lists (the copies
       downloaded and checked on 30 Nov 2026); the step counts are gate_verdict.json's stage_result.best_eval_timestep
       (best_model is the same pair in both runs):
         seed 42  trike60-main-stance1  robust_best_model.zip, the 800,000-step save
                  sha256:fe1482a8e5d776474700e9603c743c4898b86685860f4599c27977fa8f64ffb3
                  robust_best_model_vecnorm.pkl
                  sha256:9354a03584a097d67d4ad13335f8c7ba2eb8c02074c0fa141f4e7ceb21543e62
         seed 43  trike60-main-stance2  robust_best_model.zip, the 600,000-step save
                  sha256:da41641d482088f91369e02825917dd8f4b1106c7cdb67c549e7351baa191929
                  robust_best_model_vecnorm.pkl
                  sha256:0d0cb5cad8b4e40f467cd4d99902f9ac2df5d601e308519c2266a74e330e4066
       Also read from each run, for the checks of section 5: 01_stance/stance_heading_panel_selected.csv and
       01_stance/stance_heading_report.json (the certificate's own per-episode rows and report).

  1.2  The code: the repository at the judged commit's tree, main 3b6b4576 (this branch's environments/ and configs/
       are identical to it; stance_diag_run.sh and stance_floor_probe.py refuse to run on a tree that differs, tracked
       or untracked, and the runner checks before it calls the repository's two report tools; the compare, summary and
       spectra tools only read files). The repository's own report tools, unchanged:
       environments/shared/scripts/stance_gate_report.py (the six-heading certificate) and
       environments/shared/scripts/episode_trace_report.py (per-step actuator traces). And five tools committed on
       this branch with this sheet, in rl/analysis/:
         stance_floor_probe.py    one 40-episode panel at one heading, scored on the certificate's own per-episode
                                  bars (floor truth), with one probe change: an extra action filter, or a held pose,
                                  or none; or the statue; or, for the rehearsal only, a scripted oscillation in place
                                  of a policy. Built from the repository's own functions (its docstring names them,
                                  some of them private); it changes none of them. In its own process it wraps one
                                  name, stance_report.episode_stance_metrics, to count each foot's touchdowns; the
                                  wrapper returns the function's own result, and check V2 shows the rows unchanged.
         stance_probe_compare.py  row-by-row comparison of two panels, with their stamps (checks V1, V2, V4).
         stance_probe_summary.py  the classes of 3.1 and the answers of 3.2-3.3, applied by code as written there.
         stance_trace_spectra.py  per-joint frequency content of the traces (question d).
         stance_diag_run.sh       runs one checkpoint's jobs, four at a time.
       Why a tool of my own: the repository's probes (stance_gate_report.py --filter-actions and --hold-constant) give,
       on this stage, a stance_quality/v1 report that answers "does it fall?" (from episode length, and reward); its
       only support figure is the two front feet's touch-sensor duty, printed but not a bar here. These two policies
       never fall (every certificate episode reached the horizon). The repository's probes cannot say, on the
       certificate's floor-truth bars, whether the stepping stops; stance_floor_probe.py asks that.

  1.3  Where and how long: my container (Linux, 4 CPUs), with mujoco 3.10.0, stable-baselines3 2.9.0 and gymnasium
       1.3.0, the versions the repository's constraints.txt pins and Colab installed; torch 2.15.0 (CPU) and numpy
       2.5.5, which constraints.txt leaves to the platform (Colab had its own). Four jobs at a time, each on one
       thread. From the rehearsal on a policy that stands still (section 8): one checkpoint's set takes about 17 min,
       the statue panel about 2 min; both checkpoints about 35-40 min of rollouts (a stepping policy makes more
       contacts and may take longer), about 45-60 min with the fetching and the checks.

  1.4  Safety: the checkpoint and normalisation files come from outside the repository, so they are treated as
       untrusted, as the stance sheet's section 7 says. They are fetched only from your Drive, through the Drive tool,
       into a new empty folder in the container's scratch area; each is opened only after its sha256 matches both
       artifact_manifest.json and handoff_choice.json (section 4.2). Every tool here that opens a checkpoint
       (stance_floor_probe.py, stance_gate_report.py, episode_trace_report.py) opens it through the repository's own
       loader (environments/shared/policy_loading.py, load_sb3_checkpoint, on the CPU, with the plant identity
       checked), and none calls PPO.load, VecNormalize.load or pickle.load itself. The loader still unpickles both
       files: the .pkl through VecNormalize.load (and pickle.load if the statistics do not bind), the .zip through
       stable-baselines3's load, which unpickles every member but the schedules it replaces. So each file is a pickle;
       the sha256 check shows it is the file the run sealed, not that it is safe. They are opened only in a
       throwaway clone of this branch made in the scratch area (4.3), never in the working copy that commits and
       pushes; that clone is deleted after the results are written.


## 2. THE FOUR QUESTIONS, AND WHAT IS ROLLED FOR EACH

  Every panel below, unless it says otherwise: the certificate's 0 degree cell, that is 40 episodes from seed 3042
  (3042-3081), the whole scene at heading 0 (protocol whole_scene_yaw/v1), deterministic policy, the stance's own
  evaluation settings (10 ms servo delay, the per-episode plant draws, sensor noise on), scored with floor truth on
  the certificate's per-episode bars. Each checkpoint gets its own set.

  The control: the policy unchanged. It must reproduce the certificate's own 0 degree rows (check V2).
  The statue: action 0 every step, once for both checkpoints. It must stand clean (check V3).

  (a) Does the stepping stop when the policy's faster action content is filtered out? An extra first-order low-pass
      between the policy and the simulated robot (the repository's own probe filter; it stacks in front of the
      model's own 5.2 Hz filter and the delay; the policy still sees unfiltered observations), at three cutoffs. Of
      the 18-20 Hz content in the policy's command, this much reaches the simulated servos:
        25 Hz   a mild cut: about 17 %, against 26 % with the model's own filter alone
        2.5 Hz  below the model's own 5.2 Hz: about 4 %
        1.0 Hz  about 2 %
      (First-order filters at the 50 Hz control rate, as the repository discretises them, worked out at 19 Hz. At
      1 Hz, the 2.5 and 1.0 Hz filters pass about 91 % and 69 %, or 88 % and 67 % together with the model's own
      filter, so slow corrections are kept in part.)
  (b) Does the policy's mean pose stop the stepping without its feedback? The pose held constant: each actuator's
      mean command over steps 24-999 of the 0 degree cell's 40 episodes, as the local certificate measures it (the
      repository's own constant_hold_actions), in the repository's three hold variants:
        hold from reset            the held pose from the first step, blended in over 50 steps from the home pose
        hold after settle          the policy acts for steps 0-23, then the held pose from step 24
        hold after settle, ramped  the same, blended in over 50 steps from the policy's last command
      The statue is the fourth variant (the home pose, action 0).
  (c) Does the stepping stop with the sensor noise off? The whole six-heading certificate (stance_gate_report.py,
      40 seeds from 3042), with one setting changed in a copy of stance.toml kept outside the repository:
      observation_noise_eval = false. That turns off, in evaluation only, the per-step noise on the seven sensor
      groups that carry it (stance.toml line 36 at 3b6b4576: joint positions 0.005 rad, joint velocities 0.05 rad/s,
      gravity direction 0.02, angular velocity 0.02 rad/s, velocity 0.02 m/s, acceleration 0.2 m/s^2, foot touch
      2.5 N; the eighth key, the command, is 0). The servo delay and the plant draws are unchanged. It changes the
      task digest, so its report can never pass for a verdict (check V4). Read on its 0 degree cell like the panels
      above, and its six headings beside them.
  (d) Which legs and joints carry the rhythm? episode_trace_report.py on seeds 3042-3045 at heading 0 (the first four
      episodes of the control panel), and stance_trace_spectra.py on the traces: for each of the 12 joints, the peak
      frequency of the policy's command and the share of its fluctuation between 15 and 25 Hz; then each leg's share
      of that band. And, from the control panel, each foot's touchdown rate. For scale: a command with no rhythm
      (white noise) puts about 40 % of its fluctuation in that band, which is 10 of the 25 Hz the 50 Hz control rate
      can carry; the rehearsal's barely trained policy read 0.35-0.47 there (48 joint-episodes, its spectra.json,
      1 Dec 2026).


## 3. HOW EACH PANEL IS READ, FIXED BEFORE ANY CHECKPOINT IS ROLLED

  3.1  Each 0 degree panel but the control gets one class, decided in this order on the count of its 40 episodes
       that reach the horizon and on two medians over them, the touchdown rate and the all-feet support
       (stance_probe_summary.py applies them):
         F  falls                         fewer than 38 of the 40 reach the 1000-step horizon (the 0.95 rail)
         S  stepping stops                touchdowns at most 0.25 a foot a second and support at least 0.98 (the
                                          bars of these two figures)
         L  little stepping, low support  touchdowns at most 0.25, support below 0.98
         R  reduced                       touchdowns at most half the control's
         W  worse                         touchdowns above 1.25 times the control's, or support below 0.8 times the
                                          control's
         U  unchanged                     none of these
       The control is the reference and gets no class. A class says nothing about the other bars: each panel's clean
       count, window displacement, settle peak force, turn and, for the probe panels, touchdowns per foot are shown
       beside it, not read. A median can hide up to half of the 40 episodes (20).

  3.2  The answer to each question, and what it means:
       (a) is answered by the pair (2.5 Hz, 1.0 Hz). The same class at both: that class. S at one and R at the
           other: R. S or R at 2.5 Hz with F at 1.0 Hz: "S/R then F". Anything else: "mixed".
           S  the stepping stops when the content above the cutoff is removed: it rides on that content. It points
              to training that prices or removes the faster action content (next steps 4 and 5 of the note).
           R  that content carries part of the stepping, not all of it.
           U  the stepping does not ride on content above the cutoff: it is slower, or it comes from somewhere else
              than the commanded rhythm.
           F  the policy needs that content to stand, or cannot stand with the filter's added lag; a filter cannot
              tell these two apart.
           "S/R then F", "mixed", L or W: reported as found, with no reading about the cause ("S/R then F": the
           stepping stops or is reduced with less filtering and the robot falls with more, which points to lag or lost
           slow content, not to the rhythm).
           The 25 Hz row is the mild end of the three: it shows how the stepping responds as the cut deepens. It is
           reported, and not read for the cause.
       (b) is answered by "hold from reset": the held pose from the first step, with none of the policy's own motion
           before it.
           S  with the mean pose held, the stepping stops: the stepping is motion around a pose that needs none of
              it, so the policy is close to a still solution it does not find. Same pointer as (a) S.
           F  the pose needs feedback: the policy chose a pose it then has to fight. It points to the pose and the
              reward (next step 5 of the note), not to the action's rhythm alone.
           L, R, U or W: reported as found, no reading (a held pose that keeps stepping would be the robot bouncing
           on its own: unexpected).
           The two after-settle holds are reported beside it, as found, for whether the robot settles into the held
           pose from the policy's own state at step 24. Their settle bars (steps 5-23) carry the policy's own steps.
           If only the ramped one's class differs from the other two's, it is put down to its ramp, which blends from
           the policy's last instantaneous command, not from its mean (as in the positive control of section 8).
           Changed after a result (the first scripted positive control, 1 Dec 2026, about 01:26-01:30 UTC, repeated
           with the same figures in section 8; before any checkpoint was opened): (b) was "read on hold after settle,
           ramped first, then the other two"; it is now read on hold from reset. Reason: in that positive control the
           ramped after-settle hold read R under the four classes then in force (L under today's 3.1, as in section
           8's table): all-feet support 0.954-0.959 in every episode, about 43 of the 976 window steps unsupported,
           close to its 50-step ramp, while the hold after settle without a ramp (support 0.998-1.000) and the hold
           from reset read S. That points to the ramp itself, blending from one instant of the oscillation; an
           independent trace of four of its episodes put every unsupported window step in steps 25-69, inside the
           ramp's steps 24-73. The reason first recorded (commit e3a2c339), that the robot was still settling out of
           the scripted stepping, was contradicted by the hold without a ramp and replaced after the independent
           check.
       (c) is answered by the noise-off certificate's 0 degree cell, classed against the control like a panel.
           S  the stepping stops with the evaluation noise off: either the policy turns the sensor noise into steps,
              or it acts differently on inputs steadier than it trained on (3.5); this probe cannot tell the two
              apart. It points to the noise and robustness settings, which are yours to decide (D32, D37; next
              step 6 of the note).
           R  turning the noise off reduces the stepping (with the same two possible causes).
           U  the stepping is not driven by the evaluation noise; the policy makes it on its own.
           F, L or W: reported as found, no reading (unexpected).
           Its six-heading figures are reported beside it, as a report only: "N/40 seeds clean at every heading"
           under another task digest is not a pass of anything.
       (d) descriptive only, no class: which joints carry most of the 15-25 Hz command power, whether the rhythm sits
           on the front or the hind legs, and whether that matches the feet that touch down most.

  3.3  Two seeds (stance_probe_summary.py combine). A question gets a reading about the cause only where both
       checkpoints give it the same answer and that answer has a reading in 3.2. Where the answers differ: "differs
       between the seeds", both shown, no cause named. If only one checkpoint passes the checks of section 5, its
       answers are reported and no reading about the cause is given (one seed).

  3.4  What the readings lead to: proposals for you, nothing more. They feed the choice between next steps 4 (config
       pilots), 5 (code on main) and 6 (noise, delay or plant settings) of the note, and your revision of the bars
       (D40), which this diagnostic does not touch. Nothing here changes a run, a setting or a bar.

  3.5  What this diagnostic cannot show:
       - The probes are rolled at heading 0 only (the noise-off certificate excepted). The certificate needs all six.
       - 40 episodes a panel, read on medians: enough to see a class, not to give a bound.
       - The 2.5 and 1.0 Hz filters cut everything above about 1-2.5 Hz more and more, not the 18-20 Hz rhythm alone
         (the 2.5 Hz filter alone still passes about a third at 6-7 Hz); an S or R says that content above the cutoff
         carries the stepping, not which band. A filter also adds lag; it cannot separate "needs bandwidth" from
         "cannot take lag".
       - The action figures of a probe describe the command after the probe's change, not the policy's raw output.
       - The held pose is the mean command; on this robot the command maps to servo targets in a straight line
         (neutral + action x scale, environments/triceratops_horridus/scripts/derive_robot_model.py, step 4) and no
         actuator saturated in either run, so the mean command gives the mean target.
       - The after-settle holds carry the policy's own steps 0-23 in their settle bars, and the ramped one blends
         from one instant of the policy's command (3.2 b).
       - The policy and its observation scaling were learned with the noise on; with it off the policy sees steadier
         inputs than it ever trained on, so (c) cannot separate "the noise drives the steps" from "the policy acts
         differently on unfamiliar inputs". And it shows what the noise does, not what a policy trained without it
         would do.
       - The positive control of section 8 is open loop: a scripted shake cannot react to a filter or a hold, a
         trained policy can. Its held pose was about the home pose.
       - (d) uses four episodes and the command only (no foot data in the trace).
       - All of it is simulation. Nothing here says how the robot would stand.

  3.6  Any change to a rule of this section after the sheet is marked FINAL is labelled "changed after a result",
       with the reason, and the reading under the rule as written is reported beside it. Changes made before FINAL
       are listed in section 8.


## 4. THE STEPS (mine)

  4.1  Before: this sheet FINAL and your go. The five tools committed; the commit recorded with the results (the
       runner writes it to logs/tools_commit.txt; every probe panel records its tool's sha256).

  4.2  Fetch, then check before anything is opened (check V0). Through the Drive tool, into a new empty folder in the
       scratch area, the eight files of 1.1 (two checkpoints, two normalisation files, two panel CSVs, two report
       JSONs). For each: its sha256 against the run's artifact_manifest.json (the copies downloaded and checked on
       30 Nov 2026; nothing else in the bundle hashes the manifest, so these copies are the reference); for the four
       model files, also against handoff_choice.json's checkpoint_sha256 and normalization_sha256. Any difference:
       stop, open nothing, tell you.

  4.3  The throwaway clone: git clone of this branch into a new folder in the scratch area, at the tools' commit. All of
       4.4-4.6 runs from it, with --repo and the tools taken from it; the working copy is not used by any process that
       opens a checkpoint. The working copy's git status and HEAD are recorded in a file before 4.4 and checked, and
       recorded again, unchanged before 4.8.

  4.4  The statue, once: stance_floor_probe.py --zero-action (40 episodes from 3042, heading 0).

  4.5  Each checkpoint, one after the other: stance_diag_run.sh with the clone, the interpreter, a new output folder in
       the scratch area, the checkpoint and its normalisation file (40 episodes). It refuses a tree or tools that
       differ from their commits, an output folder that is not empty, inside the repository or inside a run or stage
       directory. It rolls the local certificate, the noise-off certificate, the control, the three filters, the
       trace, then the three holds (whose pose it takes from the local certificate's report, refusing one that scored
       another checkpoint), and writes one log per job and logs/jobs.txt.

  4.6  The checks of section 5, all of them, before any probe row is read.

  4.7  The readings: stance_probe_summary.py one for each checkpoint (its table, classes and answers), then
       stance_probe_summary.py combine for the two-seed reading of 3.3, and stance_trace_spectra.py's table for (d).

  4.8  The results go in runs/trike60-main-stance-diag_RESULTS.md: the checks with their outputs, both tables, the
       classes, the answers and readings, the limits of 3.5, every figure with its source and date, marked report
       only. The summaries (each well under 500 KB) are copied into the working copy beside it; the checkpoints,
       traces and panel files stay in the scratch area and are never committed. The clone is deleted. Then committed,
       pushed, and I tell you.


## 5. THE CHECKS, BEFORE ANY PROBE ROW IS READ

  V0  The eight files' sha256 (4.2). A difference stops everything before anything is opened.
  V1  The local certificate reproduces the run's own: stance_probe_compare.py csv on the run's
      stance_heading_panel_selected.csv and the local one. It first requires the stamps of both files to match
      (checkpoint, normalisation, task, gate, measurement, protocol, seeds, horizon, control step), then compares the
      17 per-episode fields of all 240 rows.
        - exit 0, all equal: reproduced.
        - exit 3, not all equal but every heading's clean count equal and the 0 degree medians of touchdown rate,
          all-feet support, window displacement and settle peak force each within 2 % of the run's (the tool prints
          them): "reproduced closely". The probes are then compared with the local control only, and the difference
          is reported with its size. (The run rolled on Colab's machine, with its own torch and numpy; a contact-rich
          simulation can drift apart from tiny floating-point differences. The 2 % is a choice, not derived, and this
          outcome of V1 could not be rehearsed: no run certificate exists for a policy made here.)
        - exit 1 or 2: stop that checkpoint's readings, and I tell you what differed.
  V2  The tool reproduces the certificate: stance_probe_compare.py probe on the control panel and the local
      certificate's 0 degree rows (it also requires the certificate to have scored the probe's checkpoint), 40 rows,
      17 fields. Must be all equal (same machine, same code path). Otherwise: stop that checkpoint's readings; the
      tool is at fault.
  V3  The statue stands clean: at least 38 of its 40 episodes clean (the statue panels read 40/40 on these seeds,
      stance sheet 2.2). Otherwise: stop all readings; the panel set-up is at fault.
  V4  The noise-off run is what it says: the runner's one-line check of the noise-off copy of stance.toml; its report
      head names gate sha256:182fd039... (unchanged) and another task digest than sha256:1c41ef61...; and
      stance_probe_compare.py csv --other-task on the local and the noise-off panel CSVs exits 0 (the stamps match
      but the task, and values differ: the setting took effect). Otherwise: stop (c) for that checkpoint: its
      noise_off/ is moved aside before stance_probe_summary.py one, so (c) shows "not read".
  V5  Every job of 4.5 has a line in logs/jobs.txt, with exit 0, or exit 1 for a certificate whose report ends in
      GATE: FAIL (the tool's exit code for a FAIL). A failed or missing local certificate stops V1, the holds and all
      of that checkpoint's readings; a failed or missing control stops all of that checkpoint's classes; any other
      failed or missing job stops only its own panel or question: stance_probe_summary.py then shows that panel as
      "missing" and the question that needs it as "not read", and reads the rest (its files are moved aside first
      if a failed job left one behind).
  stance_probe_summary.py repeats the identity checks before it classes anything: each panel is the probe its name
  says; all policy panels one checkpoint, normalisation and task, and the statue the same task; each certificate's
  rows the ones its report stamps, scored on that checkpoint and normalisation; the noise-off one under the same gate
  and another task. Any difference stops that checkpoint's readings.


## 6. WHAT YOU DO

  Only this: say go, once the sheet is FINAL. (Separately, still open from the runs: from each Colab tab, the end
  lines of the notebook's section 6, the screen line that is the first of stance sheet 2.1's three places, and the
  "Repository ref" line of the notebook's section 1.)


## 7. WHAT IT COSTS

  About 45-60 min of my container's time (1.3); no Colab compute units; nothing bought, nothing on your Drive changed.


## 8. CHECKS OF THIS SHEET

  - The rehearsal on the tools as committed at 2349805b (1 Dec 2026, 03:08-03:31 UTC), as 4.3-4.7 prescribe: the
    working copy's record before (03:07:58: no changed file, HEAD 2349805b); a throwaway clone of this branch at
    2349805b in the scratch area; the statue; stance_diag_run.sh on a policy made here (a PPO of the stance's own
    settings, trained 4,096 steps with the repository's training code), 40 episodes; stance_probe_summary.py one;
    the checks V2 and V4; the working copy's record after (03:31:25: no changed file, HEAD 2349805b); the clone
    deleted. Results:
      - the runner: every job exit 0 (the stand-in passes the certificate, so exit 0 there), 16 min 30 s from the
        first job to the last hold; logs/tools_commit.txt 2349805b92ea4485c465d89f1982147b6393df64; the statue panel
        about 2 min.
      - V2: "17 fields, 40 rows: all equal", exit 0. V3: the statue 40/40 clean.
      - V4: the noise-off copy differs from stance.toml in line 35 only ("observation_noise_eval = true" to
        "false"); its report head names task sha256:35ba9ec4... and gate sha256:182fd039...; compare --other-task:
        "17 fields, 240 rows: 1440 values differ ... the setting took effect", exit 0.
      - The summary: identity checks 7/7; every panel S, 40/40 clean, median touchdown rate 0 and support 1.000 (the
        barely trained policy stands like the statue); answers (a) S, (b) S, (c) S; both certificates 40/40 seeds
        clean. This checks the plumbing, not whether the probes can see stepping: the positive control does that.
      - The local certificate's 240 rows equal, in all 17 fields, the previous rehearsal's (on the tools of c72b35d5)
        and the first one's (which ran with stable-baselines3 2.9.2 and gymnasium 1.4.0): neither the tool changes
        nor those library versions changed the rollouts here.
  - The summary tool's other paths, tried on copies of the second rehearsal's folder (diag_rehearsal2, the same
    values) with the tools of 2349805b (their outputs not saved; repeated by the final check below on the same tools,
    with the same results, its outputs in the scratch area's diag_final_check): with a filter panel and the noise-off
    folder removed, it shows them "missing" and answers (a) and (c) "not read (missing panel)", (b) S; with the
    noise-on certificate CSV put in the noise-off folder, it refuses ("the CSV's task_sha256 is not its report's");
    combine, on a summary and an altered copy, read a shared answer, gave "differs between the seeds" with no reading
    for two different answers, and refused one checkpoint given twice. The compare tool refuses a control panel that
    records no checkpoint ("the probe's None").
  - The positive control on the same tools (1 Dec 2026, about 03:27-03:31 UTC, the same clone):
    stance_floor_probe.py --scripted-oscillation 19 0.17 (the statue's command plus a 19 Hz sine of amplitude 0.17
    on every joint, rms 0.12, each joint with its own fixed phase), 40 episodes from 3042 at 0 degrees, with each
    probe change; classes by stance_probe_summary.py's classify, against the shake as control:
        panel                      class  full  clean  touchdown/s  support  displacement m  settle peak BW
        control (the shake)          -     40     0       6.18      0.514     0.0932          2.81
        filter 25 Hz                 R     40     0       0.999     0.921     0.101           2.36
        filter 2.5 Hz                S     40     0       0          1.000     0.000652        1.41
        filter 1.0 Hz                S     40     2       0          1.000     0.00112         1.24
        hold after settle            S     40     0       0.0256     0.999     0.000858        2.81
        hold after settle, ramped    L     40     0       0.0384     0.956     0.00202         2.81
        hold from reset              S     40    40       0          1.000     0.000105        1.01
    Answers (a) S, (b) S. Every value equals the previous positive control's (5,320 of 5,320 row values over the
    seven panels) and the first one's. The panels register the stepping and its removal: a filter below the shake's
    frequency, or the mean pose held from reset or switched in at once, stops it; the mild 25 Hz cut reduces it;
    the ramped after-settle hold keeps little stepping but loses support during its ramp (L). The shake alone, open
    loop, gives a failure much like the two runs' (6.2 touchdowns a foot a second, support 0.51, 93 mm, 2.8 body
    weights, against the runs' 5.8-7.6, 0.32-0.52, 50-66 mm and 2.6-3.0: certificate 0 degree medians,
    runs/trike60-main-stance_MIDRUN_2026-11-30.md, "The two runs side by side", 30 Nov 2026): a rehearsal
    observation, not a result about the checkpoints. Question (c) has no positive control (the noise-off run needs
    a policy that reads its sensors); V4 checks that its setting takes effect.
  - Earlier runs, kept as history in the scratch area, with the same figures: the first rehearsal and positive
    control (about 01:05-01:30 UTC, on the tools before and between their first commits) and the second (about
    02:26-02:50 UTC, on c72b35d5).
  - The checks of this sheet and its tools (1 Dec 2026):
      - The independent check, three lenses (the tools' code, the sheet's facts, the readings and rules): 49
        findings, 3 high (class R decided on touchdowns alone; no reading for mixed filter classes, and 3.3 unclear
        on what "the same class" means; the reason given for the change to (b) contradicted by the positive
        control's own figures), 15 medium, 31 low. All fixed in c72b35d5.
      - A narrow recheck of those fixes, two lenses: 23 findings, none high, 6 medium (among them: the summary did
        not check a certificate's rows against its own report, so a misplaced file could have given (c) a wrong
        class; one missing side panel stopped every answer; (c)'s readings named one cause where 3.5 allows two;
        section 8's list of changes was incomplete), 17 low. All fixed in 2349805b and 35556b1e.
      - A final check of those fixes and of this section against the rehearsal's files: all 23 fixed, the figures
        of this section confirmed; 4 low findings (V4's stop did not keep (c) from the summary; the statue was said
        to be checked for a checkpoint it has none of; the runner refused a symlinked clone; this section did not
        say which folder the summary's other paths were tried on), all fixed in 0eaf31f4.
      - The tools at 0eaf31f4 differ from the rehearsed 2349805b only by the runner's resolved path (pwd -P) and
        wording. A smoke run at 0eaf31f4 (1 Dec 2026, 03:41-03:43 UTC; the stand-in policy, 2 episodes, the runner
        called through a symlink to a throwaway clone): every job ran (the two certificates exit 1, a FAIL, as 2
        episodes are fewer than the 40 the bound needs; every other job exit 0); the working copy's runner pointed at
        that clone refused ("the tools in ... are not ...'s", exit 2); the working copy unchanged.
  - Changes before FINAL, made after the rehearsal or the positive control but before any checkpoint was opened:
      - the 25 Hz row became the mild end of three cutoffs (it is not transparent at the 50 Hz control rate; its
        earlier wording, a "sanity row", was not committed);
      - (b) is read on hold from reset (3.2 b, with the reason, and the first reason recorded as replaced), and a
        difference in the ramped hold's class alone is put down to its ramp;
      - from the independent check: the classes L and W were added and S renamed "stepping stops"; (a) is read on
        the pair of cutoffs and its readings name "content above the cutoff", not "the fast rhythm"; (b) gives no
        reading for L, R, U or W, (c) none for F, L or W; 3.3 compares answers per question, reads only an answer
        that has a reading, and names no cause when only one checkpoint passes the checks (it compared classes
        before); 3.6 applies from FINAL (it applied from the first probe row seen);
      - from the recheck: (c)'s S and R readings name both possible causes; a missing panel leaves only its question
        unread (V5);
      - stable-baselines3 2.9.0 and gymnasium 1.3.0 were installed to match constraints.txt.
