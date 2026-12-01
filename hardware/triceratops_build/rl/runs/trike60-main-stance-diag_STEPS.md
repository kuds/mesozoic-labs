<!-- Step sheet for the robot stance's diagnostic (model triceratops_horridus/robot): report-only probes on the two
checkpoints the first stances were judged on (runs trike60-main-stance1, seed 42, and trike60-main-stance2, seed 43, main
3b6b4576; both FAIL, read in runs/trike60-main-stance_MIDRUN_2026-11-30.md). It is next step 1 of that note. The owner
asked for this sheet on 1 Dec 2026; the diagnostic runs only after the owner's go on the FINAL sheet.

THE LEAD'S CHECKS BEFORE USE: filled in when the sheet is marked FINAL (section 8).
-->

# Triceratops 60 cm: why the robot's stance steps in place. A diagnostic, report only. The steps.

*** DRAFT, 1 Dec 2026. Not to be run before it is marked FINAL and you say go. ***

Everything here is a simulation. Nothing touches the robot, nothing is trained, and nothing is judged: no bar is
changed, no verdict is given or taken back, and the two runs' FAIL verdicts stand (stance sheet 2.5). It runs in my
own working copy, not on Colab, so it costs no compute units, and you have nothing to do on Colab. Nothing on your
Drive is changed: I only read files from it.


## 1. WHAT RUNS

  1.1  The two checkpoints the stances were judged on, each with its normalisation file, as each run's
       01_stance/models/handoff_choice.json names them and its artifact_manifest.json seals them:
         seed 42  trike60-main-stance1  robust_best_model.zip (800,000 steps)
                  sha256:fe1482a8e5d776474700e9603c743c4898b86685860f4599c27977fa8f64ffb3
                  robust_best_model_vecnorm.pkl
                  sha256:9354a03584a097d67d4ad13335f8c7ba2eb8c02074c0fa141f4e7ceb21543e62
         seed 43  trike60-main-stance2  robust_best_model.zip (600,000 steps)
                  sha256:da41641d482088f91369e02825917dd8f4b1106c7cdb67c549e7351baa191929
                  robust_best_model_vecnorm.pkl
                  sha256:0d0cb5cad8b4e40f467cd4d99902f9ac2df5d601e308519c2266a74e330e4066
       Also read from each run, for the checks of section 5: 01_stance/stance_heading_panel_selected.csv and
       01_stance/stance_heading_report.json (the certificate's own per-episode rows and report).

  1.2  The code: the repository at the judged commit's tree, main 3b6b4576 (this branch's environments/ and configs/
       are identical to it; every tool below refuses to run otherwise). The repository's own report tools, unchanged:
       environments/shared/scripts/stance_gate_report.py (the six-heading certificate) and
       environments/shared/scripts/episode_trace_report.py (per-step actuator traces). And five tools committed on
       this branch with this sheet, in rl/analysis/:
         stance_floor_probe.py    one 40-episode panel at one heading, scored on the certificate's own per-episode
                                  bars (floor truth), with one probe change: an extra action filter, or a held pose,
                                  or none; or the statue; or, for the rehearsal only, a scripted oscillation in place
                                  of a policy. Built only from the repository's own functions (its docstring names
                                  them); it changes none of them.
         stance_probe_compare.py  row-by-row comparison of two panels (the checks of section 5).
         stance_probe_summary.py  the readings of section 3, applied by code exactly as written there.
         stance_trace_spectra.py  per-actuator frequency content of the traces (question d).
         stance_diag_run.sh       runs one checkpoint's jobs, four at a time.
       Why a tool of my own: the repository's probes (stance_gate_report.py --filter-actions and --hold-constant)
       answer "does it fall?", read on the two front feet's touch sensors, and these two policies never fall (every
       certificate episode reached the horizon). They cannot say whether the stepping stops. stance_floor_probe.py
       asks that, on the same bars the certificate used.

  1.3  Where and how long: my working copy (a Linux container, 4 CPUs), with mujoco 3.10.0 (the version the repository
       pins), stable-baselines3 2.9.2 and torch 2.15.0 (CPU). Four jobs at a time, each on one thread. The timing
       test and the rehearsal on a policy I made here (1 Dec 2026): a 40-episode panel takes about 2.5 min; a
       six-heading certificate about 15 min in one process; one checkpoint's whole set 16 min 44 s (section 8). For
       both checkpoints and the statue: about 35-40 min. No Colab compute units.

  1.4  Safety: the checkpoint and normalisation files are files from outside the repository, so they are treated as
       untrusted, as the stance sheet's section 7 says. They are fetched only from your Drive, through the Drive tool,
       into a new throwaway folder; each is opened only after its sha256 matches both artifact_manifest.json and
       handoff_choice.json (section 4.2); and only through the repository's own loader
       (environments/shared/policy_loading.py, load_sb3_checkpoint, on the CPU, with the plant identity checked),
       which every tool here uses. Nothing is ever loaded with PPO.load, VecNormalize.load or pickle.load called
       directly. The sha256 check shows the files are the ones the runs sealed, not that they are safe.


## 2. THE FOUR QUESTIONS, AND WHAT IS ROLLED FOR EACH

  Every panel below, unless it says otherwise: the certificate's 0 degree cell, that is 40 episodes from seed 3042
  (3042-3081), the whole scene at heading 0 (protocol whole_scene_yaw/v1), deterministic policy, the stance's own
  evaluation settings (10 ms servo delay, the per-episode plant draws, sensor noise on), scored with floor truth on
  the certificate's per-episode bars. Each checkpoint gets its own set.

  The control: the policy unchanged. It must reproduce the certificate's own 0 degree rows (check V2).
  The statue: action 0 every step, once for both checkpoints. It must stand clean (check V3).

  (a) Does the stepping stop when the policy's fast action rhythm is filtered out? An extra first-order low-pass
      between the policy and the robot (the repository's own probe filter; it stacks in front of the robot's own
      5.2 Hz filter and the delay; the policy still sees unfiltered observations), at three cutoffs:
        25 Hz   a mild cut: of the 18-20 Hz content in the policy's command, about 17 % reaches the servos instead
                of 26 % today (the robot's own filter alone)
        2.5 Hz  below the robot's own 5.2 Hz: about 4 % reaches them
        1.0 Hz  about 2 %
      (First-order filters at the 50 Hz control rate, as the repository discretises them, worked out at 19 Hz; at
      1 Hz, the 2.5 and 1.0 Hz filters pass about 88 % and 67 %, so slow corrections are kept in part.)
  (b) Does the policy's mean pose stand still without its feedback? The pose held constant: each actuator's mean
      command over steps 24-999 of the 0 degree cell's 40 episodes, as the local certificate measures it (the
      repository's own constant_hold_actions), in the repository's three hold variants:
        hold after settle          the policy acts for steps 0-23, then the held pose from step 24
        hold after settle, ramped  the same, blended in over 50 steps (rules out a switching jolt)
        hold from reset            the held pose from the first step, blended in over 50 steps
      The statue is the fourth variant (the home pose, action 0).
  (c) Does the stepping stop with the sensor noise off? The whole six-heading certificate (stance_gate_report.py,
      40 seeds from 3042), with one setting changed in a copy of stance.toml kept outside the repository:
      observation_noise_eval = false. That turns off, in evaluation only, the per-step noise on all eight sensor
      groups (joint positions 0.005 rad, joint velocities 0.05 rad/s, gravity direction 0.02, angular velocity
      0.02 rad/s, velocity 0.02 m/s, acceleration 0.2 m/s^2, foot touch 2.5 N); the servo delay and the plant draws are
      unchanged. It changes the task digest, so its report can never pass for a verdict (check V4). Read on its
      0 degree cell like the panels above, and its six headings beside them.
  (d) Which legs and joints carry the rhythm? episode_trace_report.py on seeds 3042-3045 at heading 0, and
      stance_trace_spectra.py on the traces: for each of the 12 joints, the peak frequency of the policy's command
      and the share of its fluctuation between 15 and 25 Hz; then each leg's share of that band. And, from the
      control panel, each foot's touchdown rate. For scale: a command with no rhythm (white noise) puts about 40 %
      of its fluctuation in that band, as the band is 10 of the 25 Hz the 50 Hz control rate can carry; the
      rehearsal's barely trained policy read 0.35-0.48 there (48 joint-episodes).


## 3. HOW EACH PANEL IS READ, FIXED BEFORE ANYTHING IS ROLLED

  3.1  Each 0 degree panel falls in one of four classes (stance_probe_summary.py applies them):
         F  falls       fewer than 38 of its 40 episodes reach the 1000-step horizon (the certificate's 0.95 rail)
         S  stops       38 or more reach it, the median touchdown rate is at most 0.25 per foot per second and the
                        median all-feet support at least 0.98 (the two stepping bars of the certificate)
         R  reduced     38 or more reach it, not S, and the median touchdown rate is at most half the control's
         U  unchanged   none of these
       Beside the class, every panel shows its clean episodes (all the certificate's per-episode bars), the medians
       of window displacement, settle peak force and turn, and the touchdown rate per foot. The class is the reading;
       the other figures are shown, not judged.

  3.2  What each class means, question by question:
       (a) the filters, read at 2.5 Hz and 1.0 Hz:
           S  the fast rhythm is not needed to stand; the stepping rides on it. It points to training that prices or
              removes fast action content (next steps 4 and 5 of the note).
           R  the fast rhythm carries part of the stepping, not all of it.
           U  the stepping does not ride on fast content: it is slower than the cutoff, or it comes from somewhere
              else than the commanded rhythm.
           F  the policy needs its fast content to stand, or cannot stand with the filter's added lag; a filter
              cannot tell these two apart.
           The 25 Hz row is the mild end of the three: it shows whether a small cut already changes the stepping
           (how the stepping responds as the cut deepens). It is reported, and not read for the cause.
       (b) the holds, read on "hold from reset" first: the held pose from the first step, with none of the
           policy's own motion before it. The two after-settle variants are read beside it, for whether the robot
           settles into the held pose from the policy's own state at step 24; their settle bars (steps 5-23) still
           carry the policy's own steps. (Set so after the positive control of section 8, before any checkpoint row
           was rolled: there the ramped after-settle hold read R, all-feet support 0.956, while the robot was still
           settling out of the scripted stepping, though the held pose itself stands, S, from reset.)
           S  the mean pose stands still on its own: the stepping is motion around a pose that needs none of it.
              Same pointer as (a) S, and the policy is close to a still solution it does not find.
           F  the pose needs feedback: the policy chose a pose it then has to fight. It points to the pose and the
              reward (next step 5 of the note), not to the action's rhythm alone.
           U or R  a held pose that keeps stepping would be the robot bouncing on its own: unexpected; reported as
              found, no reading.
           A difference between the three hold variants is reported as found (for example a fall only without the
           ramp, which would be the switch, not the pose; or S from reset with R or U after settle, which would be a
           pose that stands still but that the robot does not settle into from its own stepping within the window).
       (c) noise off, read on its 0 degree cell:
           S  the stepping is driven by sensor noise reaching the policy: the trained policy turns the noise into
              steps. It points to the noise and robustness settings, which are yours to decide (D32, D37; next
              step 6 of the note).
           R  the noise drives part of it.
           U  the stepping is not driven by the evaluation noise; the policy makes it on its own.
           F  unexpected (the policy stood on every certificate episode with the noise on): reported as found.
           Its six-heading figures are reported beside it, as a report only: "N/40 seeds clean at every heading"
           under another task digest is not a pass of anything.
       (d) descriptive only, no class: which joints carry most of the 15-25 Hz power, whether the rhythm sits on the
           front or the hind legs, and whether that matches the feet that touch down most.

  3.3  Two seeds. A reading about the cause is given only where the two checkpoints fall in the same class. Where they
       differ, the reading is "differs between the seeds", with both classes shown, and no cause is named from it.

  3.4  What the readings lead to: proposals for you, nothing more. They feed the choice between next steps 4 (config
       pilots), 5 (code on main) and 6 (noise, delay or plant settings) of the note, and your revision of the bars
       (D40), which this diagnostic does not touch. Nothing here changes a run, a setting or a bar.

  3.5  What this diagnostic cannot show:
       - The probes are rolled at heading 0 only (the noise-off certificate excepted). The certificate needs all six.
       - 40 episodes a panel: enough to see a class, not to give a bound.
       - A filter adds lag as well as removing content; it cannot separate "needs bandwidth" from "cannot take lag".
       - The held pose is the command's mean passed through the robot's mapping, f(mean), not the mean of the mapped
         commands; the repository documents the gap and when it matters (stance_report.constant_hold_actions).
       - The action figures of a probe describe the command after the probe's change, not the policy's raw output.
       - The noise-off certificate is another task: it shows what the noise does, not what a policy trained without
         it would do.
       - All of it is simulation. Nothing here says how the robot would stand.

  3.6  Any change to a rule of this section after the first probe row is seen is labelled "changed after a result",
       with the reason, and the reading under the rule as written is reported beside it.


## 4. THE STEPS (mine)

  4.1  Before: this sheet FINAL (section 8) and your go. The five tools committed, and the commit recorded with the
       results. The rehearsal of section 8 done on a policy I made here, and the positive control: a scripted 19 Hz
       oscillation in place of a policy, to show the panels register stepping and its removal.

  4.2  Fetch, then check before anything is opened (check V0). Through the Drive tool, into a new empty throwaway
       folder in my working copy's scratch area, the eight files of 1.1 (two checkpoints, two normalisation files, two
       panel CSVs, two report JSONs). For each: its sha256 against the run's artifact_manifest.json (the copies
       checked on 30 Nov 2026; the manifest is sealed by the bundle); for the four model files, also against
       handoff_choice.json's checkpoint_sha256 and normalization_sha256. Any difference: stop, open nothing, tell you.

  4.3  The statue, once: stance_floor_probe.py --zero-action (40 episodes from 3042, heading 0).

  4.4  Each checkpoint, one after the other: stance_diag_run.sh with the repository, the interpreter, a new output
       folder in the scratch area, the checkpoint and its normalisation file (40 episodes). It rolls the local
       certificate, the noise-off certificate, the control, the three filters, the trace, then the three holds (whose
       pose it takes from the local certificate's report), and writes one log per job with its exit status.

  4.5  The checks of section 5, all of them, before any probe row is read.

  4.6  The readings: stance_probe_summary.py for each checkpoint (its table and its classes), stance_trace_spectra.py's
       table, then 3.2 and 3.3 applied.

  4.7  The results go in runs/trike60-main-stance-diag_RESULTS.md: the checks with their outputs, both tables, the
       classes, the readings, the limits of 3.5, every figure with its source and date, marked report only. The
       summaries (each well under 500 KB) are committed beside it; the checkpoints, traces and panel files stay in the
       scratch area and are never committed. Then committed, pushed, and I tell you.


## 5. THE CHECKS, BEFORE ANY PROBE ROW IS READ

  V0  The eight files' sha256 (4.2). A difference stops everything before anything is opened.
  V1  The local certificate reproduces the run's own: stance_probe_compare.py csv on the run's
      stance_heading_panel_selected.csv and the local one, all six headings, 240 rows, 17 per-episode fields.
        - all equal: reproduced.
        - not all equal, but every heading's clean count equal (0/40 in both runs) and the 0 degree medians of
          touchdown rate, all-feet support, window displacement and settle peak force each within 2 % of the run's: "reproduced closely". The probes are then compared with the local control only, and the
          difference is reported with its size. (The run rolled on Colab's machine, with its own versions of the
          libraries; a contact-rich simulation can drift apart from tiny floating-point differences.)
        - otherwise: stop. Nothing is read, and I tell you what differed.
  V2  The tool reproduces the certificate: stance_probe_compare.py probe on the control panel and the local
      certificate's 0 degree rows, 40 rows, 17 fields. Must be all equal (same machine, same code path; it was on the
      rehearsal). Otherwise: stop, the tool is at fault.
  V3  The statue stands clean: at least 38 of its 40 episodes clean (the statue panels read 40/40 on these seeds,
      stance sheet 2.2). Otherwise: stop, the panel set-up is at fault.
  V4  The noise-off run is what it says: its noise-off copy of stance.toml differs from the committed one in exactly
      the one line (the runner refuses otherwise); its report head names gate sha256:182fd039... (unchanged) and a task
      digest other than sha256:1c41ef61...
  V5  Every job ended: exit 0, or exit 1 for a certificate whose report ends in GATE: FAIL (the tool's exit code for a
      FAIL); any other exit, or a Python error, stops the readings of that job and I report it.


## 6. WHAT YOU DO

  Only this: say go, once the sheet is FINAL. (Separately, still open from the runs: the last lines of section 6 from
  both Colab tabs, the third place of each verdict, stance sheet 2.1.)


## 7. WHAT IT COSTS

  About 40-50 min of my working copy's time; no Colab compute units; nothing bought, nothing on your Drive changed.


## 8. CHECKS OF THIS SHEET (filled in before FINAL)

  - The rehearsal (1 Dec 2026, 01:05-01:25 UTC): sections 4.3-4.6 on a policy I made here (a PPO of the stance's own
    settings, trained 4,096 steps with the repository's training code), 40 episodes, in the container of 1.3:
      - stance_diag_run.sh: every job exit 0 (the stand-in passes the certificate, so exit 0 there), 16 min 44 s;
        the statue panel 2 min.
      - V2: "17 fields, 40 rows: all equal" (the control panel against the local certificate's 0 degree rows).
      - V3: the statue 40/40 clean.
      - V4: the noise-off copy differs from stance.toml in line 35 only ("observation_noise_eval = true" to
        "false"); its report head names task sha256:35ba9ec4... and gate sha256:182fd039...; its rows differ from the
        certificate's (1440 of 4080 values), so the setting took effect.
      - The summary table: every panel S, 40/40 clean, median touchdown rate 0, support 1.000 (the barely trained
        policy stands like the statue); the noise-off certificate 40/40 seeds clean. This checks the plumbing, not
        whether the probes can see stepping: the positive control does that (below).
  - The positive control (1 Dec 2026, 01:27-01:33 UTC): stance_floor_probe.py --scripted-oscillation 19 0.17 (the
    statue's command plus a 19 Hz sine of amplitude 0.17 on every joint, rms 0.12, each joint with its own fixed
    phase), 40 episodes from 3042 at 0 degrees, with each probe change:
        panel                      class  full  clean  touchdown/s  support  displacement m  settle peak BW
        control (the shake)          -     40     0       6.18      0.514     0.0933          2.81
        filter 25 Hz                 R     40     0       0.999     0.921     0.101           2.36
        filter 2.5 Hz                S     40     0       0          1.000     0.000652        1.41
        filter 1.0 Hz                S     40     2       0          1.000     0.00112         1.24
        hold after settle            S     40     0       0.0256     0.999     0.000858        2.81
        hold after settle, ramped    R     40     0       0.0384     0.956     0.00202         2.81
        hold from reset              S     40    40       0          1.000     0.000105        1.01
    (classes worked out by hand with 3.1's rules; the hold's pose is the shake's own mean, about zero.) The panels
    register the stepping and its removal: a filter below the shake's frequency, or the mean pose held, stops it,
    and the mild 25 Hz cut reduces it. The shake alone, open loop, gives a failure much like the two runs' (6.2
    touchdowns a foot a second, support 0.51, 93 mm, 2.8 body weights against the runs' 5.8-7.6, 0.32-0.52, 50-66 mm
    and 2.6-3.0): a rehearsal observation, not a result about the checkpoints. Question (c) has no positive control
    here (the noise-off run needs a policy that reads its sensors); V4 checks that its setting takes effect.
  - The independent checks of this sheet and its tools: (to be filled).
