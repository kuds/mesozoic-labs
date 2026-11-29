<!-- Step sheet for the run on the robot's own sensors (decision D46; reading fixed in rl/analysis/PREREG_OWNSENSORS.md).
The delay and contact check on the policies already trained (D45) was its part 2 until 28 Nov 2026; it is no longer
an owner step (section 6). Built from the foreleg comparison's sheet (runs/trike60-d22_STEPS.md) and the steering
dev runs' FINAL sheet (runs/trike60-steer1-dev_STEPS.md). The notebook and train.py are the same; ENV_PRESET and
RUN_ID differ from the four 128 mm runs. The code the notebook runs is commit <COMMIT>; this file only fills in the
sheet.

PLACEHOLDERS FOR THE LEAD, all to be filled before this sheet is marked FINAL:
  - <COMMIT>: the 40 hex characters of the commit that holds rl/trike_env.py's obs_foot_loads,
    rl/configs/run3_terrain_ownsensors.json and the notebook's new preset (sections 1, 2.1, 2.4, 2.6 a). It
    should also hold demo_course.py's room setting (--room-c, the D48 batch), which the pre-registration's 35 C
    measure needs, and rl/analysis/hardware_readings.py, which its addendum of 28 Nov 2026 reads the run with.
Remove this paragraph and the DRAFT line below when the sheet is FINAL. -->

# Triceratops 60 cm: one run on the robot's own sensors on Colab. The steps.

*** DRAFT SHEET, NOT FOR USE YET: the commit below is a placeholder. I tell you when it is final. ***

Everything here is a simulation on Google's computers. Nothing touches the robot.

Three rules for the whole sheet (as before):
  - If a line on screen differs from the line written here, stop and tell me. Send me the line (a screenshot is fine).
  - Never change REPO_REF, RUN_ID, MODEL, TOTAL_STEPS, N_ENVS, SEED or ENV_PRESET of a run because an error message
    seems to suggest it. Never delete anything on your Drive. I tell you when something changes.
  - A run keeps its settings; a run is never extended.


## 1. WHAT RUNS

    The purpose:  train the 128 mm model (D25) exactly as its four runs in the foreleg comparison were trained
                  (rough ground, pushes, slippery floors, the drift cost), but reading only what the robot's own
                  sensors will give. The policy no longer reads its foot loads, its ankle angles or the simulator's
                  true body speed (D46): 57 inputs instead of 68. One run, seed 0. How it is read is fixed before
                  it starts (rl/analysis/PREREG_OWNSENSORS.md). Nothing is judged, and one seed is not a result on
                  its own: I read it, then put the next step to you.
    The code:     one fixed commit of the repository,
                    <COMMIT>
                  This is REPO_REF below.
    The machine:  Runtime type "CPU" with "High-RAM" on. No GPU.
    The length:   TOTAL_STEPS = 10000000. The four 128 mm runs took 4.51-5.13 hours (542-617 steps per second; the
                  speed depends on the machine Colab gives), plus a few minutes for installs and the final test.
                  Expect the same: fewer inputs make no difference to the simulation.
    Drive:        My Drive / mesozoic-labs / triceratops60 / trike60-ownsensors-s0 ; about 90 MB.

    The run:

      RUN_ID                     MODEL                               SEED   ENV_PRESET
      trike60-ownsensors-s0      trike60_C_closed_capsule_fore128    0      run3_terrain_ownsensors

    And: TOTAL_STEPS 10000000, N_ENVS 8, EVAL_EPISODES 5, USE_GOOGLE_DRIVE ticked, AUTO_DISCONNECT ticked.


## 2. THE STEPS

  2.1  Open this address:
         https://colab.research.google.com/github/kuds/mesozoic-labs/blob/<COMMIT>/hardware/triceratops_build/rl/trike60_training.ipynb
       Expect a notebook titled "Mesozoic Labs: Triceratops 60 cm, walking-policy training (simulation only)".
       Its first text names COLAB_STEPS.md and a 2 M-step pipeline test: that is from the first run; follow this
       sheet instead.

  2.2  Menu File > Save a copy in Drive. Name the copy "trike60 trike60-ownsensors-s0". Work in that copy, and use
       the same copy if this run ever needs a restart.

  2.3  Menu Runtime > Change runtime type. Choose CPU. Switch High-RAM on. Save.

  2.4  In the first grey box ("1. PARAMETERS") set exactly:
         REPO_REF           <COMMIT>
         RUN_ID             trike60-ownsensors-s0
         MODEL              trike60_C_closed_capsule_fore128
         TOTAL_STEPS        10000000
         N_ENVS             8
         SEED               0
         ENV_PRESET         run3_terrain_ownsensors     (new in the menu, below the steer1 presets)
         EVAL_EPISODES      5
         USE_GOOGLE_DRIVE   ticked
         AUTO_DISCONNECT    ticked
       The box refuses this preset with any other MODEL ("The run3_terrain_ownsensors preset trains the 128 mm
       build model ... Nothing was run."): then set MODEL as above and run again.

  2.5  Menu Runtime > Run all. Allow Google Drive when box 4 asks.

  2.6  Check these lines as they appear:
       (a) Under box 2:
             Repository commit: <COMMIT> (matches REPO_REF: yes; checkout clean: yes)            (seen in run 3)
       (b) Under box 3:
             Packages: mujoco 3.10.0, numpy 2.5.5, gymnasium 1.4.0, stable-baselines3 2.9.2, torch 2.15.0+cpu, cloudpickle 3.1.2
             All pins hold: yes                                                                  (seen in run 3)
       (c) Under box 4:
             Run folder: /content/drive/MyDrive/mesozoic-labs/triceratops60/trike60-ownsensors-s0 (new run)
       (d) Under box 5:
             Running: train.py --out /content/drive/MyDrive/mesozoic-labs/triceratops60/trike60-ownsensors-s0 --total-steps 10000000 --n-envs 8 --seed 0 --model trike60_C_closed_capsule_fore128 --resume --exit-with-parent <pid> --env-config /content/mesozoic-labs/hardware/triceratops_build/rl/configs/run3_terrain_ownsensors.json
             Machine: <V> vCPUs; 8 envs; Python 3.<x>.<y>; torch 2.15.0+cpu                    (seen in run 3: 8 vCPUs)
             Starting a new run in /content/drive/MyDrive/mesozoic-labs/triceratops60/trike60-ownsensors-s0 (0 of 10000000 steps).
           Check that --model and --env-config show the values above.
       (e) Every 100,000 steps a progress line, and every 250,000 steps a "Saved checkpoint pair" line and two
           "eval at ..." lines, as in the earlier runs. Nothing to judge in them.

  2.7  THE END. Box 5 ends with
             Session completed: 10002432 steps (target 10000000); <R> env steps/s over <T> s; last pair trike60_10002432_steps.zip
       Box 6 then tests the final policy (about 2 minutes) and writes eval/eval_10002432.json; box 7 prints
             Run trike60-ownsensors-s0 is finished; its files are in /content/drive/MyDrive/mesozoic-labs/triceratops60/trike60-ownsensors-s0.
       and the runtime lets go by itself. After a restart (2.8) the number is another one from 10000000 to
       10008184 (a resumed session counts on from its save), and the eval file is named after it: that is expected.

  2.8  If Colab stops the run by itself, or the machine goes away: in the same copy, Edit > Clear all outputs, then
       Runtime > Run all with every value unchanged, and allow Drive. It resumes from the newest save that reached
       Drive ("Resuming ... from trike60_<n>_steps.zip"; "WARNING: skipping checkpoint ..." lines before it are fine).
       Tell me it happened. (A resume on Colab has still not been tested, so I want to know.)

  2.9  WHAT TO SEND ME: just tell me when it has started and when it has finished. I read the run's folder on your
       Drive myself (run_record.json, the final checkpoint pair, eval/). Only if something differed from this sheet,
       or the run stopped, send me the lines.

  2.10 NOTHING EXTRA FOR THE HARDWARE READINGS. The three hardware readings (heat in a 35 C room, every drive's
       speed, how close the legs come to each other) use the same final pair. I read it from your Drive copy, as
       in 2.9. There is no extra step, no extra file and nothing to send.


## 3. MESSAGES THAT MEAN: STOP AND TELL ME

    As in run 3's sheet (runs/trike60-run3-s1_STEPS.md, section 5): any "REFUSED: ...", "CRASHED: ...", "RuntimeError:
    ...", a "NO" in the commit line, "Pins do not hold", or anything else in red except pip's dependency warnings.
    Do not change any value, do not delete anything. Send me the line.


## 4. WHERE THE RESULTS ARE

    My Drive / mesozoic-labs / triceratops60 / trike60-ownsensors-s0 / : run_record.json, checkpoints/,
    eval_during_training.jsonl, train_health.jsonl, monitor/, eval/eval_10002432.json (or eval_<n>.json after a
    restart).


## 5. WHAT I DO WITH IT (not for you to do)

    - The final pair and run_record.json copied into a folder of their own; each tool's output is checked against
      that pair's sha256 where the tool records one (gait report, sweep, foot loads), and against its file name
      otherwise (demo_course.py).
    - First the record: one session (or its resumes) at <COMMIT> with a clean tree, seed 0, the fore128 model, and
      the env config of configs/run3_terrain_ownsensors.json over the defaults (57 inputs). Anything else is told to
      you before anything is read.
    - The measures of rl/analysis/PREREG_OWNSENSORS.md, with the tools at <COMMIT>: the gait report, the
      robustness sweep, the demo course in a 35 C room (D48) and at 25 C, and the foot loads. Each is read against
      the four 128 mm runs' stored results, line by line.
    - The reading, fixed before the run: no sign of a cost, a sign of a cost, or inconclusive. Each comes with the
      next step to put to you: a second seed in every case; if there is a sign of a cost, also a run with only the
      foot loads given back, which is the one that bears on buying foot load cells (D46). Nothing is ordered.
    - The three hardware readings of the pre-registration's addendum of 28 Nov 2026, with
      rl/analysis/hardware_readings.py on the same final pair: heat in a 35 C room on two demo courses, every drive's
      speed against 83 rpm (99th percentile) and 91.3 rpm (peak), and the legs' clearance to each other. They are
      reported beside the reading, not part of it.


## 6. THE DELAY AND CONTACT CHECK ON THE POLICIES ALREADY TRAINED: NOTHING FOR YOU

    This check is no longer on your sheet. It tests the seven policies you already trained (the four 128 mm runs,
    run 3's two and run 2b) at servo delays of 16-20 ms and with the stiffer contact setting (D45). I have copies of
    those seven policies, checked against their recorded fingerprints (DECISION_LOG.md, F29). They are in my working
    storage, which is not kept for good; if they are lost, I read them again from your Drive myself, as in 2.9. The
    check needs two options that the robustness sweep does not have yet. I add them, have them checked, and run it
    here, separately from this run. Nothing for you to do, and nothing on your Drive changes.
