#!/usr/bin/env bash
# The stance diagnostic's rollouts for one checkpoint (runs/trike60-main-stance-diag_STEPS.md, section 4): report
# only, nothing is certified.
#
# Usage: stance_diag_run.sh REPO PYTHON OUT_DIR MODEL.zip VECNORM.pkl [EPISODES]
#   REPO     the repository: a throwaway clone of the build branch at the tools' commit (sheet 4.3), never the working
#            copy that commits; its environments/ and configs/ must equal main 3b6b4576 (checked here and by the probe)
#   PYTHON   the interpreter with the repository's dependencies (mujoco 3.10.0, stable-baselines3, torch)
#   OUT_DIR  a new or empty directory outside every run folder; everything is written under it
#   EPISODES 40 for the diagnostic (the default); fewer only for a rehearsal
# Runs four processes at a time (one per CPU), each with one thread. Writes, under OUT_DIR:
#   certificate/  stance_gate_report.py on the checkpoint as the run judged it (the local re-roll; check V1)
#   noise_off/    the same with observation_noise_eval = false (another task digest; never a verdict)
#   control.json, filter_25hz.json, filter_2p5hz.json, filter_1hz.json,
#   hold_after_settle.json, hold_after_settle_ramped.json, hold_from_reset.json  (stance_floor_probe.py)
#   trace/        episode_trace_report.py on seeds 3042-3045 at 0 degrees, and trace/spectra.json
#   logs/         one log per job; logs/jobs.txt each job's start, end and exit status; the committed stance.toml,
#                 stance_noise_off.toml's one-line diff; tools_commit.txt, the commit of the tools that ran
# The statue panel is rolled once for both checkpoints, by the sheet's step 4.4, not here.
set -euo pipefail

REPO=$1 PY=$2 OUT=$3 MODEL=$4 VECNORM=$5 EPISODES=${6:-40}
COMMIT=3b6b4576be686c7dff047a21f0d1399eabed550f
HERE=$(cd "$(dirname "$0")" && pwd -P)  # resolved, as REPO is below
PROBE="$HERE/stance_floor_probe.py"
SPECTRA="$HERE/stance_trace_spectra.py"
GATE="$REPO/environments/shared/scripts/stance_gate_report.py"
TRACE="$REPO/environments/shared/scripts/episode_trace_report.py"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1

# The tools must be REPO's own (this script inside the clone), so the code that runs is the clone's.
case "$HERE/" in "$(realpath "$REPO")"/*) ;; *) echo "refusing: the tools in $HERE are not $REPO's"; exit 2;; esac
git -C "$REPO" update-index -q --refresh > /dev/null || true  # the clone's own index: a touched file is no difference
git -C "$REPO" -c diff.autoRefreshIndex=false diff --quiet "$COMMIT" -- environments configs \
  || { echo "refusing: $REPO differs from $COMMIT"; exit 2; }
[ -z "$(git -C "$REPO" ls-files --others -- environments configs | grep -v '__pycache__/')" ] \
  || { echo "refusing: untracked files under $REPO/environments or configs"; exit 2; }
# The tools that run must be the committed ones: no change against HEAD, no untracked file beside them.
git -C "$HERE" -c diff.autoRefreshIndex=false diff --quiet HEAD -- . \
  || { echo "refusing: the tools in $HERE differ from their commit"; exit 2; }
[ -z "$(git -C "$HERE" ls-files --others -- . | grep -v '__pycache__/')" ] \
  || { echo "refusing: untracked files beside the tools in $HERE"; exit 2; }
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT")" ]; then echo "refusing: $OUT is not empty"; exit 2; fi
case "$(realpath -m "$OUT")/" in "$(realpath "$REPO")"/*) echo "refusing: $OUT is inside $REPO"; exit 2;; esac
# Never inside a run directory or a checkpoint's stage directory: the repository's own check, before anything is written.
"$PY" -I -B -c 'import sys; sys.path.insert(0, sys.argv[1])
from environments.shared.result_bundle import ResultBundleError, refuse_output_inside_run
try:
    refuse_output_inside_run(sys.argv[2], sys.argv[3:])
except ResultBundleError as exc:
    sys.exit(f"refusing: {exc}")' "$REPO" "$OUT" "$MODEL" "$VECNORM"
mkdir -p "$OUT/logs"
git -C "$HERE" rev-parse HEAD > "$OUT/logs/tools_commit.txt"

# The noise-off stance: the committed file at the judged commit with one line changed, checked to be exactly one.
git -C "$REPO" show "$COMMIT:configs/triceratops_horridus/robot/stance.toml" > "$OUT/logs/stance.toml"
sed 's/^observation_noise_eval = true /observation_noise_eval = false/' "$OUT/logs/stance.toml" > "$OUT/stance_noise_off.toml"
diff "$OUT/logs/stance.toml" "$OUT/stance_noise_off.toml" > "$OUT/logs/stance_noise_off.diff" || true
[ "$(grep -c '^[<>]' "$OUT/logs/stance_noise_off.diff")" = 2 ] || { echo "refusing: the noise-off copy differs in other than one line"; exit 2; }

job() {  # job NAME COMMAND...: run one job, log it, record its exit status (stance_gate_report.py exits 1 on a FAIL)
  local name=$1; shift
  local start; start=$(date -u +%FT%TZ)
  set +e; "$@" > "$OUT/logs/$name.log" 2>&1; local status=$?; set -e
  echo "$name start $start end $(date -u +%FT%TZ) exit $status" >> "$OUT/logs/jobs.txt"
}
export -f job; export OUT

common=(--species triceratops_horridus --embodiment robot --model "$MODEL" --vecnorm "$VECNORM")
probe=("$PY" -I -B "$PROBE" --repo "$REPO" --model "$MODEL" --vecnorm "$VECNORM" --episodes "$EPISODES")

# Phase A: the two certificates, the control, the three filters and the trace, four at a time.
{
  job certificate "$PY" -I -B "$GATE" "${common[@]}" --episodes "$EPISODES" --out-dir "$OUT/certificate" &
  job noise_off "$PY" -I -B "$GATE" "${common[@]}" --episodes "$EPISODES" --config "$OUT/stance_noise_off.toml" --out-dir "$OUT/noise_off" &
  job control "${probe[@]}" --out "$OUT/control.json" &
  job filter_25hz "${probe[@]}" --filter-hz 25 --out "$OUT/filter_25hz.json" &
  wait -n
  job filter_2p5hz "${probe[@]}" --filter-hz 2.5 --out "$OUT/filter_2p5hz.json" &
  wait -n
  job filter_1hz "${probe[@]}" --filter-hz 1.0 --out "$OUT/filter_1hz.json" &
  wait -n
  job trace "$PY" -I -B "$TRACE" "${common[@]}" --seed 3042 --episodes 4 --out-dir "$OUT/trace" &
  wait
}
# Phase B: the three holds of the mean pose the local certificate's 0 degree cell measured.
cert_json="$OUT/certificate/stance_heading_report.json"
[ -s "$cert_json" ] || { echo "no certificate JSON: the holds cannot be rolled"; exit 3; }
{
  job hold_after_settle "${probe[@]}" --hold after_settle --hold-from-report "$cert_json" --out "$OUT/hold_after_settle.json" &
  job hold_after_settle_ramped "${probe[@]}" --hold after_settle_ramped --hold-from-report "$cert_json" --out "$OUT/hold_after_settle_ramped.json" &
  job hold_from_reset "${probe[@]}" --hold from_reset --hold-from-report "$cert_json" --out "$OUT/hold_from_reset.json" &
  job spectra "$PY" -I -B "$SPECTRA" "$OUT/trace" --out "$OUT/trace/spectra.json" &
  wait
}
cat "$OUT/logs/jobs.txt"
