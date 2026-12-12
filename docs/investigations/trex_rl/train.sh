#!/usr/bin/env bash
# Short diagnostic jobs only. From the checkout root, give a NEW directory outside any run.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
runs=${1:?Usage: bash docs/investigations/trex_rl/train.sh NEW_DIRECTORY}
mkdir -- "$runs"
runs=$(realpath "$runs")
review=docs/investigations/trex_rl
run_stage() {
    local name=$1 stage=$2 steps=$3 algorithm=$4 seed=$5 frequency=$6
    shift 6
    python -m environments.shared.train --species tyrannosaurus_rex --embodiment anatomical train \
        --verbose 0 --post-eval-episodes 0 --n-envs 1 --save-freq 8192 \
        --stage "$stage" --timesteps "$steps" --algorithm "$algorithm" --seed "$seed" \
        --eval-freq "$frequency" --output-dir "$runs/$name" "$@" 2>&1 | tee "$runs/$name.log"
}

run_stage hold hold 16384 ppo 42 16384
run_stage hold_sac hold 12288 sac 42 100000
run_stage locomote_sac locomote 10240 sac 42 100000 \
    --load "$runs/hold_sac/models/stage1_final.zip" --load-mode initialize_next_stage
parent=(--load "$runs/hold/models/stage1_final.zip" --load-mode initialize_next_stage)
run_stage recover_ppo recover 4096 ppo 42 100000 "${parent[@]}"
for seed in 42 44; do
    run_stage "stock_$seed" locomote 8192 ppo "$seed" 100000 "${parent[@]}"
    run_stage "trial_$seed" locomote 8192 ppo "$seed" 100000 "${parent[@]}" \
        --override locomote.env.tracking_progress_fraction=0.25
done

python "$review/compare.py" "$runs"/{locomote_sac,stock_42,stock_44,trial_42,trial_44} > "$runs/learned.csv"
python "$review/compare.py" --ramp-start "$runs"/{locomote_sac,stock_42,stock_44,trial_42,trial_44} > "$runs/ramp.csv"
python -m environments.shared.harnesses.recovery_offdist_panel --schedule on --safe-set provisional \
    --controller statue --out "$runs/recover.json"
python -m environments.shared.harnesses.recovery_offdist_panel --schedule on --safe-set provisional \
    --controller policy --inference sb3 --policy-zip "$runs/recover_ppo/models/recover_final.zip" \
    --vecnorm "$runs/recover_ppo/models/recover_final_vecnorm.pkl" --out "$runs/recover_policy.json"
python "$review/inventory.py" "$runs" > "$runs/checkpoints.json"
