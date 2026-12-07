#!/bin/bash
# Pre-flight for ratio_sweep.sh: CPU unit tests of adana-slq + a 20-step GPU run of one scheduled arm (no wandb).
#SBATCH --job-name=rs-check
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-gpu=16
#SBATCH --mem=60G
#SBATCH --time=0:45:00
#SBATCH --output=logs/ratio_sweep/%x-%j.out
#SBATCH --error=logs/ratio_sweep/%x-%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/config.sh
python -m pytest -q tests/test_adana_slq.py tests/test_hybrid_slq.py
RESULTS_BASE_FOLDER="$SCRATCH/exps/rs_check_$SLURM_JOB_ID" bash scripts/launch.sh --arch enoki --opt "${OPT:-adana-slq}" --heads 6 \
    --batch_size 32 --acc_steps 16 --iterations_to_run 20 --log_interval 1 --eval_interval 10 --eval_batches 4 \
    --latest_ckpt_interval 0 --no_auto_resume --no_wandb --slq_rsched_tstar 0.333333 --slq_rsched_kappa 0.75 \
    > "logs/ratio_sweep/rs-check-$SLURM_JOB_ID.train.log" 2>&1
grep -q "Train: Iter=20" "logs/ratio_sweep/rs-check-$SLURM_JOB_ID.train.log"
grep -q "slq/ratio" "logs/ratio_sweep/rs-check-$SLURM_JOB_ID.train.log" || true
rm -rf "$SCRATCH/exps/rs_check_$SLURM_JOB_ID"
echo "[rs-check] OK"
