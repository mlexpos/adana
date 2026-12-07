#!/bin/bash
# =============================================================================
# adamw_baseline.sh - AdamW reference sweep, constant weight decay (the danastar `adamw` baseline), wandb project clean_adana_slq
# =============================================================================
# AdamW beta = (0.9, 0.999), clip 0.5, cos_inf (warmup T/50, cosine to 0.1), Chinchilla tokens, seed 0.
# Constant weight decay: launch.sh's adamw branch sets weight_decay = omega / (LR * T), omega = 4 (per-step shrink sigma(t) 4/T).
# One array task = one LR multiplier from LRMULTS applied to the sqrt(B) anchor:
#   B < 512 : 12.8 (1.67e4 + P)^-0.515 * sqrt(B / 32)     (danastar B-32 AdamW fit)
#   B >= 512: 16.7 (1.58e7 + P)^-0.464 * sqrt(B / 512)    (danastar B-512 AdamW fit)
# Submit from the repo root on a LOGIN node, one array per (HEADS, B):
#   HEADS=10 B=128 LRMULTS="0.25 0.5 1 2 4" sbatch --account=rrg-epaq --array=0-4 --time=3:00:00 \
#       --job-name=aw-h10-B128 --export=ALL scripts/adamw_baseline.sh
# Plan: reports/plan_clean_adana_slq.md section 10.
# =============================================================================
#SBATCH --job-name=adamw_base
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-gpu=16
#SBATCH --mem=120G
#SBATCH --output=logs/adamw/%x-%A_%a.out
#SBATCH --error=logs/adamw/%x-%A_%a.err

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
: "${HEADS:?set HEADS}"; : "${B:?set B (global batch in sequences)}"
export WANDB_PROJECT="${WANDB_PROJECT:-clean_adana_slq}"
read -r -a LRMULTS <<< "${LRMULTS:-0.25 0.5 1 2 4}"
MULT="${LRMULTS[$SLURM_ARRAY_TASK_ID]}"
MICRO=$(( B < 32 ? B : 32 )); ACC=$((B / MICRO))
GROUP="${GROUP:-adamw-cwd-b${B}}"
NAME="aw-h${HEADS}-B${B}-lrx${MULT}"
EXTRA=()
if [ -n "${ITERS:-}" ]; then EXTRA=(--iterations "$ITERS"); NAME="smoke-${NAME}"; fi

source scripts/config.sh >/dev/null
LR=$(python3 -c "
import importlib.util, math
spec = importlib.util.spec_from_file_location('scaling', 'src/config/scaling.py'); mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
P = mod.compute_dimensions('enoki', $HEADS)['non_emb_params']
base = 12.8 * (1.67e4 + P) ** -0.515 * math.sqrt($B / 32) if $B < 512 else 16.7 * (1.58e7 + P) ** -0.464 * math.sqrt($B / 512)
print($MULT * base)")
echo "[adamw_base] heads=$HEADS B=$B ($MICRO x $ACC) ${EXTRA[*]} lr=$LR (x$MULT) project=$WANDB_PROJECT group=$GROUP name=$NAME"

module load httpproxy 2>/dev/null || true
WANDB_FLAG=()
if ! curl -s -m 15 -o /dev/null https://api.wandb.ai/healthz; then
    echo "[adamw_base] api.wandb.ai unreachable through httpproxy -> wandb offline"
    WANDB_FLAG=(--wandb_offline)
fi

bash scripts/launch.sh --arch enoki --opt adamw --heads "$HEADS" \
    --batch_size "$MICRO" --acc_steps "$ACC" --wandb_group "$GROUP" --lr "$LR" "${WANDB_FLAG[@]}" "${EXTRA[@]}" \
    --run_prefix "$NAME"
