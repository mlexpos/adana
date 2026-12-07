#!/bin/bash
# =============================================================================
# clean_slq_lr.sh - LR sweep of the simplest adana-slq (wandb project clean_adana_slq)
# =============================================================================
# r(t) = min(1, s * 2048 B / N(Delta_t)): one global ratio, s = 1, batch counted in tokens (--slq_teff 2048, no T_eff
# measurement), no cooldown (k' = 0, mu = 1). ADana moments, log-time decaying weight decay (added by launch.sh), cos_inf.
# One array task = one LR multiplier from LRMULTS, applied to the prior
#   rho(P, B) = ADana's batch-512 rule / 8 * sqrt(B / 512)      (the LR of the t* sweep).
# Submit from the repo root on a LOGIN node, one array per (HEADS, B):
#   WANDB_PROJECT=clean_adana_slq HEADS=10 B=128 LRMULTS="0.25 0.5 1 2 4" \
#     sbatch --account=rrg-epaq --array=0-4 --time=2:00:00 --job-name=cs-h10-B128 --export=ALL scripts/clean_slq_lr.sh
# =============================================================================
#SBATCH --job-name=clean_slq
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-gpu=16
#SBATCH --mem=120G
#SBATCH --output=logs/clean_slq/%x-%A_%a.out
#SBATCH --error=logs/clean_slq/%x-%A_%a.err

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
: "${HEADS:?set HEADS}"; : "${B:?set B (global batch in sequences)}"
export WANDB_PROJECT="${WANDB_PROJECT:-clean_adana_slq}"
S="${S:-1}"
read -r -a LRMULTS <<< "${LRMULTS:-0.25 0.5 1 2 4}"
# SLIST="1 0.5 0.25 0.125": one array task per s value at a single LR multiplier (LRMULTS[0]) instead of one task per LR
if [ -n "${SLIST:-}" ]; then read -r -a SL <<< "$SLIST"; S="${SL[$SLURM_ARRAY_TASK_ID]}"; MULT="${LRMULTS[0]}"
else MULT="${LRMULTS[$SLURM_ARRAY_TASK_ID]}"; fi
MICRO=$(( B < 32 ? B : 32 )); ACC=$((B / MICRO))
# Phase 2 (optional, unset = Phase 1 behaviour):
#   TOKMULT=k   train on k x Chinchilla tokens (T = int(k * 20 N / (2048 B)), passed as --iterations); k may be "1/3"
#   LRBASE=fit  prior = gamma128(P) * sqrt(B/128) * k^(-1/3), gamma128(P) = 1527 P^-1.009 (Phase-1 fit at B = 128)
#   LRBASE=fitk1 prior = 669.4 P^-0.962 (B/128)^1.170 (k = 1 only): joint s = 1 fit over B = 16-256, top-3 LRs per cell weighted
#               1, 1/2, 1/4 (reports/results_paper/lrfit_k1_top3.json). Run names get "-fitk1" so they never clash with the grids.
TOKMULT="${TOKMULT:-1}"; LRBASE="${LRBASE:-prior}"
KTAG=$(python3 -c "from fractions import Fraction as F; k=float(F('$TOKMULT')); print('' if k==1 else 'tok%g' % round(k, 3))")
if [ -n "$KTAG" ]; then GROUP="${GROUP:-tok-b${B}-k$(python3 -c "from fractions import Fraction as F; print('%g' % round(float(F('$TOKMULT')), 3))")}"; else GROUP="${GROUP:-lr-b${B}}"; fi
NAME="cs-h${HEADS}-B${B}${KTAG:+-$KTAG}-lrx${MULT}"; [ "$LRBASE" = fitk1 ] && NAME="${NAME}-fitk1"; [ "$S" != "1" ] && NAME="${NAME}-s${S}"
EXTRA=()
if [ -n "${ITERS:-}" ]; then EXTRA=(--iterations "$ITERS"); NAME="smoke-${NAME}"
elif [ -n "$KTAG" ]; then
    TK=$(python3 -c "
import importlib.util; from fractions import Fraction as F
spec = importlib.util.spec_from_file_location('scaling', 'src/config/scaling.py'); mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
print(int(float(F('$TOKMULT')) * 20 * mod.compute_dimensions('enoki', $HEADS)['total_params'] / (2048 * $B)))")
    EXTRA=(--iterations "$TK")
fi

source scripts/config.sh >/dev/null
LR=$(python3 -c "
import importlib.util, math
spec = importlib.util.spec_from_file_location('scaling', 'src/config/scaling.py'); mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
P = mod.compute_dimensions('enoki', $HEADS)['non_emb_params']
from fractions import Fraction as F
k = float(F('$TOKMULT'))
if '$LRBASE' == 'fitk1': base = 669.4 * P ** -0.962 * ($B / 128) ** 1.170
elif '$LRBASE' == 'fit': base = 1527.0 * P ** -1.009 * math.sqrt($B / 128) * k ** (-1 / 3)
else: base = mod.compute_lr('enoki', 'adana', P, kappa=0.85, batch_size=512) / 8 * math.sqrt($B / 512)
print($MULT * base)")
echo "[clean_slq] heads=$HEADS B=$B ($MICRO x $ACC) tokmult=$TOKMULT ${EXTRA[*]} lrbase=$LRBASE lr=$LR (x$MULT) s=$S project=$WANDB_PROJECT group=$GROUP name=$NAME"

module load httpproxy 2>/dev/null || true
WANDB_FLAG=()
if ! curl -s -m 15 -o /dev/null https://api.wandb.ai/healthz; then
    echo "[clean_slq] api.wandb.ai unreachable through httpproxy -> wandb offline"
    WANDB_FLAG=(--wandb_offline)
fi

bash scripts/launch.sh --arch enoki --opt adana-slq --heads "$HEADS" \
    --batch_size "$MICRO" --acc_steps "$ACC" --wandb_group "$GROUP" --lr "$LR" "${WANDB_FLAG[@]}" "${EXTRA[@]}" \
    --slq_alloc global --slq_s "$S" --slq_teff 2048 --slq_kprime 0 --slq_cap 1 --slq_chunk 1 --slq_no_cache --slq_aitken_strict \
    --run_prefix "$NAME"
