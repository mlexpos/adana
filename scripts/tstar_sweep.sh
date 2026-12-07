#!/bin/bash
# =============================================================================
# tstar_sweep.sh - hand-scheduled momentum ratio r(t) = min(1, (t*/t)^0.75), sweep of t*/T
# =============================================================================
# One array task = one t*/T at one (optimizer, size, batch), on 1 H100, Chinchilla horizon T (tokens = 20 N, so T ~ 1/B).
#   task 0..3   t*/T = 0.1, 0.3, 0.5, 0.7,   kappa = 0.75 (KAPPA to change)
#   TSTARS="a b c" overrides the list (one array task per entry). Entries are t*/T fractions, or
#     meas : the measured ratio (adana-slq: SLQ rule, global allocation, k' = 0; hybrid-v1: its unchanged preset)
#     r0   : no long momentum (r = 0: --slq_rsched_tstar 1 --slq_cap 0)
# The ratio is the schedule on every tensor: no SLQ refresh, no noise fraction mu (k' = 0), no split-half signal estimate,
# so the gamma0 rule of hybrid-v1 never acts (gamma0 stays L/64).
#
# Learning rates, scaled from batch 512 by sqrt(B/512):
#   adana-slq : lr = ADana's batch-512 rule / 8 (best of x1/16, x1/8, x1/4 in ratio-sweep-b512 at 6-10 heads) x sqrt(B/512)
#   hybrid-v1 : L  = AdamW's batch-512 rule (x2 at <= 8 heads, as HYBRID.md) x sqrt(B/512); gamma0 = L/64, AdamW part at L
# Micro-batch 32 sequences, acc_steps = B/32.
#
# Submit from the repo root on a LOGIN node, one array per (OPT, HEADS, B):
#   sbatch --account=rrg-epaq --array=0-3 --time=2:30:00 --job-name=ts-slq-h10-B512 \
#          --export=ALL,OPT=adana-slq,HEADS=10,B=512 scripts/tstar_sweep.sh
# =============================================================================
#SBATCH --job-name=tstar_sweep
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-gpu=16
#SBATCH --mem=120G
#SBATCH --output=logs/tstar_sweep/%x-%A_%a.out
#SBATCH --error=logs/tstar_sweep/%x-%A_%a.err

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
: "${HEADS:?set HEADS}"; : "${OPT:?set OPT (adana-slq | hybrid-v1)}"; : "${B:?set B (global batch in sequences)}"
KAPPA="${KAPPA:-0.75}"
read -r -a TSTARS <<< "${TSTARS:-0.1 0.3 0.5 0.7}"
TS="${TSTARS[$SLURM_ARRAY_TASK_ID]}"
MICRO=32; ACC=$((B / MICRO))
GROUP="${GROUP:-tstar-k${KAPPA}-b${B}}"
SHORT=$([ "$OPT" = hybrid-v1 ] && echo hy || echo slq)
case "$TS" in
    meas) NAME="ts-${SHORT}-h${HEADS}-B${B}-meas"
          if [ "$OPT" = hybrid-v1 ]; then ARM_FLAGS=()
          else ARM_FLAGS=(--slq_alloc global --slq_kprime 0 --slq_chunk 1 --slq_no_cache); fi ;;
    r0)   NAME="ts-${SHORT}-h${HEADS}-B${B}-r0"
          ARM_FLAGS=(--slq_rsched_tstar 1.0 --slq_rsched_kappa 1.0 --slq_cap 0 --slq_kprime 0) ;;
    *)    NAME="ts-${SHORT}-h${HEADS}-B${B}-t${TS}-k${KAPPA}"
          ARM_FLAGS=(--slq_rsched_tstar "$TS" --slq_rsched_kappa "$KAPPA" --slq_kprime 0) ;;
esac

source scripts/config.sh >/dev/null
LR=$(python3 -c "
import importlib.util, math
spec = importlib.util.spec_from_file_location('scaling', 'src/config/scaling.py'); mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
P = mod.compute_dimensions('enoki', $HEADS)['non_emb_params']
if '$OPT' == 'hybrid-v1':
    base = mod.compute_lr('enoki', 'adamw', P, kappa=0.85, batch_size=512) * (2 if $HEADS <= 8 else 1)
else:
    base = mod.compute_lr('enoki', 'adana', P, kappa=0.85, batch_size=512) / 8
print(base * math.sqrt($B / 512))")
echo "[tstar_sweep] opt=$OPT heads=$HEADS B=$B ($MICRO x $ACC) t*/T=$TS kappa=$KAPPA lr=$LR name=$NAME flags=${ARM_FLAGS[*]}"

# wandb through the compute-node proxy; fall back to offline (sync later from a login node) if unreachable
module load httpproxy 2>/dev/null || true
WANDB_FLAG=()
if ! curl -s -m 15 -o /dev/null https://api.wandb.ai/healthz; then
    echo "[tstar_sweep] api.wandb.ai unreachable through httpproxy -> wandb offline"
    WANDB_FLAG=(--wandb_offline)
fi

bash scripts/launch.sh --arch enoki --opt "$OPT" --heads "$HEADS" \
    --batch_size "$MICRO" --acc_steps "$ACC" --wandb_group "$GROUP" --lr "$LR" "${WANDB_FLAG[@]}" \
    "${ARM_FLAGS[@]}" --run_prefix "$NAME"
