#!/bin/bash
# =============================================================================
# ratio_sweep.sh - adana-slq vs a hand schedule for r(t) = gamma_3/gamma_2
# =============================================================================
# One array task = one arm at one model size, on 1 H100, batch 512 (32 x 16), Chinchilla horizon T,
# ADana's LR (the adana-slq rule) for every arm.
#   arm 0       slq          measured ratio (SLQ rule, global allocation, k' = 0: no momentum cooldown)
#   arms 1-3    t1/3-k{1,.75,.5}   r(t) = min(1, (t*/t)^kappa), t* = T/3
#   arms 4-6    t2/3-k{1,.75,.5}   same, t* = 2T/3
#   arm 7       r1           r = 1 throughout (t* = T)
#
# Submit from the repo root on a LOGIN node (one array per size):
#   mkdir -p logs/ratio_sweep
#   sbatch --account=rrg-epaq --array=0-7 --time=1:30:00 --job-name=rs-h6 --export=ALL,HEADS=6 scripts/ratio_sweep.sh
#   (add LR_MULT=0.125 to --export to scale ADana's LR; the run name gets -lrx0.125)
#   (add OPT=hybrid-v1 to run the same arms on the hybrid; run names rs-hy-h<H>-<arm>-lrx<mult>)
# =============================================================================
#SBATCH --job-name=ratio_sweep
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-gpu=16
#SBATCH --mem=120G
#SBATCH --output=logs/ratio_sweep/%x-%A_%a.out
#SBATCH --error=logs/ratio_sweep/%x-%A_%a.err

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
: "${HEADS:?set HEADS (6, 8, 10 or 12)}"
GROUP="${GROUP:-ratio-sweep-b512}"
OPT="${OPT:-adana-slq}"                     # adana-slq | hybrid-v1
LR_MULT="${LR_MULT:-1}"                     # adana-slq: LR = LR_MULT x ADana's batch-512 formula (the adana-slq rule)
                                            # hybrid-v1: L = LR_MULT x the preset's L (AdamW batch-512 formula, x2 at <= 8 heads,
                                            #            as in HYBRID.md); gamma0 = L / 64

ARMS=(slq t1/3-k1 t1/3-k0.75 t1/3-k0.5 t2/3-k1 t2/3-k0.75 t2/3-k0.5 r1)
ARM="${ARMS[$SLURM_ARRAY_TASK_ID]}"
case "$ARM" in
    slq)    if [ "$OPT" = hybrid-v1 ]; then ARM_FLAGS=()           # the hybrid-v1 preset unchanged (its measured ratio)
            else ARM_FLAGS=(--slq_alloc global --slq_kprime 0 --slq_chunk 1 --slq_no_cache); fi ;;
    t1/3-*) ARM_FLAGS=(--slq_rsched_tstar 0.333333 --slq_rsched_kappa "${ARM#*-k}") ;;
    t2/3-*) ARM_FLAGS=(--slq_rsched_tstar 0.666667 --slq_rsched_kappa "${ARM#*-k}") ;;
    r1)     ARM_FLAGS=(--slq_rsched_tstar 1.0 --slq_rsched_kappa 1.0) ;;
esac
NAME="rs-h${HEADS}-${ARM//\//_}"            # e.g. rs-h12-t1_3-k0.75
[ "$OPT" = hybrid-v1 ] && NAME="rs-hy-h${HEADS}-${ARM//\//_}"
LR_FLAGS=()
if [ "$LR_MULT" != "1" ] || [ "$OPT" = hybrid-v1 ]; then
    source scripts/config.sh >/dev/null
    BASE_LR=$(python3 -c "
import importlib.util
spec = importlib.util.spec_from_file_location('scaling', 'src/config/scaling.py'); mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
d = mod.compute_dimensions('enoki', $HEADS)
if '$OPT' == 'hybrid-v1':
    print(mod.compute_lr('enoki', 'adamw', d['non_emb_params'], kappa=0.85, batch_size=512) * (2 if $HEADS <= 8 else 1))
else:
    print(mod.compute_lr('enoki', 'adana-slq', d['non_emb_params'], kappa=0.85, batch_size=512))")
    LR=$(python3 -c "print($BASE_LR * $LR_MULT)")
    LR_FLAGS=(--lr "$LR")
    NAME="${NAME}-lrx${LR_MULT}"
    echo "[ratio_sweep] $OPT LR = $LR_MULT x $BASE_LR = $LR"
fi
echo "[ratio_sweep] heads=$HEADS arm=$ARM flags=${ARM_FLAGS[*]} name=$NAME"

# wandb through the compute-node proxy; fall back to offline (sync later from a login node) if unreachable
module load httpproxy 2>/dev/null || true
WANDB_FLAG=()
if ! curl -s -m 15 -o /dev/null https://api.wandb.ai/healthz; then
    echo "[ratio_sweep] api.wandb.ai unreachable through httpproxy -> wandb offline"
    WANDB_FLAG=(--wandb_offline)
fi

bash scripts/launch.sh --arch enoki --opt "$OPT" --heads "$HEADS" \
    --batch_size 32 --acc_steps 16 --wandb_group "$GROUP" \
    "${LR_FLAGS[@]}" "${WANDB_FLAG[@]}" "${ARM_FLAGS[@]}" --run_prefix "$NAME"
