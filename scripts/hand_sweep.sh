#!/bin/bash
# =============================================================================
# hand_sweep.sh - adana-slq with the hand schedule r(t) = min(1, (t*/t)^kappa), 2-D sweep of (t*, kappa), wandb project clean_adana_slq
# =============================================================================
# Update: ADana moments at Delta_t = 8/(8+t); theta -= lr sigma(t) (g + r/Delta_t m)/(sqrt v + eps); log-time WD 4 sigma/(T/10 + t);
# clip 0.5; cos_inf; one global r, no SLQ measurement (--slq_rsched_tstar, --slq_kprime 0). Chinchilla tokens, seed 0.
#
# t* is given as a multiple of the fitted break t_hat = 514 (B/512)^0.81 (N/N14)^-0.20 steps (hand-schedule fit, B = 128/512/1024),
# N = total params, N14 = 186.4M. "one" means r == 1 (t* = T).
# LR = LRMULT x the adana-slq s = 1 optimum, joint fit over the batch sweeps (k = 1, B = 16-256, 23 cells, top-3 LRs per cell with
#   weights 1, 1/2, 1/4): gamma*(P, B) = 669.4 P^-0.962 (B/128)^1.170 (reports/results_paper/lrfit_k1_top3.json). Chosen over one
#   fit per batch: leave-one-cell-out error 2^0.40 vs 2^0.59 (per-batch fits have 3-4 sizes each).
#
# LRBASE=adana (plan section 13): LR = LRMULT x gamma_A(B, heads), ADana's best LR (kappa = 0.75, danastar dana-star-no-tau, same
#   update and LR scale): measured at B = 32 and 256, log-interpolated in B between them, extrapolated from 256 as B^0.30 above.
#   Names hs2-h<H>-B<B>-t<t*>-k<kappa>-c<LRMULT>, group hand2-b<B>.
# MEASURE (default 1, from 2026-12-07): --slq_rsched_measure, N(Delta_t) etc. logged to wandb (slq/*); MEASURE=0 adds -nomeas to the name.
# POINTS: space-separated "tmult:kappa" pairs, one array task per pair, e.g. "0.25:0.5 0.5:0.5 one:1".
# Submit from the repo root on a LOGIN node, one array per (HEADS, B):
#   HEADS=10 B=64 POINTS="..." sbatch --account=rrg-epaq --array=0-19 --time=3:00:00 --job-name=hs-h10-B64 \
#       --export=ALL scripts/hand_sweep.sh
# Plan: reports/plan_clean_adana_slq.md section 11.
# =============================================================================
#SBATCH --job-name=hand_sweep
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-gpu=16
#SBATCH --mem=120G
#SBATCH --output=logs/hand_sweep/%x-%A_%a.out
#SBATCH --error=logs/hand_sweep/%x-%A_%a.err

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
: "${HEADS:?set HEADS}"; : "${B:?set B (global batch in sequences)}"; : "${POINTS:?set POINTS}"
export WANDB_PROJECT="${WANDB_PROJECT:-clean_adana_slq}"
read -r -a PTS <<< "$POINTS"
PT="${PTS[$SLURM_ARRAY_TASK_ID]}"; TM="${PT%%:*}"; KAPPA="${PT##*:}"
LRMULT="${LRMULT:-1}"
MICRO=$(( B < 32 ? B : 32 )); ACC=$((B / MICRO))
LRBASE="${LRBASE:-fit}"
if [ "$LRBASE" = adana ]; then GROUP="${GROUP:-hand2-b${B}}"; else GROUP="${GROUP:-hand-b${B}}"; fi
EXTRA=()
[ -n "${ITERS:-}" ] && EXTRA=(--iterations "$ITERS")
MEASURE="${MEASURE:-1}"                     # 1: keep the SLQ measurement of N(Delta_t) as a diagnostic (r is still the schedule)
# measured runs use the estimator settings of the rule runs (scripts/clean_slq_lr.sh): budget s = 1, batch in tokens
[ "$MEASURE" = 1 ] && EXTRA+=(--slq_rsched_measure --slq_alloc global --slq_s 1 --slq_teff 2048 --slq_cap 1 --slq_chunk 1 --slq_no_cache --slq_aitken_strict)

source scripts/config.sh >/dev/null
read -r LR TFRAC TSTEP T <<< "$(python3 -c "
import importlib.util
spec = importlib.util.spec_from_file_location('scaling', 'src/config/scaling.py'); mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
d = mod.compute_dimensions('enoki', $HEADS); P, N = d['non_emb_params'], d['total_params']
T = int('${ITERS:-0}') or int(20 * N / (2048 * $B))
import math
AD = {32: {6: 6.44e-4, 10: 3.25e-4, 14: 1.43e-4, 18: 6.88e-5}, 256: {6: 7.94e-4, 10: 7.76e-4, 14: 2.59e-4, 18: 1.51e-4}}
def gA(B, h):
    if B <= 256: return math.exp(math.log(AD[32][h]) + (math.log(AD[256][h]) - math.log(AD[32][h])) * math.log(B / 32) / math.log(8))
    return AD[256][h] * (B / 256) ** 0.30
if '$LRBASE' == 'adana': lr = $LRMULT * gA($B, $HEADS)
else: lr = $LRMULT * 669.4 * P ** -0.962 * ($B / 128) ** 1.170
that = 514 * ($B / 512) ** 0.81 * (N / 186.4e6) ** -0.20
ts = T if '$TM' == 'one' else float('$TM') * that
print(lr, min(ts / T, 1.0), int(round(ts)), T)")"
if [ "$TM" = one ]; then TAG="r1"; else TAG="t${TSTEP}-k${KAPPA}"; fi
if [ "$LRBASE" = adana ]; then NAME="hs2-h${HEADS}-B${B}-${TAG}-c${LRMULT}"
else NAME="hs-h${HEADS}-B${B}-${TAG}"; [ "$LRMULT" != 1 ] && NAME="${NAME}-lrx${LRMULT}"; fi
[ "$MEASURE" = 1 ] || NAME="${NAME}-nomeas"
NAME="${NAME}${NAME_SUFFIX:-}"                # e.g. -rep: a repeat in a fresh run directory (same name would resume)
[ -n "${ITERS:-}" ] && NAME="smoke-${NAME}"
echo "[hand_sweep] heads=$HEADS B=$B ($MICRO x $ACC) T=$T t*=$TSTEP (x$TM of t_hat, t*/T=$TFRAC) kappa=$KAPPA lr=$LR (x$LRMULT, base $LRBASE) group=$GROUP name=$NAME measure=$MEASURE"

module load httpproxy 2>/dev/null || true
WANDB_FLAG=()
if ! curl -s -m 15 -o /dev/null https://api.wandb.ai/healthz; then
    echo "[hand_sweep] api.wandb.ai unreachable through httpproxy -> wandb offline"
    WANDB_FLAG=(--wandb_offline)
fi

bash scripts/launch.sh --arch enoki --opt adana-slq --heads "$HEADS" \
    --batch_size "$MICRO" --acc_steps "$ACC" --wandb_group "$GROUP" --lr "$LR" "${WANDB_FLAG[@]}" "${EXTRA[@]}" \
    --slq_rsched_tstar "$TFRAC" --slq_rsched_kappa "$KAPPA" --slq_kprime 0 --run_prefix "$NAME"
