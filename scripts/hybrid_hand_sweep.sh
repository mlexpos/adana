#!/bin/bash
# =============================================================================
# hybrid_hand_sweep.sh - the vanilla hybrid with a hand schedule: 3-D sweep of (msign LR eta, long-momentum LR gamma0, t*),
# kappa = 0.75, across heads and batches. wandb project clean_adana_slq, group clean_hybrid. Plan: reports/report_hybrid.md.
# =============================================================================
# Update (--opt hybrid-slq, src/optim/hybrid_slq.py), moments m, v at Delta_t = 8/(8+t), A(t) = r(t)/Delta_t,
# r(t) = min(1, (t*/t)^0.75) (one global r), LR schedule s(t) = cos_inf:
#   hidden matrices (block weights):      theta -= s(t) [ eta c_p msign(g + 0.95 buf) + gamma0 A(t) m/(sqrt v + eps) ]
#   every other tensor (wte, lm_head, norm gains, as d-muon / hybrid-v1):
#                                         theta -= s(t) [ eta AdamW_dir(0.8, 0.999) + gamma0 A(t) m/(sqrt v + eps) ]
#   every tensor: log-time weight decay theta *= 1 - s(t) omega/(T/10 + t), omega = 4 (ADana's, as hybrid-v1)
#   gamma0 = c eta / 64: the long-momentum gain as a ratio of d-muon's LR (hybrid-v1: gamma0 = L/64, i.e. c = 1).
# (d-muon's msign step: Nesterov buffer 0.95, Moonlight scale c_p = 0.2 sqrt(max(A,B)), 5 Newton-Schulz steps; AdamW at eta is
# --hyb_plain adamw --hyb_va 64/c.) This is hybrid-v1 with the measured ratio replaced by the hand r(t) and without the gamma0 rule.
# Grad clip 0.5, z-loss, Chinchilla tokens, seed 0 (launch.sh defaults).
# SLQ measurement kept as a diagnostic (--slq_rsched_measure) with hybrid-v1's estimator settings (s_b = 1/4, k' = 64, global,
# T_eff auto, --slq_chunk 1 --slq_no_cache); it does not change the update.
#
# Priors (reports/report_hybrid.md section 3), P = non-embedding params, P14 = 96.3M:
#   L(P)      = 16.7 (1.58e7 + P)^-0.464, x2 at <= 8 heads     (d-muon's tuned B = 512 rate; AdamW's B = 512 formula)
#   eta_0     = L sqrt(B/512)                                    (the sqrt(B) convention of the earlier hybrid runs)
#   gamma0    = c eta / 64                                       (hybrid-v1: c = 1; flat in c = 1/2..2 at 12 heads, B = 512)
#   t_h(x)    = 736 (B/128)^-0.26 (P/P14)^-0.48 x^(-4/3) steps,  x = gamma0 / (eta_0/64) = c emult
#                                                                (best t* of the hybrid t* runs at x = 1, moved along the
#                                                                 adana-slq ridge t* ~ gamma^(-4/3))
# POINTS: space-separated "tmult:emult:c" triples, one array task each: eta = emult eta_0, gamma0 = c eta/64,
#   t* = tmult t_h(c emult) steps; tmult = one -> r == 1, tmult = zero -> r == 0 (no long momentum: d-muon's update with ADana's
#   weight decay, the control).
#   "dmuon:emult" runs d-muon itself (AdamW 0.8/0.999 on the other tensors, its constant WD) at LR emult eta_0: the reference.
# Submit from the repo root on a LOGIN node, one array per (HEADS, B), e.g.
#   HEADS=10 B=128 POINTS="1:1:1 0.5:1:2 zero:1:1 dmuon:1" sbatch --account=rrg-epaq --array=0-3 --time=3:00:00 \
#       --job-name=hh-h10-B128 --export=ALL scripts/hybrid_hand_sweep.sh
# ITERS=<n> shortens the run (smoke; name prefixed smoke-).
# =============================================================================
#SBATCH --job-name=hybrid_hand_sweep
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-gpu=16
#SBATCH --mem=120G
#SBATCH --output=logs/hybrid_hand/%x-%A_%a.out
#SBATCH --error=logs/hybrid_hand/%x-%A_%a.err

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
: "${HEADS:?set HEADS}"; : "${B:?set B (global batch in sequences)}"; : "${POINTS:?set POINTS}"
export WANDB_PROJECT="${WANDB_PROJECT:-clean_adana_slq}"
read -r -a PTS <<< "$POINTS"
PT="${PTS[$SLURM_ARRAY_TASK_ID]}"
IFS=: read -r TM EM CM <<< "$PT"
KAPPA="${KAPPA:-0.75}"
MICRO=$(( B < 32 ? B : 32 )); ACC=$((B / MICRO))
GROUP="${GROUP:-clean_hybrid}"
EXTRA=()
[ -n "${ITERS:-}" ] && EXTRA=(--iterations "$ITERS")

source scripts/config.sh >/dev/null
read -r ETA G0 TFRAC TSTEP T <<< "$(python3 -c "
import importlib.util, math
spec = importlib.util.spec_from_file_location('scaling', 'src/config/scaling.py'); mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
d = mod.compute_dimensions('enoki', $HEADS); P, N = d['non_emb_params'], d['total_params']
P14 = mod.compute_dimensions('enoki', 14)['non_emb_params']
T = int('${ITERS:-0}') or int(20 * N / (2048 * $B))
L = 16.7 * (1.58e7 + P) ** -0.464 * (2 if $HEADS <= 8 else 1)
eta0 = L * math.sqrt($B / 512)
eta = float('$EM') * eta0
c = float('${CM:-1}' or 1)
g0 = c * eta / 64
th = 736 * ($B / 128) ** -0.26 * (P / P14) ** -0.48 * (c * float('$EM')) ** (-4 / 3)
tm = '$TM'
ts = T if tm in ('one', 'zero', 'dmuon') else float(tm) * th
print(eta, g0, min(ts / T, 1.0), int(round(ts)), T)")"

if [ "$TM" = dmuon ]; then
    NAME="hh-h${HEADS}-B${B}-dmuon-e${EM}"
    OPTARGS=(--opt d-muon --lr "$ETA")
else
    case "$TM" in
        one)  TAG="r1";  RS=(--slq_rsched_tstar 1 --slq_rsched_kappa "$KAPPA") ;;
        zero) TAG="r0";  RS=(--slq_rsched_tstar 1 --slq_rsched_kappa "$KAPPA" --slq_cap 0) ;;
        *)    TAG="t${TSTEP}"; RS=(--slq_rsched_tstar "$TFRAC" --slq_rsched_kappa "$KAPPA") ;;
    esac
    NAME="hh-h${HEADS}-B${B}-${TAG}-e${EM}-c${CM}"
    CAP=(--slq_cap 1); [ "$TM" = zero ] && CAP=()
    VA=$(python3 -c "print(64 / float('$CM'))")          # AdamW on the non-hidden tensors at va gamma0 = eta (d-muon's)
    OPTARGS=(--opt hybrid-slq --lr "$G0" --hyb_msign_lr "$ETA" --hyb_plain adamw --hyb_va "$VA" --hyb_beta 0.95
             "${RS[@]}" "${CAP[@]}" --slq_rsched_measure --slq_s 0.25 --slq_kprime 64 --slq_alloc global
             --slq_chunk 1 --slq_no_cache)
fi
[ -n "${ITERS:-}" ] && NAME="smoke-${NAME}"
echo "[hybrid_hand] heads=$HEADS B=$B ($MICRO x $ACC) T=$T point=$PT eta=$ETA gamma0=$G0 t*=$TSTEP (t*/T=$TFRAC) kappa=$KAPPA group=$GROUP name=$NAME"

module load httpproxy 2>/dev/null || true
WANDB_FLAG=()
if ! curl -s -m 15 -o /dev/null https://api.wandb.ai/healthz; then
    echo "[hybrid_hand] api.wandb.ai unreachable through httpproxy -> wandb offline"
    WANDB_FLAG=(--wandb_offline)
fi

bash scripts/launch.sh --arch enoki --heads "$HEADS" --batch_size "$MICRO" --acc_steps "$ACC" --wandb_group "$GROUP" \
    "${WANDB_FLAG[@]}" "${EXTRA[@]}" "${OPTARGS[@]}" --run_prefix "$NAME"
