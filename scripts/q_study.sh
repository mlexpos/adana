#!/bin/bash
# Scaling study (experiments/report/scaling_game, revised 17 Dec 2026): the six redesigned arms, one H100 per run, rorqual.
# NOTHING HERE IS SUBMITTED WITHOUT THE USER'S GO-AHEAD.
# Canonical copy: adana repo, branch sg-clean-hybrid, scripts/q_study.sh (run it from the checkout ~/scratch/adana-sg/scripts);
# the copy in dana-lyapunov experiments/report/scaling_game/scripts mirrors it.
# Code: worktree ~/scratch/adana-sg at adana sg-clean-hybrid 5fe3c24 (ADANA_DIR), so checkouts used by running jobs are untouched.
# wandb: project adana_slq_scaling_study (last on the line, so it wins), group ss-<arm>; offline on the node -> ~/sync_sg.sh.
#
# Arms (knob, then the peak rate eta):
#   hyb    the hybrid            s_b   hybrid-v3, rho fixed 1, T_eff 2048, SLQ kernel: the earlier graft command (q_fd_rorqual.sh)
#   fd     fixed-Delta hybrid    s_b   ... + --slq_delta_const 0.01
#   hh     hand hybrid           t*    ... + --slq_rsched_tstar t*/T --slq_rsched_kappa 0.75 (no measurement, no refreshes)
#          with the three redesign flags: --lr eta --hyb_msign_lr eta --hyb_va 1 (gamma0 = eta), --v3_mom hidden (long momentum on the
#          msign matrices only; AdamW 0.8/0.999 elsewhere), and ADana's log-time weight decay 4/(T/10), wd_ts T/10, as before.
#   adana  adana-slq             s     launch.sh defaults for adana-slq + --slq_teff 2048 --slq_chunk 1 --slq_no_cache --slq_aitken_strict
#                                      (D. Ferbach's clean_adana_slq settings, as q_hvs_rorqual.sh)
#   fda    fixed-Delta adana-slq s     ... + --slq_delta_const 0.01
#   hs2    hand adana            t*    launch.sh adana-slq + --slq_rsched_tstar t*/T --slq_rsched_kappa 0.75 --slq_kprime 0 (no measurement)
# SLQ sample: --slq_batch is PER GPU; these runs are on ONE GPU, so --slq_batch 32 = 32 sequences per refresh (note S1).
#
# usage: q_study.sh one ARM H B KNOB ETA | list FILE (lines "ARM H B KNOB ETA") | smoke
#        DRY=1 prints only;  ACCT forces an account;  START=1 starts on bengioy;  TIME= overrides the limit;  ITERS= short run
#        DEP= sbatch dependency (e.g. afterok:J1:J2)
set -uo pipefail
PROJECT=adana_slq_scaling_study
GPU="--gpus-per-node=h100:1 --cpus-per-task=8 --mem=64G"
FIXM="--slq_gn jvpt --slq_chunk 4 --slq_fp32_floor 2 --slq_refresh_sched 2@128,1.1892 --slq_m 512 --slq_aitken_strict"
FIXA="--slq_teff 2048 --slq_chunk 1 --slq_no_cache --slq_aitken_strict"
ACCTS=(rrg-epaq_gpu rrg-bengioy-ad_gpu); N=${START:-0}
export ADANA_DIR=${ADANA_DIR:-$HOME/scratch/adana-sg}
[ "${1:-}" = list ] && LIST="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"
cd "$ADANA_DIR" 2>/dev/null || { [ -n "${DRY:-}" ] || { echo "no $ADANA_DIR"; exit 1; }; }

steps() { python3 -c "
H, B = $1, $2; d = 64 * H; L = 3 * H // 4; tot = 12 * d * d * L + 2 * d * 50304
print(int(20 * tot / (2048 * B)))"; }

walltime() {   # H -> limit on one H100 (earlier 1-GPU runs: 8 h ~0.7 h, 12 h ~2.3 h, 16 h ~7 h, 20 h ~15 h, + refreshes on 32 sequences)
    case $1 in 8) echo 3:00:00 ;; 12) echo 8:00:00 ;; 16) echo 16:00:00 ;; 20) echo 36:00:00 ;; *) echo "heads in 8 12 16 20" >&2; return 1 ;; esac
}

one() {     # ARM H B KNOB ETA
    local ARM=$1 H=$2 B=$3 K=$4 ETA=$5 TM T WTS MB=32
    TM=$(walltime "$H") || return 1; TM=${TIME:-$TM}
    T=$(steps "$H" "$B"); WTS=$(python3 -c "print(round($T/10))")
    local IT=(); [ -n "${ITERS:-}" ] && IT=(--iterations "$ITERS")
    local nm=ss_${ARM}_h${H}_b${B}_k${K}_lr${ETA}${SUFFIX:-}
    [ -n "${ITERS:-}" ] && nm=smoke_$nm
    if [ -z "${DRY:-}" ] && grep -lq "^\[.*exit 0" $HOME/scratch/adana-runs/slurm/${nm}_*.out 2>/dev/null; then
        echo "$nm: finished run exists, skipped"; return; fi
    local args common=(--arch enoki --heads "$H" --batch_size $MB --acc_steps $((B / MB)) --seed 0 --no_auto_resume "${IT[@]+"${IT[@]}"}")
    local hyb=(--opt hybrid-v3 --v3_rho_fixed 1 --lr "$ETA" --hyb_msign_lr "$ETA" --hyb_va 1 --hyb_plain adamw --v3_kernel slq
               --v3_mom hidden --v3_split global --weight_decay "$(python3 -c "print(4/$WTS)")" --wd_decaying --wd_ts "$WTS"
               --slq_tf32 --slq_first_refresh 4 --slq_max_gap 100000 --slq_no_cache --slq_teff 2048 --slq_batch 32 $FIXM)
    local tfrac; tfrac=$(python3 -c "print(min(1.0, $K / ${ITERS:-$T}))")     # --slq_rsched_tstar is a fraction of --iterations
    case $ARM in
      hyb)   args=("${hyb[@]}" --slq_s "$K") ;;
      fd)    args=("${hyb[@]}" --slq_s "$K" --slq_delta_const 0.01) ;;
      hh)    args=("${hyb[@]}" --slq_rsched_tstar "$tfrac" --slq_rsched_kappa 0.75) ;;
      adana) args=(--opt adana-slq --lr "$ETA" --slq_s "$K" --slq_batch 32 $FIXA) ;;
      fda)   args=(--opt adana-slq --lr "$ETA" --slq_s "$K" --slq_batch 32 --slq_delta_const 0.01 $FIXA) ;;
      hs2)   args=(--opt adana-slq --lr "$ETA" --slq_rsched_tstar "$tfrac" --slq_rsched_kappa 0.75 --slq_kprime 0) ;;
      *) echo "ARM in hyb fd hh adana fda hs2"; return 1 ;;
    esac
    local grp=${GROUP:-ss-$ARM}; [ -n "${ITERS:-}" ] && grp=${GROUP:-ss-smoke}
    args=("${common[@]}" "${args[@]}" --wandb_group "$grp" --experiment_name "$nm" ${EXTRA:-} --wandb_project $PROJECT)
    local AC=${ACCT:-${ACCTS[$((N % 2))]}}; N=$((N + 1))
    local SB_ARGS=(-J "$nm" --account=$AC $GPU --time=$TM --export=ALL,ADANA_DIR=$ADANA_DIR,WANDB_PROJECT=$PROJECT)
    [ -n "${DEP:-}" ] && SB_ARGS+=(--dependency="$DEP")       # e.g. DEP=afterok:123:456 (start only if those jobs exit 0)
    if [ -n "${DRY:-}" ]; then echo "sbatch ${SB_ARGS[*]} $ADANA_DIR/scripts/rorqual_job.sh ${args[*]}"; return; fi
    local id; id=$(sbatch --parsable "${SB_ARGS[@]}" "$ADANA_DIR/scripts/rorqual_job.sh" "${args[@]}" 2> >(grep -v "memory request" >&2)) \
        || { echo "sbatch failed for $nm"; return 1; }
    echo "$nm: job $id ($AC)"
}

case ${1:-} in
  one)   one "$2" "$3" "$4" "$5" "$6" ;;
  list)  while read -r A H B K E _; do [ -z "${A:-}" ] || [ "${A:0:1}" = "#" ] && continue; one "$A" "$H" "$B" "$K" "$E"; done < "$LIST" ;;
  # S2 smokes: 300 steps at 8 heads, each arm at its sweep centre (data/sweep_plan.json), 1 h limit
  smoke) export ITERS=${ITERS:-300} TIME=${TIME:-1:00:00}
         one hyb   8 96 0.176 0.004590
         one fd    8 96 0.158 0.004590
         one hh    8 96 2.67  0.004590
         one adana 8 96 0.51  0.000276
         one fda   8 96 0.375 0.000264
         one hs2   8 96 87.1  0.000252 ;;
  *) echo "one ARM H B KNOB ETA | list FILE | smoke"; exit 1 ;;
esac
