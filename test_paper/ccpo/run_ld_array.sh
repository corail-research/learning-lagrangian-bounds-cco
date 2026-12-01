#!/bin/bash
# test_paper/ccpo/run_ld_array.sh — CCPO campaign of the paper, one arm per submission:
#   MODE=gnn       LD  : λ predicted by the GNN (ep57 model), CUDA forward
#   MODE=gnn_zero  LD0 : λ = 0 (same engine, without network)
# Batched engine (buckets of K = 32 nodes), ζ with OpenMP over the scenarios + SCIP hybrid, exact presolve,
# residual θ; settings in campaign_config.env. Both arms run on the same hardware:
# quarter of a Trillium GPU node (1 H100, 24 cores). One array task per line of instances_list.txt.
# Submit from the repository root:
#   sbatch --array=1-120 --export=ALL,MODE=gnn      test_paper/ccpo/run_ld_array.sh
#   sbatch --array=1-120 --export=ALL,MODE=gnn_zero test_paper/ccpo/run_ld_array.sh
# Restart: a task whose CSV already exists stops without overwriting anything.

#SBATCH --account=def-qcappart
#SBATCH --job-name=ccpo_ld
#SBATCH --cpus-per-task=24
#SBATCH --gpus-per-node=1
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm_%x_%A_%a.out
#SBATCH --error=logs/slurm_%x_%A_%a.err

set -uo pipefail
MODE=${MODE:?MODE=gnn|gnn_zero}
REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$REPO"
source env/modules_trillium.sh
source env/setup_gpu_env.sh
TD="$REPO/test_paper/ccpo"
source "$TD/campaign_config.env"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-24}"
BIN="$REPO/build/solver_bab/bab_ccpo"

INSTANCES_DIR="${INSTANCES_DIR:-$TD/instances}"
OUT="${OUT_DIR:-${SCRATCH:-$REPO/runs}/test_paper_ccpo}"
NAME=$([[ $MODE == gnn ]] && echo ld || echo ld0)
mkdir -p "$OUT/logs" "$OUT/results/$NAME"

read -r n N idx seed cert <<< "$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$TD/instances_list.txt")"
EP="$INSTANCES_DIR/n${n}_N${N}/i${idx}/ep_000000"
[[ -d "$EP" ]] || { echo "[ERREUR] instance introuvable : $EP" >&2; exit 1; }
TAG="n${n}_N${N}_i${idx}"
RES="$OUT/results/$NAME/${NAME}_$TAG.csv"
[[ -s "$RES" ]] && { echo "[SKIP] $RES existe"; exit 0; }
LOG="$OUT/logs/${NAME}_$TAG.log"
{
echo "# ccpo $NAME (mode $MODE) — n=$n N=$N idx=$idx seed=$seed certificat=$cert — $(date)"
echo "# job ${SLURM_JOB_ID:-local}_${SLURM_ARRAY_TASK_ID:-0} — nœud $(hostname) — OMP_NUM_THREADS=$OMP_NUM_THREADS"
nvidia-smi -L 2>/dev/null || true
} > "$LOG"

# Positional arguments of bab_ccpo (see solver_bab/ccpo/main_gecode_ccpo.cpp):
#   episode time_lim mode T_root T_node K omp_threads [model torch_threads device]
ARGS=("$EP" "$TL" "$MODE" "$T_ROOT" "$T_NODE" "$K" "$OMP_NUM_THREADS")
[[ $MODE == gnn ]] && ARGS+=("$MODEL" "$TORCH_THREADS" "$DEVICE")
T0=$(date +%s)
timeout -k 60 "$KILL_ABS" "$BIN" "${ARGS[@]}" >> "$LOG" 2>&1
RC=$?
echo "# fin rc=$RC temps_mur=$(( $(date +%s) - T0 ))s" >> "$LOG"
RUN_RC=$RC RUN_ELAPSED=$(( $(date +%s) - T0 )) python3 "$TD/parse_result.py" "$MODE" "$n" "$N" "$idx" "$seed" "$LOG" > "$RES.tmp" \
  && mv -f "$RES.tmp" "$RES"
