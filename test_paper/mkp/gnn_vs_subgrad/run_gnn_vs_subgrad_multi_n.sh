#!/bin/bash
# test_paper/mkp/gnn_vs_subgrad/run_gnn_vs_subgrad_multi_n.sh — GNN vs subgradient at the root,
# n ∈ {20, 25, 30} (n = 15: run_gnn_vs_subgrad_n15.sh).
#
# Running the subgradient to convergence is too expensive at n ≥ 25 (≈ 0.5 s per iteration
# at n = 25 with exact ζ). The early stop GNN_COMPARE_BOUND is therefore used:
#   (a) GNN bound in a single forward at the root (gnn_root);
#   (b) cold-start subgradient with GNN_COMPARE_BOUND = <GNN bound> and T_root = 300 (cap):
#       it stops as soon as best_upper goes below the GNN bound, t* = iterations run.
# On n = 15, this method gives back the t* obtained from the full trace.
#
# 90 configurations (SLD bound): n ∈ {20, 25, 30} × N ∈ {100, 500, 1000} × seeds 43..52.
# Indexing (i = TASK - 1): n = [20, 25, 30][i / 30]; N = [100, 500, 1000][(i % 30) / 10];
# seed = 43 + i % 10.
#
# A single job processes a range of configurations (the debug QOS of Trillium only accepts one
# submitted job at a time): TASK_START..TASK_END (1-indexed, inclusive) or TASK_LIST="t1 t2 ...".
# A batch of 15 configurations fits within 2 h. Example:
#   sbatch --export=ALL,TASK_START=1,TASK_END=15 test_paper/mkp/gnn_vs_subgrad/run_gnn_vs_subgrad_multi_n.sh
# For n = 30 and N ≥ 500, increase the limits:
#   --export=ALL,TASK_LIST="...",GNN_TIME_LIMIT=120,SUBGRAD_TIME_LIMIT=300

#SBATCH --account=def-qcappart
#SBATCH --job-name=gnn_vs_subgrad_multin
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --time=01:50:00
#SBATCH --output=logs/slurm_%x_%j.out
#SBATCH --error=logs/slurm_%x_%j.err

set -uo pipefail   # no -e: a failed configuration must not stop the batch
REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
cd "$REPO"   # the B&B binaries must run from the repository root
source env/modules_trillium.sh
source env/setup_gpu_env.sh
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

INSTANCES_DIR="${INSTANCES_DIR:-$REPO/test_paper/mkp/instances}"
OUT="${OUT_DIR:-${SCRATCH:-$REPO/runs}/test_paper_mkp/gnn_vs_subgrad_multin}"
mkdir -p "$OUT/logs"

BINARY="$REPO/build/solver_bab/bab_mkp_gecode"
N_ITEMS_VALUES=(20 25 30)
N_VALUES=(100 500 1000)
T_ROOT_MAX=300
# (a) limit of the GNN run: must cover the TorchScript warm-up (≈ 10 s at n = 30, N = 100;
#     ≈ 60 s at n = 30, N = 500), which precedes the DFS.
GNN_TIME_LIMIT="${GNN_TIME_LIMIT:-20}"
# (b) internal limit of the subgradient; the external timeout (+ 60 s) is only a safety net:
#     the solver must exit by itself to print its root bound.
TIME_LIMIT_S="${SUBGRAD_TIME_LIMIT:-90}"
TASK_START="${TASK_START:-1}"
TASK_END="${TASK_END:-90}"

run_task() {
    local I=$(($1 - 1)) FORMULATION="sld" N_ITEMS N_SCEN SEED
    N_ITEMS=${N_ITEMS_VALUES[$((I / 30))]}
    N_SCEN=${N_VALUES[$(((I % 30) / 10))]}
    SEED=$((43 + I % 10))
    local GNN_MODE="gnn_root" CKPT="models/mkp/sld/ckpt_sdedit_scaled_n10_20_lr0.0003_bs32_h128_seed42_v1_sdedit_500ep_ep0500.pt"
    local -a GNN_EXTRA_ARGS=(cuda python3 native sd_edit)
    local DATASET="$INSTANCES_DIR/instance_n${N_ITEMS}_m5_N${N_SCEN}_seed${SEED}.txt"
    [[ -f "$DATASET" ]] || { echo "[ERREUR] task=$1 instance introuvable : $DATASET" >&2; return 1; }

    local TAG="n${N_ITEMS}_N${N_SCEN}_seed${SEED}_${FORMULATION}"
    local GNN_LOG="$OUT/logs/gnn_root_${TAG}.log"
    echo "# task=$1 — $TAG — $(date)"

    # (a) GNN bound at the root
    "$BINARY" "$DATASET" 0.10 30 "$GNN_TIME_LIMIT" 0 200 "$GNN_MODE" non 0.1 "$CKPT" "${GNN_EXTRA_ARGS[@]}" \
        > "$GNN_LOG" 2>&1
    local GNN_BOUND
    GNN_BOUND=$(grep "Borne UB à la racine" "$GNN_LOG" | grep -oP ': \K-?[0-9]+\.[0-9]+' | head -1)
    if [[ -z "$GNN_BOUND" ]] || awk "BEGIN{exit !($GNN_BOUND < 100)}"; then
        # The bounds are always >> 100 (scale of the profits): a small value reveals a
        # wrong extraction (the gap percentage instead of the bound).
        echo "[ERREUR] task=$1 borne GNN absente ou suspecte : '$GNN_BOUND' ($GNN_LOG)" >&2
        return 1
    fi
    echo "  borne GNN : $GNN_BOUND"

    # (b) cold-start subgradient with early stop. T_node = 1: only the root matters,
    #     the following nodes become almost free.
    GNN_COMPARE_BOUND="$GNN_BOUND" ROOT_SUBGRAD_TRACE=1 timeout $((TIME_LIMIT_S + 60)) "$BINARY" \
        "$DATASET" 0.10 1 "$TIME_LIMIT_S" 0 "$T_ROOT_MAX" "$FORMULATION" \
        > "$OUT/logs/subgrad_${TAG}.stdout.log" 2> "$OUT/logs/subgrad_${TAG}.stderr.log"
    grep "racine" "$OUT/logs/subgrad_${TAG}.stdout.log" || echo "[ATTENTION] task=$1 pas de borne racine (sous-gradient)" >&2
    echo "  lignes SUBGRAD_TRACE : $(grep -c '^SUBGRAD_TRACE' "$OUT/logs/subgrad_${TAG}.stderr.log" || true)"
}

if [[ -n "${TASK_LIST:-}" ]]; then
    for T in $TASK_LIST; do run_task "$T"; done
else
    for T in $(seq "$TASK_START" "$TASK_END"); do run_task "$T"; done
fi
echo "# lot terminé — $(date)"
