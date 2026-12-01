#!/bin/bash
# test_paper/ccpo/sanity_check.sh — Quick check of the CCPO pipeline on one instance (n = 8, N = 100, idx 100;
# a few seconds per arm): REF, LD0 and LD with the campaign settings, then comparison of the status, the optimum
# and the node count with the results of the paper (results/ref, results/ld0, results/ld).
# REF and LD0 do not depend on any floating-point computation of the network: their nodes must coincide exactly. For LD, the forward on
# CPU instead of the GPU of the paper can change λ in the last bit, hence the tree: only a difference in the optimum is an error.
#
# From the repository root (on a compute node, or on a login node for this short test only):
#   bash test_paper/ccpo/sanity_check.sh            # DEVICE=cpu by default
#   DEVICE=cuda bash test_paper/ccpo/sanity_check.sh

set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
BIN="$REPO/build/solver_bab/bab_ccpo"
source env/modules_trillium.sh
# CUDA build (detected through the NVSHMEM stub): CUDA libraries needed even with DEVICE=cpu
[[ -e "$REPO/build/solver_bab/libnvshmem_host.so.3" ]] && source env/setup_gpu_env.sh
TD="$REPO/test_paper/ccpo"
FORWARD_DEVICE="${DEVICE:-cpu}"
source "$TD/campaign_config.env"   # campaign settings (including DEVICE=cuda, replaced below)
DEVICE=$FORWARD_DEVICE
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

EP="${INSTANCES_DIR:-$TD/instances}/n8_N100/i100/ep_000000"
[[ -d "$EP" ]] || { echo "[ERREUR] instance introuvable : $EP (python3 test_paper/ccpo/generate_test_instances.py)" >&2; exit 1; }
OUT="$(mktemp -d)"
echo "# logs : $OUT (forward LD : $DEVICE)"
CCPO_ZETA_SCIP=0 "$BIN" "$EP" "$TL" feas > "$OUT/ref.log" 2>&1
"$BIN" "$EP" "$TL" gnn_zero "$T_ROOT" "$T_NODE" "$K" "$OMP_NUM_THREADS" > "$OUT/ld0.log" 2>&1
"$BIN" "$EP" "$TL" gnn "$T_ROOT" "$T_NODE" "$K" "$OMP_NUM_THREADS" "$MODEL" "$TORCH_THREADS" "$DEVICE" > "$OUT/ld.log" 2>&1

fail=0
check() {  # mode log paper_result strict_nodes
    local got want
    got=$(python3 "$TD/parse_result.py" "$1" 8 100 100 7000900100 "$2" | cut -d, -f8,9,11)
    want=$(cut -d, -f8,9,11 "$3")
    if [[ "$got" == "$want" ]]; then echo "OK      $1 : $got (statut, optimum, nœuds)"
    elif [[ $4 == 0 && "${got%,*}" == "${want%,*}" ]]; then echo "OK      $1 : $got (statut, optimum ; nœuds article ${want##*,})"
    else echo "ÉCART   $1 : obtenu $got, article $want (log : $2)"; fail=1; fi
}
check feas     "$OUT/ref.log" "$TD/results/ref/ref_n8_N100_i100.csv" 1
check gnn_zero "$OUT/ld0.log" "$TD/results/ld0/ld0_n8_N100_i100.csv" 1
check gnn      "$OUT/ld.log"  "$TD/results/ld/ld_n8_N100_i100.csv"  0
exit $fail
