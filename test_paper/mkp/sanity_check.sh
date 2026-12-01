#!/bin/bash
# test_paper/mkp/sanity_check.sh — Quick check of the MKP pipeline on one instance
# (n = 15, N = 100, seed 43; a few seconds per mode): REF, LD and LD0, then
# comparison of the status, the optimum and the node count with the results of
# the paper (sld/results, lambda0/results).
#
# To run BEFORE the campaigns, from the repository root, on a login node:
# the first GNN call exports the model to TorchScript next to its checkpoint
# (models/mkp/sld/*scripted*.pt), which requires a Python with torch (venv of the
# README) and a writable repository — which is not the case on the compute nodes
# of Trillium, where /project is read-only.
#
#   bash test_paper/mkp/sanity_check.sh          # DEVICE=cpu by default
#   DEVICE=cuda bash test_paper/mkp/sanity_check.sh

set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"   # the B&B binaries must run from the repository root
DEVICE="${DEVICE:-cpu}"
BIN="$REPO/build/solver_bab"
source env/modules_trillium.sh
# CUDA build (detected through the NVSHMEM stub): CUDA libraries needed even with DEVICE=cpu
[[ -e "$BIN/libnvshmem_host.so.3" ]] && source env/setup_gpu_env.sh
# Python with torch for the TorchScript export (after the modules, which also provide a python3)
VENV_PATH="${VENV_PATH:-$HOME/venvs/cccp}"
[[ -f "$VENV_PATH/bin/activate" ]] && source "$VENV_PATH/bin/activate"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

TD="$REPO/test_paper/mkp"
DATASET="${INSTANCES_DIR:-$TD/instances}/instance_n15_m5_N100_seed43.txt"
[[ -f "$DATASET" ]] || { echo "[ERREUR] instance introuvable : $DATASET (python3 test_paper/mkp/generate_test_instances.py)" >&2; exit 1; }
OUT="$(mktemp -d)"
echo "# logs : $OUT"
CKPT_SLD="models/mkp/sld/ckpt_sdedit_scaled_n10_20_lr0.0003_bs32_h128_seed42_v1_sdedit_500ep_ep0500.pt"
GNN_ARGS=(non 0.1 "$CKPT_SLD" "$DEVICE" python3 ipc sd_edit 0.0 0.0 1.0 64 1.0 surrogate 1 native)

"$BIN/bab_mkp_gecode" "$DATASET" 0.10 50 0 0 200 ref > "$OUT/ref.log" 2>&1
"$BIN/bab_mkp_gecode" "$DATASET" 0.10 50 0 0 200 gnn_batched "${GNN_ARGS[@]}" > "$OUT/gnn.log" 2>&1
GNN_ZERO_LAMBDA=1 "$BIN/bab_mkp_gecode" "$DATASET" 0.10 50 0 0 200 gnn_batched "${GNN_ARGS[@]}" > "$OUT/lambda0.log" 2>&1

fail=0
check() {  # parse_mode log paper_result
    local got want
    got=$(python3 "$TD/parse_result.py" "$1" 15 100 5 43 "$2" | cut -d, -f6,7,9)
    want=$(cut -d, -f6,7,9 "$3")
    if [[ "$got" == "$want" ]]; then echo "OK      $1 : $got (statut, optimum, nœuds)"
    else echo "ÉCART   $1 : obtenu $got, article $want (log : $2)"; fail=1; fi
}
check ref             "$OUT/ref.log"     "$TD/sld/results/ref_n15_N100_seed43.csv"
check gnn_batched     "$OUT/gnn.log"     "$TD/sld/results/gnn_n15_N100_seed43.csv"
check lambda0         "$OUT/lambda0.log" "$TD/lambda0/results/lambda0_n15_N100_seed43.csv"
exit $fail
