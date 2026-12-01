#!/bin/bash
# test_paper/ccpo/selection/select_instances.sh — choice of the 10 feasible instances per cell (protocol of the paper):
#   step 1 (gen_and_select.py): 40 candidates per cell (idx = 100, 110, …, 490), one REF run of 120 s each;
#           accepted if REF finds an incumbent or if the greedy solution is feasible, rejected if proven infeasible, otherwise undetermined;
#   step 2 (stage2_certify.py): the undetermined ones are rerun with REF and FEAS, 1800 s each;
#   selection: the first 10 accepted by index, steps 1 and 2 together -> instances_list.txt, candidates.csv.
# Outputs in $OUT_DIR (default $SCRATCH/test_paper_ccpo/selection). The selection of the paper is frozen in
# ../instances_list.txt and candidates.csv: a new run may differ from it (verdicts under a time limit, and the
# current binary includes the exact presolve, absent from the binary used for the selection).
# Submit from the repository root (whole CPU node):
#   sbatch test_paper/ccpo/selection/select_instances.sh

#SBATCH --account=def-qcappart
#SBATCH --job-name=ccpo_select
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=08:30:00
#SBATCH --output=logs/slurm_%x_%j.out
#SBATCH --error=logs/slurm_%x_%j.err

set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
cd "$REPO"
source env/modules_trillium.sh
# CUDA build (detected through the NVSHMEM stub): CUDA libraries needed even without a GPU
[[ -e "$REPO/build/solver_bab/libnvshmem_host.so.3" ]] && source env/setup_gpu_env.sh
VENV_PATH="${VENV_PATH:-$HOME/venvs/cccp}"
source "$VENV_PATH/bin/activate"
export OMP_NUM_THREADS=1
OUT="${OUT_DIR:-${SCRATCH:-$REPO/runs}/test_paper_ccpo/selection}"
BIN="$REPO/build/solver_bab/bab_ccpo"
SEL="$REPO/test_paper/ccpo/selection"

python3 -u "$SEL/gen_and_select.py" "$REPO" "$OUT" "$BIN" "$(command -v python3)" \
    --ns 8,10,12,15 --Ns 100,500,1000 --maxc 40 --keep 10 --t_screen 120 --P 100
python3 -u "$SEL/stage2_certify.py" "$OUT" "$BIN" --t2 1800 --P 90 --keep 10
