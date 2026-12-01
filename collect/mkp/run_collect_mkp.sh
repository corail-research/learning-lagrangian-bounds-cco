#!/bin/bash
# collect/mkp/run_collect_mkp.sh — Collection of the training nodes of the MKP GNN
# (collect_mkp_samples.py, 10 % of the nodes kept) for the grid
# n∈{10,20} × N∈{20,50,100}, m=5, epsilon=0.1: 6 independent array tasks,
# 10 000 instances per cell. Output: data/train_base_s10/.
#
# Restart after exceeding --time: resubmit the same script. Each cell
# has its own seeds_done_n{n}_m{m}_N{N}.txt in $DEST, restored at startup;
# --n_instances is a TOTAL target, so a complete cell does nothing again.
#
# Prerequisite: CPU build (cmake -S . -B build -DGNN_DEVICE=cpu && cmake --build build).
# Submission (adapt --account / --partition to the cluster):
#   sbatch collect/mkp/run_collect_mkp.sh

#SBATCH --account=def-qcappart
#SBATCH --job-name=collect_s10
#SBATCH --output=logs/collect_s10_%A_%a.out
#SBATCH --error=logs/collect_s10_%A_%a.err
#SBATCH --time=13:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --array=0-5

set -euo pipefail

REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
COLLECT_BIN="$REPO/build/solver_bab/bab_mkp_gecode_base_collect"
SCRIPT="$REPO/collect/mkp/collect_mkp_samples.py"

# ── (n, N) from the job array index ──────────────────────────────────────────
N_VALS=(10 10 10 20 20 20)
N_SCENS=(20 50 100 20 50 100)
N_VAL="${N_VALS[$SLURM_ARRAY_TASK_ID]}"
N_SCEN="${N_SCENS[$SLURM_ARRAY_TASK_ID]}"

# Fast local storage (SLURM NVMe, private to this task)
LOCAL_OUTDIR="$SLURM_TMPDIR/train"
LOCAL_STAGING="${LOCAL_OUTDIR}_base"
LOCAL_S10="${LOCAL_OUTDIR}_base_s10"
DEST="$REPO/data/train_base_s10"

echo "======================================================================"
echo "  COLLECT S10 (sampling 10 %, epsilon=0.1) — $(date)"
echo "  Job : ${SLURM_JOB_ID:-local}   Array task : ${SLURM_ARRAY_TASK_ID:-0}"
echo "  Nœud : $(hostname)   n=$N_VAL   N=$N_SCEN"
echo "======================================================================"

# ── Binary check ─────────────────────────────────────────────────────────────
if [[ ! -f "$COLLECT_BIN" ]]; then
    echo "ERREUR : binaire introuvable : $COLLECT_BIN"
    echo "Compiler d'abord : cmake -S . -B build -DGNN_DEVICE=cpu && cmake --build build"
    exit 1
fi
echo "[binaire] Trouvé : $COLLECT_BIN"

# ── Modules ───────────────────────────────────────────────────────────────────
module load python/3.11
module load scipy-stack

# ── Gecode shared libraries (node-local to avoid Lustre throttling)
LOCAL_LIB="$SLURM_TMPDIR/lib"
mkdir -p "$LOCAL_LIB"
cp "$REPO/external/gecode/lib/"*.so* "$LOCAL_LIB/"
export LD_LIBRARY_PATH="$LOCAL_LIB:${LD_LIBRARY_PATH:-}"

# ── Restore existing data (restart after a requeue) ──────────────────────────
mkdir -p "$DEST" "$LOCAL_STAGING" "$LOCAL_S10"
if [[ -n "$(ls -A "$DEST" 2>/dev/null)" ]]; then
    echo "[init] Restauration depuis $DEST ..."
    rsync -a "$DEST/" "$LOCAL_S10/"
fi

# ── Periodic + final sync to permanent storage ───────────────────────────────
do_sync() {
    [[ -d "$LOCAL_S10" ]] || return 0
    rsync -a --append "$LOCAL_S10/" "$DEST/" 2>/dev/null || true
    echo "  [sync] $(date '+%H:%M:%S') → $DEST/"
}
trap 'echo ""; echo "[trap] Sync finale avant sortie..."; do_sync' EXIT
(while true; do sleep 600; do_sync; done) &
SYNC_PID=$!

mkdir -p "$REPO/logs"

# ── Lancement ─────────────────────────────────────────────────────────────────
echo ""
echo "Démarrage collect_mkp_samples.py  n=$N_VAL  N=$N_SCEN ..."
python "$SCRIPT" \
    --n "$N_VAL" --m 5 --N "$N_SCEN" \
    --epsilon 0.1 --max_depth 10 --sample_rate 0.10 \
    --n_instances 10000 \
    --binary "$COLLECT_BIN" --outdir "$LOCAL_OUTDIR"

kill "$SYNC_PID" 2>/dev/null || true

echo ""
echo "======================================================================"
echo "  Terminé — $(date)"
echo "  Résultats : $DEST/"
echo "======================================================================"
