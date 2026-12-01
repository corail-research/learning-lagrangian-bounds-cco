"""
curate_feasible_examples.py — Removes from the training set the residual examples
PROVEN INFEASIBLE (independently of λ).

Why a separate step rather than a silent skip during training
(already in place in train_ccpo_gnn.py): detecting infeasibility costs
a full evaluate_ccpo_lagrangian (zeta_solve on all scenarios) --
a skip repeated at EVERY epoch redoes this computation for nothing on the same
examples, every time. Here it is done ONCE, a clean file is written,
and training never needs to test feasibility again.

Bounded cost: the whole pool is NOT tested (millions of lines per cell) --
candidates are drawn in random order and we stop as soon as the
target `--target_per_cell` of FEASIBLE examples is reached for this
cell (or the pool is exhausted). Roots (depth==0) are tested
like the others (rigor: do not assume their feasibility even if it
is almost guaranteed by construction) but follow their
own quota (`--root_cap_per_cell`, smaller, see root_frac in
train_ccpo_gnn.py).

Usage:
    python3 collect/ccpo/curate_feasible_examples.py --data_dir <dir> \
        --target_per_cell 3000 --root_cap_per_cell 300
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gnn" / "ccpo"))

from ccpo_dataset import load_instances_ccpo, load_nodes_ccpo, reconstruct_residual_instance
from ccpo_lagrangian_autograd import evaluate_ccpo_lagrangian_raw


def discover_cells(data_dir: Path) -> list[tuple[int, int]]:
    cells = []
    for f in sorted(data_dir.glob("instances_n*_N*.txt")):
        stem = f.stem.replace("instances_n", "")
        n, N = stem.split("_N")
        cells.append((int(n), int(N)))
    return cells


def instance_scales(inst) -> tuple[float, float]:
    c_scale = max(float(np.max(np.abs(inst.c_int))) if inst.c_int.size else 1.0, 1.0)
    eligible = np.where(~inst.infeasible)[0]
    if len(eligible) == 0:
        return c_scale, 1.0
    diags = [np.diagonal(inst.Sigma_dense[j]).mean() for j in eligible]
    return c_scale, max(float(np.mean(diags)), 1e-6)


def is_feasible(inst, node) -> bool:
    c_scale, sigma_scale = instance_scales(inst)
    ri = reconstruct_residual_instance(inst, node, c_scale, sigma_scale)
    if ri is None:
        return False  # feuille (n_free=0) -- rien a predire, traitee comme non retenue
    order = np.argsort(-ri.cost_free).astype(np.int32)
    infeasible_u8 = inst.infeasible.astype(np.uint8)
    lam0 = np.zeros((ri.N, ri.n_free), dtype=np.float64)
    _, _, feasible = evaluate_ccpo_lagrangian_raw(
        ri.n_free, ri.N, ri.k_res, ri.Q_res, ri.L, ri.U, inst.min_feas,
        ri.cost_free, ri.Sigma_free, ri.B_res, infeasible_u8, lam0, order, ri.R_ext,
    )
    return feasible


def _write_rec(f, rec) -> None:
    q_mask_str = ",".join(str(v) for v in rec.q_mask)
    f.write(f"{rec.instance_id},{rec.depth},{rec.curr_cost:.6f},{q_mask_str}\n")
    f.flush()


def _load_existing(out_path: Path) -> tuple[int, int, set]:
    """Rereads what is already written (restart after a job interruption) -- (n_roots,
    n_non_roots, keys_already_seen) where a key = (instance_id, depth, curr_cost)
    -- enough in practice to avoid re-testing/duplicating a node
    already kept, even if it is not an absolute uniqueness guarantee."""
    if not out_path.exists():
        return 0, 0, set()
    n_roots = n_non_roots = 0
    seen = set()
    with open(out_path) as f:
        for line in f:
            parts = line.rstrip("\n").split(",")
            inst_id, depth, curr_cost = int(parts[0]), int(parts[1]), parts[2]
            seen.add((inst_id, depth, curr_cost))
            if depth == 0:
                n_roots += 1
            else:
                n_non_roots += 1
    return n_roots, n_non_roots, seen


def curate_cell(data_dir: Path, n: int, N: int, target_per_cell: int,
                 root_cap_per_cell: int, rng: random.Random) -> None:
    inst_path = data_dir / f"instances_n{n}_N{N}.txt"
    nodes_path = data_dir / f"nodes_n{n}_N{N}.txt"
    out_path = data_dir / f"nodes_n{n}_N{N}_feasible.txt"

    n_kept_roots, n_kept_non_root, seen = _load_existing(out_path)
    if n_kept_roots >= root_cap_per_cell and n_kept_non_root >= target_per_cell:
        print(f"n={n} N={N} : deja complet ({n_kept_roots} racines, {n_kept_non_root} "
              f"non-racines) -- rien a faire", flush=True)
        return
    if seen:
        print(f"n={n} N={N} : reprise -- {n_kept_roots} racines, {n_kept_non_root} "
              f"non-racines deja presentes", flush=True)

    instances = load_instances_ccpo(str(inst_path))
    nodes = load_nodes_ccpo(str(nodes_path))
    roots = [r for r in nodes if r.depth == 0 and (r.instance_id, 0, f"{r.curr_cost:.6f}") not in seen]
    non_roots = [r for r in nodes
                 if r.depth != 0 and (r.instance_id, r.depth, f"{r.curr_cost:.6f}") not in seen]
    rng.shuffle(roots)
    rng.shuffle(non_roots)

    # INCREMENTAL writing (append, flush after each line): an interruption does not lose
    # the progress already made.
    out = open(out_path, "a")
    tested_roots = 0
    for rec in roots:
        if n_kept_roots >= root_cap_per_cell:
            break
        tested_roots += 1
        if is_feasible(instances[rec.instance_id], rec):
            _write_rec(out, rec)
            n_kept_roots += 1

    tested_non_root = 0
    for rec in non_roots:
        if n_kept_non_root >= target_per_cell:
            break
        tested_non_root += 1
        if is_feasible(instances[rec.instance_id], rec):
            _write_rec(out, rec)
            n_kept_non_root += 1
        if tested_non_root % 20 == 0:
            print(f"  [n={n} N={N}] {tested_non_root} testes (session), "
                  f"{n_kept_non_root}/{target_per_cell} faisables au total", flush=True)
    out.close()

    print(f"n={n} N={N} : racines {n_kept_roots}/{root_cap_per_cell}, "
          f"non-racines {n_kept_non_root}/{target_per_cell} "
          f"({tested_roots} racines + {tested_non_root} non-racines testees cette session) "
          f"-> {out_path.name}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--target_per_cell", type=int, default=2000)
    ap.add_argument("--root_cap_per_cell", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only_cell", default=None,
                     help="Restreint a une seule cellule 'n,N' (ex. '8,20') -- "
                          "pour paralleliser en lancant un process par cellule.")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    rng = random.Random(args.seed)
    cells = discover_cells(data_dir)
    if args.only_cell:
        n_f, N_f = (int(x) for x in args.only_cell.split(","))
        cells = [c for c in cells if c == (n_f, N_f)]
    for n, N in cells:
        curate_cell(data_dir, n, N, args.target_per_cell, args.root_cap_per_cell, rng)


if __name__ == "__main__":
    main()
