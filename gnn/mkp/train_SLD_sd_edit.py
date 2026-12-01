"""
train_SLD_sd_edit.py — GNN predicting the multipliers λ of the SLD bound on CC-MKP
(data, graph, model, bound L1(λ), check by subgradient).

Data (produced by collect/mkp/collect_mkp_samples.py):
  instances_n{n}_m{m}_N{N}.txt — one line per instance:
    inst_id, m, n, N, epsilon, opt, c[n], b[N*m] (row-major), A[N*m*n] (row-major)
  nodes_n{n}_m{m}_N{N}.txt — one line per B&B node:
    inst_id, depth, curr_cost, x_mask[n], z_mask[N]   (2 = free)

Graph (one per B&B node):
  - Nodes: pairs (free scenario i_idx, free item k_idx), N_z * n_g nodes,
    indexed by i_idx * n_g + k_idx; n_fixed_z1 = scenarios already forced to z=1.
  - Features: 7m + 5 per node (cost, weights, ratios, Dantzig rank, residual
    capacity, statistics per scenario and per item).
  - Edges: item varies (clique per scenario, weight 1/n_g); scenario varies
    (star centered on scenario 0, weight 1 — «sd_edit» graph).
  - Context: [depth, frac_fixed, tightest, curr_cost, epsilon, n_fixed_z1/N,
    log(n_g), log(N_z), N_z/n_g].
  - Target: minimize the bound L1(λ).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import importlib, sys
_pyg_data_mod = importlib.import_module("torch_geometric.data")
pyg_data = _pyg_data_mod
DataLoader = importlib.import_module("torch_geometric.loader").DataLoader
from torch_geometric.nn import GatedGraphConv
from torch_geometric.nn import global_mean_pool, global_max_pool

# ── C++ B&B solver (optional, Python fallback if missing) ────────────────────
import importlib.util as _ilu, pathlib as _pl
_bnb_spec = _ilu.spec_from_file_location(
    "bnb_solver", _pl.Path(__file__).parent / "bnb_solver.py"
)
try:
    _bnb_mod = _ilu.module_from_spec(_bnb_spec)
    _bnb_spec.loader.exec_module(_bnb_mod)
    _cpp_solve_zeta_batch = _bnb_mod.solve_zeta_batch
    _USE_CPP_BNB = True
    print("[bnb_solver] C++ B&B chargé (solve_zeta_batch)", file=sys.stderr)
except Exception as _e:
    _cpp_solve_zeta_batch = None
    _USE_CPP_BNB = False
    print(f"[bnb_solver] fallback Python B&B ({_e})", file=sys.stderr)


# ─────────────────────────────────────────────────────────────────────────────
# Loading of the instances
# ─────────────────────────────────────────────────────────────────────────────

def load_instances(instances_file: str | Path) -> dict[int, dict]:
    """
    Reads instances_n{n}.txt and returns a dict {inst_id: {n,m,N,c,b,A,opt}}.
    b  : ndarray (N, m)
    A  : ndarray (N, m, n)
    c  : ndarray (n,)
    """
    instances: dict[int, dict] = {}
    with open(instances_file) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            vals = [float(x) for x in line.split(",")]

            inst_id = int(vals[0])
            m       = int(vals[1])
            n       = int(vals[2])
            N       = int(vals[3])
            epsilon = vals[4]
            opt     = vals[5]

            c = np.array(vals[6 : 6 + n], dtype=np.float32)

            off = 6 + n
            b = np.array(vals[off : off + N * m], dtype=np.float32).reshape(N, m)

            off += N * m
            A = np.array(vals[off : off + N * m * n], dtype=np.float32).reshape(N, m, n)

            instances[inst_id] = {
                "n": n, "m": m, "N": N,
                "epsilon": epsilon, "opt": opt,
                "c": c, "b": b, "A": A,
            }
    return instances


# ─────────────────────────────────────────────────────────────────────────────
# Graph construction for a B&B node
# ─────────────────────────────────────────────────────────────────────────────

def build_graph(inst: dict, node_rec: dict) -> Optional[pyg_data.Data]:
    """
    Builds a torch_geometric graph from an instance and the state of an
    SLD B&B node.

    Must accept a single node_rec format:

    Format B — new (nodes_n10+ in train_sld/, 5+n+N fields):
      x_mask[k] ∈ {0,1,2} : 0=fixed_0, 1=fixed_1, 2=free
      z_mask[i] ∈ {0,1,2} : 0=fixed_0, 1=fixed_1, 2=free
      b_res[N, m]          : recomputed from instances + x_mask
      → free_z = indices where z_mask == 2
      → n_fixed_z1 = count(z_mask == 1)

    Nodes: N_z × n_g pairs (free scenario, active item).
    Features (7m + 5): see the module header.
    Edges: item_varies (clique per scenario, weight 1/n_g);
           scenario_varies (star centered on scenario 0, weight 1, not a clique).

    Returns None if n_g == 0 or N_z == 0.
    """
    n, m, N  = inst["n"], inst["m"], inst["N"]
    c, b, A  = inst["c"], inst["b"], inst["A"]
    x_mask   = node_rec["x_mask"]   # (n,)  int8
    b_res    = node_rec["b_res"]    # (N, m)  float32

    z_mask = node_rec.get("z_mask", None)   # present only in format B

    if z_mask is not None:
        # ── Format B : x_mask ternaire, z_mask explicite ──────────────────────
        active_x   = np.where(x_mask == 2)[0]   # free items (neither fixed_0 nor fixed_1)
        free_z     = np.where(z_mask == 2)[0]
        n_fixed_z1 = int((z_mask == 1).sum())
    else:
        # ── Format A: binary x_mask, free_z derived from b_res ────────────────
        active_x   = np.where(x_mask == 0)[0]   # not fixed to 1
        free_z     = np.where(np.all(b_res >= -1e-9, axis=1))[0]
        n_fixed_z1 = N - len(free_z)

    n_g = len(active_x)
    N_z = len(free_z)
    if n_g == 0 or N_z == 0:
        return None

    # ── Submatrices: free scenarios × active items ────────────────────────────
    b_res_z = b_res[free_z, :]                       # (N_z, m)
    A_g     = A[np.ix_(free_z, range(m), active_x)]  # (N_z, m, n_g)
    c_g     = c[active_x]                            # (n_g,)
    b_z     = b[free_z, :]                           # (N_z, m)

    curr_cost   = node_rec["curr_cost"]
    c_scale     = max(float(curr_cost) + float(c_g.sum()), 1.0)
    b_orig_safe = np.maximum(b_z, 1e-9)

    # ── Node features (N_z * n_g, 5m + 3) ────────────────────────────────────
    c_2d = np.broadcast_to(c_g[None, :], (N_z, n_g))   # (N_z, n_g)

    A_T    = A_g.transpose(0, 2, 1).copy()              # (N_z, n_g, m)
    bres_T = b_res_z[:, np.newaxis, :]                  # (N_z, 1, m)

    f_c    = c_2d[:, :, None] / c_scale                                        # (N_z, n_g, 1)
    f_A    = A_T / b_orig_safe[:, np.newaxis, :]                               # (N_z, n_g, m)
    f_frac = np.minimum(
        A_T / np.maximum(np.broadcast_to(bres_T, (N_z, n_g, m)), 1e-9),
        10.0)                                                                    # (N_z, n_g, m) clipped at 10
    f_eff  = np.log1p(
        (c_2d[:, :, None] / c_scale) / np.maximum(f_A, 1e-9))                 # (N_z, n_g, m) log(1+eff)

    eff_dantzig  = c_g[None, None, :] / np.maximum(A_g, 1e-9)                 # (N_z, m, n_g)
    dantzig_rank = (
        np.argsort(np.argsort(-eff_dantzig, axis=2), axis=2)
        / max(n_g - 1, 1)
    ).astype(np.float32)                                                        # (N_z, m, n_g)
    f_rank = dantzig_rank.transpose(0, 2, 1).copy()                            # (N_z, n_g, m)

    cap_frac = b_res_z / np.maximum(b_z, 1e-9)                                # (N_z, m)
    f_cap    = np.broadcast_to(cap_frac[:, None, :], (N_z, n_g, m)).copy()    # (N_z, n_g, m)

    # Scenario-level features: min and mean of cap_frac over the constraints j.
    # Same value for all items k of the same scenario i → the head can
    # differentiate the λ per scenario without relying on message passing.
    scen_min_cap  = cap_frac.min(axis=1)                                        # (N_z,)
    scen_mean_cap = cap_frac.mean(axis=1)                                       # (N_z,)
    f_scen_min  = np.broadcast_to(
        scen_min_cap[:, None, None],  (N_z, n_g, 1)).copy()                    # (N_z, n_g, 1)
    f_scen_mean = np.broadcast_to(
        scen_mean_cap[:, None, None], (N_z, n_g, 1)).copy()                    # (N_z, n_g, 1)

    # Item-level features: mean and standard deviation of f_A over the scenarios i.
    # Capture the "universal difficulty" of item k in constraint j,
    # independently of the current scenario.
    f_A_mean_scen = np.broadcast_to(
        f_A.mean(axis=0)[None, :, :], (N_z, n_g, m)).copy()                   # (N_z, n_g, m)
    f_A_std_scen  = np.broadcast_to(
        f_A.std(axis=0)[None, :, :],  (N_z, n_g, m)).copy()                   # (N_z, n_g, m)

    # Scenario-level features: std and saturation count of cap_frac over j.
    # Characterize "how hard this scenario is to cover",
    # key information for the selection y* in the SLD bound.
    cap_std_scen = cap_frac.std(axis=1)                                        # (N_z,)
    cap_sat_scen = (cap_frac < 0.1).sum(axis=1).astype(np.float32) / m        # (N_z,) normalized ∈[0,1]
    f_cap_std_scen = np.broadcast_to(
        cap_std_scen[:, None, None], (N_z, n_g, 1)).copy()                    # (N_z, n_g, 1)
    f_cap_sat_scen = np.broadcast_to(
        cap_sat_scen[:, None, None], (N_z, n_g, 1)).copy()                    # (N_z, n_g, 1)

    X = np.concatenate(
        [f_c, f_A, f_frac, f_eff, f_rank, f_cap,
         f_scen_min, f_scen_mean,
         f_A_mean_scen, f_A_std_scen,
         f_cap_std_scen, f_cap_sat_scen], axis=-1
    ).reshape(-1, 7 * m + 5).astype(np.float32)                                # (N_z*n_g, 7m+5)

    # ── Edges (vectorized) ────────────────────────────────────────────────────
    i_all = np.arange(N_z, dtype=np.int64)
    k_all = np.arange(n_g, dtype=np.int64)

    # 1. Item varies (same scenario i_idx): weight 1/n_g
    ki, kj   = np.triu_indices(n_g, k=1)
    i_rep    = np.repeat(i_all, len(ki))
    ki_rep   = np.tile(ki, N_z);  kj_rep = np.tile(kj, N_z)
    src1_a   = i_rep * n_g + ki_rep;  src1_b = i_rep * n_g + kj_rep
    src1     = np.concatenate([src1_a, src1_b])
    dst1     = np.concatenate([src1_b, src1_a])
    w1       = np.full(len(src1), 1.0 / n_g, dtype=np.float32)

    # 2. Scenario varies (same item k_idx): STAR, NOT a clique — each
    #    scenario i>0 is only linked to the reference scenario i=0. Weight 1,
    #    not 1/N_z: a single link to the center, not an average over N_z-1 neighbors.
    ii       = np.arange(1, N_z, dtype=np.int64)          # "spoke" scenarios
    k_rep    = np.repeat(k_all, len(ii))
    ii_rep   = np.tile(ii, n_g)
    src2_a   = 0 * n_g + k_rep;   src2_b = ii_rep * n_g + k_rep   # ancre → rayon
    src2     = np.concatenate([src2_a, src2_b])
    dst2     = np.concatenate([src2_b, src2_a])                  # bidirectionnel
    w2       = np.full(len(src2), 1.0, dtype=np.float32)

    edge_index  = torch.tensor(
        np.stack([np.concatenate([src1, src2]), np.concatenate([dst1, dst2])]),
        dtype=torch.long)
    edge_weight = torch.tensor(np.concatenate([w1, w2]), dtype=torch.float32)

    # ── Context (graph-level features) ────────────────────────────────────────
    depth_norm     = float(node_rec["depth"]) / max(n, 1)
    frac_fixed     = 1.0 - n_g / n
    curr_cost_norm = float(curr_cost) / c_scale
    tightest       = float(np.min(cap_frac))

    context = torch.tensor(
        [depth_norm, frac_fixed, tightest, curr_cost_norm,
         float(inst["epsilon"]), n_fixed_z1 / N,
         float(np.log(n_g)), float(np.log(N_z)), float(N_z) / float(n_g)],
        dtype=torch.float32)

    return pyg_data.Data(
        x             = torch.from_numpy(X),
        edge_index    = edge_index,
        edge_weight   = edge_weight,
        context       = context,
        opt           = torch.tensor(float(inst["opt"]), dtype=torch.float32),
        curr_cost_raw = torch.tensor(float(curr_cost), dtype=torch.float32),
        c_scale       = torch.tensor(c_scale, dtype=torch.float32),
        n_g           = n_g,
        N             = N,
        N_z           = N_z,
        m             = m,
        n_fixed_z1    = n_fixed_z1,
        epsilon       = torch.tensor(float(inst["epsilon"]), dtype=torch.float32),
        # Matrices for the computation of L1(λ) — free scenarios only
        A_g     = torch.from_numpy(A_g.copy()),       # (N_z, m, n_g)
        b_res_g = torch.from_numpy(b_res_z.copy()),   # (N_z, m)
        c_g     = torch.from_numpy(c_g.copy()),       # (n_g,)
    )


# ─────────────────────────────────────────────────────────────────────────────
# Loading of the complete dataset
# ─────────────────────────────────────────────────────────────────────────────

def load_dataset(
    instances_file: str | Path,
    nodes_file: str | Path,
    max_graphs: Optional[int] = None,
) -> list[pyg_data.Data]:
    """
    Loads all B&B node states as PyG graphs.

    Detects the format automatically:
      Format A (old, 4+n+N*m fields):
        inst_id, depth, curr_cost, violated_count, fix_ones[n], b_res[N*m]
      Format B (5+n+N fields, bab_mkp_gecode_collect):
        inst_id, depth, curr_cost, ub_node, incumbent, x_mask[n]{0/1/2}, z_mask[N]{0/1/2}
      Format C (3+n+N fields, bab_mkp_gecode_base_collect):
        inst_id, depth, curr_cost, x_mask[n]{0/1/2}, z_mask[N]{0/1/2}
    """
    instances = load_instances(instances_file)
    graphs: list[pyg_data.Data] = []
    skipped = 0

    with open(nodes_file) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            vals = [float(x) for x in line.split(",")]
            inst_id   = int(vals[0])
            depth     = int(vals[1])
            curr_cost = vals[2]

            if inst_id not in instances:
                skipped += 1
                continue

            inst = instances[inst_id]
            n, m, N = inst["n"], inst["m"], inst["N"]

            n_fmt_A = 4 + n + N * m
            n_fmt_B = 5 + n + N
            n_fmt_C = 3 + n + N

            if len(vals) == n_fmt_C:
                # ── Format C : sans ub_node/incumbent (collect_gecode_base) ──────
                x_mask = np.array(vals[3 : 3 + n], dtype=np.int8)
                z_mask = np.array(vals[3 + n : 3 + n + N], dtype=np.int8)
                fixed_to_1 = np.where(x_mask == 1)[0]
                b_res = inst["b"].copy()
                if len(fixed_to_1):
                    b_res -= inst["A"][:, :, fixed_to_1].sum(axis=2)
                node_rec = {
                    "depth":     depth,
                    "curr_cost": curr_cost,
                    "x_mask":    x_mask,
                    "z_mask":    z_mask,
                    "b_res":     b_res,
                }
            elif len(vals) >= n_fmt_B and len(vals) < n_fmt_A:
                # ── Format B: ternary x_mask + z_mask, b_res to rebuild ──
                x_mask = np.array(vals[5 : 5 + n], dtype=np.int8)
                z_mask = np.array(vals[5 + n : 5 + n + N], dtype=np.int8)
                fixed_to_1 = np.where(x_mask == 1)[0]
                b_res = inst["b"].copy()
                if len(fixed_to_1):
                    b_res -= inst["A"][:, :, fixed_to_1].sum(axis=2)
                node_rec = {
                    "depth":     depth,
                    "curr_cost": curr_cost,
                    "x_mask":    x_mask,
                    "z_mask":    z_mask,
                    "b_res":     b_res,
                }
            elif len(vals) >= n_fmt_A:
                # ── Format A : fix_ones binaire + b_res explicite ─────────────
                x_mask = np.array(vals[4 : 4 + n], dtype=np.int8)
                b_res  = np.array(vals[4 + n : 4 + n + N * m],
                                  dtype=np.float32).reshape(N, m)
                node_rec = {
                    "depth":     depth,
                    "curr_cost": curr_cost,
                    "x_mask":    x_mask,
                    "b_res":     b_res,
                }
            else:
                skipped += 1
                continue

            g = build_graph(inst, node_rec)
            if g is not None:
                g.inst_id = torch.tensor(inst_id, dtype=torch.long)
                graphs.append(g)
            else:
                skipped += 1

            if max_graphs and len(graphs) >= max_graphs:
                break

    print(f"[load_dataset] {len(graphs)} graphes chargés, {skipped} ignorés")
    return graphs


# ─────────────────────────────────────────────────────────────────────────────
# Chargement brut (sans construction PyG) + datasets lazy/eager
# ─────────────────────────────────────────────────────────────────────────────

def load_raw_nodes(
    instances_file: str | Path,
    nodes_file: str | Path,
    max_records: Optional[int] = None,
) -> tuple[dict, list]:
    """
    Parses instances + nodes without building the PyG graphs.
    Supports Format B (5+n+N) and Format C (3+n+N, bab_mkp_gecode_base).
    Returns (instances_dict, raw_records).
    """
    instances = load_instances(instances_file)
    records: list[dict] = []
    skipped = 0

    with open(nodes_file) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            vals = [float(x) for x in line.split(",")]
            inst_id   = int(vals[0])
            depth     = int(vals[1])
            curr_cost = vals[2]

            if inst_id not in instances:
                skipped += 1
                continue

            inst = instances[inst_id]
            n, N = inst["n"], inst["N"]

            n_fmt_B = 5 + n + N
            n_fmt_C = 3 + n + N

            if len(vals) == n_fmt_C:
                x_mask = np.array(vals[3 : 3 + n], dtype=np.int8)
                z_mask = np.array(vals[3 + n : 3 + n + N], dtype=np.int8)
            elif len(vals) >= n_fmt_B:
                x_mask = np.array(vals[5 : 5 + n], dtype=np.int8)
                z_mask = np.array(vals[5 + n : 5 + n + N], dtype=np.int8)
            else:
                skipped += 1
                continue

            if (x_mask == 2).sum() == 0 or (z_mask == 2).sum() == 0:
                skipped += 1
                continue

            records.append({
                "inst_id":   inst_id,
                "depth":     depth,
                "curr_cost": curr_cost,
                "x_mask":    x_mask,
                "z_mask":    z_mask,
            })
            if max_records and len(records) >= max_records:
                break

    print(f"[load_raw_nodes] {len(records)} enregistrements chargés, {skipped} ignorés")
    return instances, records


class LazyGraphDataset(torch.utils.data.Dataset):
    """PyTorch dataset that builds the PyG graphs on the fly."""

    def __init__(self, instances: dict, raw_records: list):
        self.instances   = instances
        self.raw_records = raw_records

    def __len__(self) -> int:
        return len(self.raw_records)

    def __getitem__(self, idx: int) -> pyg_data.Data:
        rec  = self.raw_records[idx]
        inst = self.instances[rec["inst_id"]]

        x_mask     = rec["x_mask"]
        fixed_to_1 = np.where(x_mask == 1)[0]
        b_res      = inst["b"].copy()
        if len(fixed_to_1):
            b_res -= inst["A"][:, :, fixed_to_1].sum(axis=2)

        node_rec = {
            "depth":     rec["depth"],
            "curr_cost": rec["curr_cost"],
            "x_mask":    x_mask,
            "z_mask":    rec["z_mask"],
            "b_res":     b_res,
        }

        g = build_graph(inst, node_rec)
        if g is None:
            raise ValueError(
                f"build_graph a retourné None pour inst_id={rec['inst_id']} "
                f"depth={rec['depth']} — ce record aurait dû être filtré."
            )
        g.inst_id = torch.tensor(rec["inst_id"], dtype=torch.long)
        if "n_orig" in rec:
            g.n_orig = torch.tensor(rec["n_orig"], dtype=torch.long)
        return g

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def inst_ids(self) -> list[int]:
        return [rec["inst_id"] for rec in self.raw_records]

    def filter_by_inst_ids(self, ids_set: set) -> "LazyGraphDataset":
        filtered = [rec for rec in self.raw_records if rec["inst_id"] in ids_set]
        return LazyGraphDataset(self.instances, filtered)

    def subset(self, start: int, stop: int) -> "LazyGraphDataset":
        return LazyGraphDataset(self.instances, self.raw_records[start:stop])

    def sample(self, n: int, rng: np.random.Generator) -> "LazyGraphDataset":
        n = min(n, len(self))
        idx = rng.choice(len(self), n, replace=False)
        return LazyGraphDataset(self.instances, [self.raw_records[i] for i in idx])


class EagerGraphDataset:
    """Builds all PyG graphs in memory at startup."""

    def __init__(self, lazy: LazyGraphDataset):
        self.graphs:    list = []
        self._inst_ids: list = []
        self._depths:   list = []
        n_skip = 0
        for i in range(len(lazy)):
            try:
                g = lazy[i]
            except Exception:
                n_skip += 1
                continue
            self.graphs.append(g)
            rec = lazy.raw_records[i]
            self._inst_ids.append(rec["inst_id"])
            self._depths.append(rec["depth"])
        if n_skip:
            print(f"  {n_skip} enregistrements ignorés (build_graph=None)", flush=True)

    @classmethod
    def _make(cls, graphs, inst_ids, depths):
        obj = cls.__new__(cls)
        obj.graphs     = list(graphs)
        obj._inst_ids  = list(inst_ids)
        obj._depths    = list(depths)
        return obj

    def __len__(self):          return len(self.graphs)
    def __getitem__(self, idx): return self.graphs[idx]
    def inst_ids(self):         return self._inst_ids

    def filter_by_inst_ids(self, ids_set):
        triples = [(g, i, d) for g, i, d in
                   zip(self.graphs, self._inst_ids, self._depths)
                   if i in ids_set]
        if not triples:
            return EagerGraphDataset._make([], [], [])
        gs, ids, ds = zip(*triples)
        return EagerGraphDataset._make(gs, ids, ds)


# ─────────────────────────────────────────────────────────────────────────────
# GNN model
# ─────────────────────────────────────────────────────────────────────────────

class GNN(nn.Module):
    """
    Predicts λ[i,k] ∈ R per node (free scenario i, active item k).

    Architecture (7m+5 node features, 9-dim context, optional max_pool):
      embed      : X(7m+5) → hidden → ReLU → hidden → ReLU → LayerNorm
      conv1      : GatedGraphConv(hidden, 2 it.) + LayerNorm
      conv2      : GatedGraphConv(hidden, 2 it.) + LayerNorm + skip(h1)
      proj       : hidden → 4h → ReLU → 2h                    → h_v
      item pool  : node → item k [mean] (+ [max] if use_max_pool) → h_item_k
      scen pool  : node → scenario i [mean] (+ [max] if use_max_pool) → h_scen_i
      graph pool : scenario → graph [mean] → g_pool (2h)
      norm_ctx   : LayerNorm on the 9 context features (computed once)
      head       : [h_v | h_item_k | h_scen_i | g_pool | ctx] → h → ReLU → h → ReLU → 1

    `h_item_k` = mean
    (+max) of `h_v` over the N_z scenarios, for a fixed item k — size n_g,
    independent of N, a direct analogue of the consensus `x̄_k` of the subgradient
    update (`verify_sld`: `lam[i] += step*(x_bar - xi)`), which the head
    did not represent explicitly before it was added.

    `h_scen_i` is kept: an isolated test removing both
    g_pool AND h_scen_i degraded the quality of the bound
    despite an ICC closer to the target — a sign that h_scen_i, although
    redundant in information with `h_v` (already seen through the
    item_varies edges), acts as a useful optimization shortcut for a fixed
    epoch budget. `g_pool` is kept as well: a richer head
    (nothing removed, only h_item_k added to the original architecture) does
    at least as well — an earlier ablation had shown that g_pool alone
    differentiated neither scenarios nor items, but removing it together with
    h_scen_i had degraded the bound, hence caution: nothing more is
    removed, things are only added.

    Parameters:
      m (int)             : number of constraints (determines NODE_DIM = 7m+5)
      hidden              : dimension of the hidden layers (default 64)
      use_max_pool (bool) : if True, item/scen pool = [mean | max]
    """
    CONTEXT_DIM = 9  # [depth, frac_fixed, tightest, curr_cost, epsilon, n_fixed_z1/N, log(n_g), log(N_z), N_z/n_g]

    def __init__(self, m: int = 2, hidden: int = 64,
                 use_max_pool: bool = False):
        super().__init__()
        self.m            = m
        self.hidden       = hidden
        self.use_max_pool = use_max_pool
        node_dim    = 7 * m + 5

        self.embed = nn.Sequential(
            nn.Linear(node_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden),   nn.ReLU(),
        )
        self.norm_embed = nn.LayerNorm(hidden)
        self.conv1 = GatedGraphConv(hidden, num_layers=2)
        self.norm1 = nn.LayerNorm(hidden)
        self.conv2 = GatedGraphConv(hidden, num_layers=2)
        self.norm2 = nn.LayerNorm(hidden)
        self.proj  = nn.Sequential(
            nn.Linear(hidden, 4 * hidden), nn.ReLU(),
            nn.Linear(4 * hidden, 2 * hidden),
        )
        self.norm_ctx = nn.LayerNorm(self.CONTEXT_DIM)
        # item / scen pool: 2h each (mean only) or 4h (mean+max)
        item_pool_dim = 4 * hidden if use_max_pool else 2 * hidden
        scen_pool_dim = 4 * hidden if use_max_pool else 2 * hidden

        # h_v(2h) + h_item_k(item_pool_dim) + h_scen_i(scen_pool_dim) + g_pool(2h) + ctx(9)
        head_in = 2 * hidden + item_pool_dim + scen_pool_dim + 2 * hidden + self.CONTEXT_DIM
        self.head = nn.Sequential(
            nn.Linear(head_in, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden),  nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, data: pyg_data.Data, return_hidden: bool = False):
        x, ei, ew = data.x, data.edge_index, data.edge_weight
        batch = getattr(data, "batch", None)
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        n_v      = x.size(0)
        dev      = x.device
        n_graphs = int(batch.max().item()) + 1

        # ── Normalized context (once — reused by the head) ──────────────────────
        ctx = data.context
        if ctx.dim() == 1:
            ctx = ctx.unsqueeze(0)
        ctx_norm = self.norm_ctx(ctx)                                  # (1 or B, 9)

        # ── Message passing ───────────────────────────────────────────────────
        h_embed = self.norm_embed(self.embed(x))
        h = h_embed
        h1  = self.norm1(self.conv1(h,  ei, ew))
        h2  = self.norm2(self.conv2(h1, ei, ew)) + h1
        h_v = self.proj(h2)                                        # (V, 2h)

        # ── Item-consensus (x̄_k) and scenario (h_scen_i) pooling ──────────────
        # Nodes ordered i_idx*n_g + k_idx; n_g consecutive nodes = one scenario, so
        # k_idx = local_idx % n_g identifies the item independently of the scenario,
        # and i_idx = local_idx // n_g identifies the scenario independently of
        # the item. NB: assumes a uniform n_g over the batch (assumption already made
        # by the older scenario pooling — not a new limitation).
        n_g = data.n_g if isinstance(data.n_g, int) else int(data.n_g.item())

        counts   = torch.bincount(batch, minlength=n_graphs)
        node_off = torch.zeros(n_graphs, dtype=torch.long, device=dev)
        node_off[1:] = counts[:-1].cumsum(0)
        local_idx = torch.arange(n_v, dtype=torch.long, device=dev) - node_off[batch]

        item_off   = torch.arange(n_graphs, device=dev) * n_g
        item_batch = item_off[batch] + (local_idx % n_g)            # (V,)

        h_item_mean = global_mean_pool(h_v, item_batch)               # (Σ n_g, 2h)
        if self.use_max_pool:
            h_item_max = global_max_pool(h_v, item_batch)          # (Σ n_g, 2h)
            h_item = torch.cat([h_item_mean, h_item_max], dim=-1)  # (Σ n_g, 4h)
        else:
            h_item = h_item_mean                                    # (Σ n_g, 2h)
        h_item_exp = h_item[item_batch]                            # (V, 2h or 4h)

        n_scen_per = counts // n_g
        scen_off   = torch.zeros(n_graphs, dtype=torch.long, device=dev)
        scen_off[1:] = n_scen_per[:-1].cumsum(0)
        scen_batch = scen_off[batch] + local_idx // n_g            # (V,)

        h_scen_mean = global_mean_pool(h_v, scen_batch)              # (Σ N_z, 2h)
        if self.use_max_pool:
            h_scen_max = global_max_pool(h_v, scen_batch)         # (Σ N_z, 2h)
            h_scen = torch.cat([h_scen_mean, h_scen_max], dim=-1) # (Σ N_z, 4h)
        else:
            h_scen = h_scen_mean                                   # (Σ N_z, 2h)
        h_scen_exp = h_scen[scen_batch]                            # (V, 2h or 4h)

        ctx_exp = ctx_norm[batch]                                          # (V, 9)

        g_pool  = global_mean_pool(h_v, batch)                        # (B, 2h)
        g_exp   = g_pool[batch]                                            # (V, 2h)

        cat     = torch.cat([h_v, h_item_exp, h_scen_exp, g_exp, ctx_exp], dim=-1)
        h_out   = self.head(cat).squeeze(-1)

        lam = h_out * data.c_scale / float(data.N)
        if return_hidden:
            # Diagnostic only (pooling bottleneck): h_v (per node),
            # h_item_mean (per item), h_scen_mean (per scenario), before the max concat.
            extra = {"x": x, "h_embed": h, "h1": h1, "h2": h2,
                     "h_v": h_v, "h_item_mean": h_item_mean, "item_batch": item_batch,
                     "h_scen_mean": h_scen_mean, "scen_batch": scen_batch,
                     "g_pool": g_pool, "h_out": h_out}
            return lam, extra
        return lam


# ─────────────────────────────────────────────────────────────────────────────
# Solveur knapsack multi-dimensionnel exact (B&B)
# ─────────────────────────────────────────────────────────────────────────────

def _solve_zeta_multi_bb(
    cost: np.ndarray,   # (n_g,) Lagrangian costs
    A_i:  np.ndarray,   # (m, n_g) constraint matrix of scenario i
    b_i:  np.ndarray,   # (m,) residual capacities
) -> tuple[float, np.ndarray]:
    """
    Knapsack 0/1 multi-dimensionnel exact par Branch & Bound.
    Port de mkp_problem_bnb.cpp.

    max cost^T x  s.t.  A_i x ≤ b_i,  x ∈ {0,1}^n_g
    Retourne (valeur_optimale, x* ∈ {0,1}^n_g).
    """
    n_g = len(cost)
    m   = len(b_i)
    x_out    = np.zeros(n_g, dtype=np.float32)
    val_free = 0.0

    active = []
    for k in range(n_g):
        if cost[k] <= 0.0:
            continue
        if np.all(A_i[:, k] < 1e-9):
            x_out[k] = 1.0
            val_free += cost[k]
        else:
            active.append(k)

    if not active:
        return val_free, x_out

    na = len(active)

    def surrogate(k):
        w = sum(A_i[j, k] / b_i[j] for j in range(m) if b_i[j] > 1e-12)
        return cost[k] / w if w > 1e-12 else 1e18

    active.sort(key=surrogate, reverse=True)

    p     = np.array([cost[k] for k in active], dtype=np.float64)
    A_act = np.array([[A_i[j, k] for k in active] for j in range(m)],
                     dtype=np.float64)

    sort_j = []
    for j in range(m):
        eff = [p[ki] / A_act[j, ki] if A_act[j, ki] > 1e-12 else 1e18
               for ki in range(na)]
        sort_j.append(sorted(range(na), key=lambda x, e=eff: -e[x]))

    best   = [val_free]
    best_x = [np.zeros(na, dtype=bool)]
    cur_x  = np.zeros(na, dtype=bool)

    def lp_bound_j(j, idx, rem_j, cur_val):
        v, r = cur_val, rem_j
        for ki in sort_j[j]:
            if ki < idx:
                continue
            a = A_act[j, ki]
            if a < 1e-12:
                v += p[ki]
            elif a <= r + 1e-12:
                v += p[ki]; r -= a
            else:
                v += p[ki] * r / a; break
        return v

    def upper_bound(idx, rem_b, cur_val):
        ub = 1e30
        for j in range(m):
            ub = min(ub, lp_bound_j(j, idx, rem_b[j], cur_val))
        return ub

    def bb(idx, rem_b, cur_val):
        if upper_bound(idx, rem_b, cur_val) <= best[0] + 1e-9:
            return
        if idx == na:
            if cur_val > best[0] + 1e-9:
                best[0] = cur_val
                best_x[0] = cur_x.copy()
            return
        feasible = all(A_act[j, idx] <= rem_b[j] + 1e-12 for j in range(m))
        if feasible:
            for j in range(m): rem_b[j] -= A_act[j, idx]
            cur_x[idx] = True
            bb(idx + 1, rem_b, cur_val + p[idx])
            cur_x[idx] = False
            for j in range(m): rem_b[j] += A_act[j, idx]
        bb(idx + 1, rem_b, cur_val)

    bb(0, b_i.copy().astype(np.float64), val_free)

    for ki, k in enumerate(active):
        if best_x[0][ki]:
            x_out[k] = 1.0

    return best[0], x_out


# ─────────────────────────────────────────────────────────────────────────────
# Bound L1(λ) — differentiable implementation of SLD
# ─────────────────────────────────────────────────────────────────────────────

def lagrangian_sld(lam: torch.Tensor, data: pyg_data.Data) -> torch.Tensor:
    """
    Computes L1(λ) over the free scenarios, differentiable in λ.

    lam     : (N_z*n_g,) or (N_z, n_g) — raw output of the GNN
    data    : graph with A_g (N_z, m, n_g), b_res_g (N_z, m), c_g (n_g,),
              N (total scenarios), N_z (free scenarios), n_fixed_z1

    Algorithm (envelope theorem):
      1. cost_i[k] = c[k] + λ_ik / p_i − Λ_sum[k]   (p_i = 1/N)
      2. θ_i = Σ max(0, cost_i[k])
      3. ζ_i = multidimensional knapsack B&B (detach)
      4. Δ_i = max(0, θ_i − ζ_i)
      5. required_prob = max(0, (1-ε) - n_fixed_z1/N)
      6. y* = greedy selection among the N_z free scenarios (detach)
      7. L1 ≈ p Σ_i θ_i(λ) − p Σ_i y*_i Δ_i(λ)   linear in λ
    """
    N_z        = data.N_z
    n_g        = data.n_g
    N          = data.N
    n_fixed_z1 = data.n_fixed_z1
    dev        = lam.device

    lam_2d  = lam.view(N_z, n_g)

    A_g     = data.A_g.to(dev)      # (N_z, m, n_g)
    b_res_g = data.b_res_g.to(dev)  # (N_z, m)
    c_g     = data.c_g.to(dev)      # (n_g,)
    epsilon = data.epsilon.item()

    p_unif = 1.0 / N   # probability of each scenario (over the total N)

    # (A) Λ_sum = Σ_i λ_i   (over the N_z free scenarios)
    Lambda_sum = lam_2d.sum(dim=0)                              # (n_g,)

    # (B) cost_i[k] = c[k] + λ_ik/p_i − Λ_sum[k]
    cost = c_g.unsqueeze(0) + lam_2d / p_unif - Lambda_sum.unsqueeze(0)  # (N_z, n_g)

    # ── Subproblems (outside the computation graph) ───────────────────────────
    cost_np = cost.detach().cpu().numpy()
    A_np    = A_g.cpu().numpy()
    bres_np = b_res_g.cpu().numpy()

    x_theta_np = (cost_np > 0).astype(np.float32)

    if _USE_CPP_BNB:
        x_zeta_np = _cpp_solve_zeta_batch(
            cost_np.astype(np.float64),
            A_np.astype(np.float64),
            bres_np.astype(np.float64),
        )
    else:
        x_zeta_np = np.zeros_like(x_theta_np)
        for i in range(N_z):
            _, xz = _solve_zeta_multi_bb(cost_np[i], A_np[i], bres_np[i])
            x_zeta_np[i] = xz

    # (C) Δ_i and greedy y*
    theta_np = np.sum(np.maximum(cost_np, 0.0), axis=1)
    zeta_np  = np.sum(cost_np * x_zeta_np, axis=1)
    Delta_np = np.maximum(0.0, theta_np - zeta_np)

    required_prob = max(0.0, (1.0 - epsilon) - n_fixed_z1 * p_unif)
    order   = np.argsort(Delta_np)
    y_star  = np.zeros(N_z, dtype=np.float32)
    cumprob = 0.0
    for idx in order:
        if required_prob <= 0.0:
            break
        y_star[idx] = 1.0
        cumprob += p_unif
        if cumprob >= required_prob - 1e-9:
            break

    # (D) L1 linear in λ at fixed x*, y*
    x_theta_t = torch.tensor(x_theta_np, device=dev)
    x_zeta_t  = torch.tensor(x_zeta_np,  device=dev)
    y_star_t  = torch.tensor(y_star,     device=dev)

    theta_lam = (cost * x_theta_t).sum(dim=1)
    delta_lam = (cost * (x_theta_t - x_zeta_t)).sum(dim=1)

    L1_theta = (p_unif * theta_lam).sum()
    val_lam  = (p_unif * y_star_t * delta_lam).sum()
    return L1_theta - val_lam


# ─────────────────────────────────────────────────────────────────────────────
# Check by a pure Python subgradient — port of sld_solver.cpp
# ─────────────────────────────────────────────────────────────────────────────

def verify_sld(
    data: pyg_data.Data,
    T: int = 200,
    precision: float | None = None,
    patience:  int | None   = None,
    lam_init:  np.ndarray | None = None,
    return_n_iters: bool = False,
    return_lam: bool = False,
    history_out: list | None = None,
) -> float | tuple:
    """
    Reproduces the sld_solver.cpp algorithm in pure Python (step 1/√(t+1))
    and returns the best L1 seen.

    lam_init: (N_z, n_g) float64; None = cold start λ=0.
    history_out: if given, the value of `best` (best L1 seen up to and including
        iteration t) is appended to it at each iteration —
        allows tracing the full trajectory without calling the function again
        with increasing T. Pass patience/precision as None/None to disable
        early stopping if the trajectory up to T is wanted.
    """
    N_z        = data.N_z
    n_g        = data.n_g
    N          = data.N
    n_fixed_z1 = data.n_fixed_z1
    epsilon    = data.epsilon.item()
    A_np       = data.A_g.numpy()      # (N_z, m, n_g)
    b_np       = data.b_res_g.numpy()  # (N_z, m)
    c_np       = data.c_g.numpy()      # (n_g,)

    p_unif        = 1.0 / N
    required_prob = max(0.0, (1.0 - epsilon) - n_fixed_z1 * p_unif)

    lam = (lam_init.copy() if lam_init is not None
           else np.zeros((N_z, n_g), dtype=np.float64))

    best       = np.inf
    best_lam   = lam.copy()
    no_improve = 0
    n_iters    = T

    for t in range(T):
        Lsum = lam.sum(axis=0)
        cost = c_np + lam / p_unif - Lsum               # (N_z, n_g)

        x_theta    = (cost > 0).astype(np.float64)
        theta_vals = np.sum(np.maximum(cost, 0), axis=1)

        if _USE_CPP_BNB:
            x_zeta = _cpp_solve_zeta_batch(
                cost.astype(np.float64),
                A_np.astype(np.float64),
                b_np.astype(np.float64),
            ).astype(np.float64)
        else:
            x_zeta = np.zeros_like(x_theta)
            for i in range(N_z):
                _, xz = _solve_zeta_multi_bb(
                    cost[i].astype(np.float32),
                    A_np[i].astype(np.float32),
                    b_np[i].astype(np.float32))
                x_zeta[i] = xz.astype(np.float64)

        zeta_vals = np.sum(cost * x_zeta, axis=1)
        Delta     = np.maximum(0.0, theta_vals - zeta_vals)

        order   = np.argsort(Delta)
        y_star  = np.zeros(N_z)
        cumprob = 0.0
        for idx in order:
            if required_prob <= 0.0:
                break
            y_star[idx] = 1.0
            cumprob += p_unif
            if cumprob >= required_prob - 1e-9:
                break

        L1 = p_unif * theta_vals.sum() - p_unif * (y_star * Delta).sum()

        if L1 < best - (precision or 0.0):
            best = L1; best_lam = lam.copy(); no_improve = 0
        else:
            no_improve += 1
        if history_out is not None:
            history_out.append(best)
        if patience is not None and precision is not None and no_improve >= patience:
            n_iters = t + 1
            break

        x_bar = np.zeros(n_g)
        for i in range(N_z):
            xi = x_zeta[i] if y_star[i] > 0.5 else x_theta[i]
            x_bar += p_unif * xi

        step = 1.0 / np.sqrt(t + 1)

        for i in range(N_z):
            xi = x_zeta[i] if y_star[i] > 0.5 else x_theta[i]
            lam[i] += step * (x_bar - xi)

    if return_n_iters and return_lam:
        return best, n_iters, best_lam
    if return_lam:
        return best, best_lam
    if return_n_iters:
        return best, n_iters
    return best


# ─────────────────────────────────────────────────────────────────────────────
# Overfit on one graph — validation of the architecture
# ─────────────────────────────────────────────────────────────────────────────

def overfit_one_graph(data: pyg_data.Data, n_epochs: int = 1000, lr: float = 1e-3):
    """Trains the GNN on a single graph with the actual SLD bound as loss."""
    device = torch.device("cpu")
    data   = data.to(device)

    model     = GNN(m=data.m).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=n_epochs, eta_min=1e-5)

    opt_val = data.opt.item()
    with torch.no_grad():
        lam0    = torch.zeros(data.N_z * data.n_g)
        l1_init = lagrangian_sld(lam0, data).item()

    print(f"\n{'='*60}")
    print(f"Overfit — n_g={data.n_g}  N_z={data.N_z}  N={data.N}  m={data.m}")
    print(f"  opt={opt_val:.2f}   L1(λ=0)={l1_init:.2f}")
    print(f"  graphe : {data.x.shape[0]} nœuds, {data.edge_index.shape[1]} arêtes")
    print(f"{'='*60}")
    print(f"{'epoch':>6}  {'L1(λ_GNN)':>12}  {'gap_vs_opt%':>12}  {'gap_vs_L1_0%':>13}")

    for epoch in range(1, n_epochs + 1):
        model.train()
        optimizer.zero_grad()
        lam  = model(data)
        loss = lagrangian_sld(lam, data)
        loss.backward()
        optimizer.step()
        scheduler.step()

        if epoch % 50 == 0 or epoch == 1:
            b     = loss.item()
            g_opt = (b - opt_val) / opt_val * 100 if opt_val > 0 else float("nan")
            g_l0  = (b - l1_init) / abs(l1_init) * 100 if l1_init != 0 else float("nan")
            print(f"{epoch:6d}  {b:12.4f}  {g_opt:+11.2f}%  {g_l0:+12.2f}%")

    print(f"{'='*60}")
    print(f"Borne finale : {loss.item():.4f}  (opt={opt_val:.2f}, L1_0={l1_init:.2f})")


# ─────────────────────────────────────────────────────────────────────────────
# Test rapide
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/train_SLD")
    n_val    = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    mode     = sys.argv[3] if len(sys.argv) > 3 else "inspect"

    inst_file  = data_dir / f"instances_n{n_val}.txt"
    nodes_file = data_dir / f"nodes_n{n_val}.txt"

    graphs = load_dataset(inst_file, nodes_file, max_graphs=5)

    for i, g in enumerate(graphs):
        print(
            f"  graph {i:3d} | nodes={g.x.shape[0]:6d} | "
            f"edges={g.edge_index.shape[1]:8d} | "
            f"n_g={g.n_g} N_z={g.N_z}/{g.N} m={g.m} | "
            f"depth={int(g.context[0].item())} | opt={g.opt.item():.2f}"
        )

    if mode in ("verify", "overfit") and graphs:
        g0 = graphs[0]
        lam0    = torch.zeros(g0.N_z * g0.n_g)
        l1_init = lagrangian_sld(lam0, g0).item()
        print(f"\n── Vérification SLD (T=100 itérations subgradient) ──")
        print(f"  L1(λ=0)          : {l1_init:.4f}")
        py_best = verify_sld(g0, T=100)
        print(f"  subgradient T=100 : {py_best:.4f}")
        print(f"  opt               : {g0.opt.item():.4f}")
        print(f"  amélioration      : {(l1_init - py_best) / l1_init * 100:.1f}%")

    if mode == "overfit" and graphs:
        overfit_one_graph(graphs[0])
