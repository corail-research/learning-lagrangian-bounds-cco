"""
train_DLD_sd_edit.py — GNN predicting the multipliers λ of the DLD bound on CC-MKP
(«sd_edit» graph, model, bound L1(λ), check by subgradient).

DLD solves ζ independently for EACH constraint j: the multiplier has one more
index than for SLD (λ[i,j,k] instead of λ[i,k]), and the graph follows
this structure.

  Nodes: one per triple (free scenario i, constraint j, free item k),
    N_z * m * n_g nodes, indexed by i*(m*n_g) + j*n_g + k (same arithmetic
    on the C++ side, gnn_dld_sd_edit_native_batched.cpp).

  Node features (6):
    [c_k/c_scale, A_ijk, clip(A_ijk/b_res_ij,10), log1p((c_k/c_scale)/A_ijk),
     dantzig_rank, b_res_ij/b_ij]
    dantzig_rank: rank of k by decreasing efficiency c_k/A_ijk within
    (i,j); c_scale = max(curr_cost + Σc_g, 1.0) keeps the inputs of order 1
    whatever the size of the instance.

  Edges (each links nodes that differ along a single axis):
    - item       (i,j fixed, k varies): clique, weight 1/n_g;
    - scenario   (j,k fixed, i varies): star centered at i=0, weight 1
                   (N can exceed 1000, a clique would be prohibitive);
    - constraint (i,k fixed, j varies): star centered at j=0, weight 1.

  Multi-view pooling: node→item, node→scenario, node→constraint, node→graph,
  concatenated with the node and the context in the head.

  Context (9, as in SLD):
    [depth/n, frac_fixed, tightest, curr_cost/c_scale, epsilon,
     n_fixed_1_z/N, log(n_g), log(N_z), N_z/n_g]

  Network: embed → GatedGraphConv×2 (+LayerNorm+skip) → proj → pooling → head
  (same core as SLD; only NODE_DIM and the pooling change).

  Target: minimize the DLD L1(λ). lagrangian_dld() applies the centering of λ
  PER SCENARIO (Σ_j λ[i,j,·] = 0 for each i), the validity condition of the
  bound.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data

# Import only the needed submodule to avoid the conflict
# torch_geometric.datasets → transformers → tensorflow → NumPy 1.x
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
# Loading of the instances (format shared with SLD — unchanged)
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
# Graph construction for a B&B node — core of this file
# ─────────────────────────────────────────────────────────────────────────────

def build_graph(inst: dict, node_rec: dict) -> Optional[pyg_data.Data]:
    """
    Builds a torch_geometric graph for the DLD bound from an
    instance and the state of a B&B node.

    Expected node_rec (same format as train_SLD_sd_edit.py — "Format B"):
      x_mask[k] ∈ {0,1,2} : 0=fixed_0, 1=fixed_1, 2=free
      z_mask[i] ∈ {0,1,2} : 0=fixed_0, 1=fixed_1, 2=free
      b_res[N, m]          : residual capacities, precomputed by the caller
                              (see LazyGraphDataset) from instances + x_mask

    Nodes: N_z * m * n_g triples (free scenario i, constraint j, free item k).
    Features (6): see the module docstring.
    Edges: item=clique(1/n_g), constraint=star@0(1), scenario=star@0(1).
    Context (9): see the module docstring.

    Returns None if n_g == 0 or N_z == 0 (nothing to bound at this node).
    """
    n, m, N  = inst["n"], inst["m"], inst["N"]
    c, b, A  = inst["c"], inst["b"], inst["A"]
    x_mask   = node_rec["x_mask"]   # (n,)  int8
    b_res    = node_rec["b_res"]    # (N, m)  float32
    z_mask   = node_rec["z_mask"]   # (N,)  int8

    active_x   = np.where(x_mask == 2)[0]           # items libres
    free_z     = np.where(z_mask == 2)[0]            # free scenarios
    n_fixed_1_z = int((z_mask == 1).sum())           # scenarios already satisfied (z=1)

    n_g = len(active_x)
    N_z = len(free_z)
    if n_g == 0 or N_z == 0:
        return None

    # ── Submatrices: free scenarios × ALL constraints × free items ──
    b_res_z = b_res[free_z, :]                        # (N_z, m)
    b_z     = b[free_z, :]                             # (N_z, m)
    A_g     = A[np.ix_(free_z, range(m), active_x)]    # (N_z, m, n_g)
    c_g     = c[active_x]                               # (n_g,)

    curr_cost = node_rec["curr_cost"]
    c_scale   = max(float(curr_cost) + float(c_g.sum()), 1.0)

    # ── Node features (N_z * m * n_g, 6) ─────────────────────────────────────
    c_brd    = np.broadcast_to(c_g[None, None, :], (N_z, m, n_g)).astype(np.float32)
    bres_brd = np.broadcast_to(b_res_z[:, :, None], (N_z, m, n_g)).astype(np.float32)
    b_brd    = np.broadcast_to(b_z[:, :, None],     (N_z, m, n_g)).astype(np.float32)

    f_c    = c_brd / c_scale                                                   # normalized profit
    f_A    = A_g.astype(np.float32)                                            # poids brut
    f_frac = np.minimum(A_g / np.maximum(bres_brd, 1e-9), 10.0).astype(np.float32)  # clipped at 10, as in SLD
    f_eff  = np.log1p(f_c / np.maximum(f_A, 1e-9)).astype(np.float32)          # log-stabilized efficiency

    # Normalized Dantzig rank ∈ [0,1]: position of k in the ranking
    # by decreasing efficiency c_k/A_ijk within the pair (i,j). Derived from the
    # data (follows the item under permutation), NOT a raw position — kept.
    eff_dantzig  = c_brd / np.maximum(A_g, 1e-9)
    dantzig_rank = (np.argsort(np.argsort(-eff_dantzig, axis=2), axis=2)
                    / max(n_g - 1, 1)).astype(np.float32)                      # (N_z, m, n_g)

    f_cap = (b_res_z / np.maximum(b_z, 1e-9))                                  # (N_z, m)
    f_cap_brd = np.broadcast_to(f_cap[:, :, None], (N_z, m, n_g)).astype(np.float32)

    X = np.stack([f_c, f_A, f_frac, f_eff, dantzig_rank, f_cap_brd], axis=-1)
    X = X.reshape(-1, 6).astype(np.float32)   # (N_z*m*n_g, 6)

    # ── Edges (vectorized, no Python loop) ───────────────────────────────────
    # Node index: flat(i,j,k) = i*(m*n_g) + j*n_g + k

    # 1. Item varies (i,j fixed): complete CLIQUE, weight 1/n_g — n_g stays
    #    small, not a scalability issue (unlike the 2 other axes).
    ki, kj  = np.triu_indices(n_g, k=1)
    E_k     = len(ki)
    base_ij = (np.repeat(np.arange(N_z, dtype=np.int64), m) * (m * n_g)
               + np.tile(np.arange(m, dtype=np.int64), N_z) * n_g)   # (N_z*m,)
    base_rep = np.repeat(base_ij, E_k)
    ki_rep   = np.tile(ki, N_z * m)
    kj_rep   = np.tile(kj, N_z * m)
    src1 = np.concatenate([base_rep + ki_rep, base_rep + kj_rep])
    dst1 = np.concatenate([base_rep + kj_rep, base_rep + ki_rep])
    w1   = np.full(len(src1), 1.0 / n_g, dtype=np.float32)

    # 2. Constraint varies (i,k fixed): STAR centered at j=0, weight 1 — like
    #    the scenario star of SLD sd_edit, applied here for design
    #    consistency (m is small/fixed: a clique would cost barely more,
    #    see the module docstring).
    i_ik = np.repeat(np.arange(N_z, dtype=np.int64), n_g)   # (N_z*n_g,)
    k_ik = np.tile(np.arange(n_g, dtype=np.int64), N_z)
    anchor_ik = i_ik * (m * n_g) + k_ik                      # j=0 → terme nul
    if m > 1:
        j_spokes  = np.arange(1, m, dtype=np.int64)                       # (m-1,)
        spoke_idx = anchor_ik[:, None] + (j_spokes * n_g)[None, :]       # (N_z*n_g, m-1)
        anchor_rep = np.broadcast_to(anchor_ik[:, None], spoke_idx.shape)
        src2 = np.concatenate([anchor_rep.ravel(), spoke_idx.ravel()])
        dst2 = np.concatenate([spoke_idx.ravel(), anchor_rep.ravel()])
    else:
        src2 = np.empty(0, dtype=np.int64)
        dst2 = np.empty(0, dtype=np.int64)
    w2 = np.full(len(src2), 1.0, dtype=np.float32)

    # 3. Scenario varies (j,k fixed): STAR centered at i=0, weight 1, as in SLD
    #    (potentially large axis, N up to 1000+, a clique would be O(N_z²) there).
    j_jk = np.repeat(np.arange(m, dtype=np.int64), n_g)     # (m*n_g,)
    k_jk = np.tile(np.arange(n_g, dtype=np.int64), m)
    anchor_jk = j_jk * n_g + k_jk                            # i=0 → terme nul
    if N_z > 1:
        i_spokes   = np.arange(1, N_z, dtype=np.int64)                    # (N_z-1,)
        spoke_idx3 = anchor_jk[None, :] + (i_spokes * (m * n_g))[:, None]  # (N_z-1, m*n_g)
        anchor_rep3 = np.broadcast_to(anchor_jk[None, :], spoke_idx3.shape)
        src3 = np.concatenate([anchor_rep3.ravel(), spoke_idx3.ravel()])
        dst3 = np.concatenate([spoke_idx3.ravel(), anchor_rep3.ravel()])
    else:
        src3 = np.empty(0, dtype=np.int64)
        dst3 = np.empty(0, dtype=np.int64)
    w3 = np.full(len(src3), 1.0, dtype=np.float32)

    edge_index  = torch.tensor(
        np.stack([np.concatenate([src1, src2, src3]),
                  np.concatenate([dst1, dst2, dst3])]),
        dtype=torch.long)
    edge_weight = torch.tensor(np.concatenate([w1, w2, w3]), dtype=torch.float32)

    # ── Context (graph-level features, 9 — identical to SLD sd_edit) ──
    depth_norm     = float(node_rec["depth"]) / max(n, 1)
    frac_fixed     = 1.0 - n_g / n
    curr_cost_norm = float(curr_cost) / c_scale
    tightest       = float(np.min(f_cap))

    context = torch.tensor(
        [depth_norm, frac_fixed, tightest, curr_cost_norm,
         float(inst["epsilon"]), n_fixed_1_z / N,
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
        N             = N,       # original N (for p_i = 1/N)
        N_z           = N_z,     # free scenarios in this node
        m             = m,
        n_fixed_1_z   = n_fixed_1_z,
        epsilon       = torch.tensor(float(inst["epsilon"]), dtype=torch.float32),
        # Matrices for the computation of L1(λ) (lagrangian_dld below)
        A_g     = torch.from_numpy(A_g.copy()),      # (N_z, m, n_g)
        b_res_g = torch.from_numpy(b_res_z.copy()),  # (N_z, m)
        c_g     = torch.from_numpy(c_g.copy()),      # (n_g,)
    )


# ─────────────────────────────────────────────────────────────────────────────
# Lazy loading: raw records + on-the-fly dataset
# ─────────────────────────────────────────────────────────────────────────────

def load_raw_nodes(
    instances_file: str | Path,
    nodes_file: str | Path,
    max_records: Optional[int] = None,
) -> tuple[dict, list]:
    """
    Parses instances + nodes without building the PyG graphs.
    Supports Format B (5+n+N) and Format C (3+n+N, bab_mkp_gecode_base) — same
    collection format as SLD; the format of the B&B nodes does not depend on the
    bound used to guide the search during the collection.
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

    def __len__(self):          return len(self.graphs)
    def __getitem__(self, idx): return self.graphs[idx]
    def inst_ids(self):         return self._inst_ids


# ─────────────────────────────────────────────────────────────────────────────
# GNN model — predicts λ[i,j,k] per node (free scenario, constraint, free item)
# ─────────────────────────────────────────────────────────────────────────────

class GNN(nn.Module):
    """
    Predicts λ[i,j,k] ∈ R per node. No softplus at the output (λ ∈ R in DLD,
    as in SLD).

    Architecture (NODE_DIM=6, 9-dim context, optional max_pool):
      embed      : X(6) → hidden → ReLU → hidden → ReLU → LayerNorm
      conv1      : GatedGraphConv(hidden, 2 it.) + LayerNorm
      conv2      : GatedGraphConv(hidden, 2 it.) + LayerNorm + skip(h1)
      proj       : hidden → 4h → ReLU → 2h                         → h_v
      item pool       : node → item k        [mean(+max)] → h_item
      scenario pool   : node → scenario i    [mean(+max)] → h_scen
      constraint pool : node → constraint j  [mean(+max)] → h_constraint  (NEW)
      graph pool      : node → graph         [mean]       → g_pool
      head       : [h_v | h_item | h_scen | h_constraint | g_pool | ctx]
                   → h → ReLU → h → ReLU → 1

    Taken unchanged from train_SLD_sd_edit.py::GNN except NODE_DIM (6, not
    7m+5 — the constraint is no longer flattened into the features) and the addition of
    the pooling view per constraint (direct extension of the multi-view pooling
    of SLD to one more axis). No `m` parameter in the constructor: NODE_DIM
    no longer depends on m (unlike SLD), m only appears at run time
    through data.m to derive the pooling groups.
    """
    NODE_DIM    = 6
    CONTEXT_DIM = 9  # [depth/n, frac_fixed, tightest, curr_cost/c_scale, epsilon, n_fixed_1_z/N, log(n_g), log(N_z), N_z/n_g]

    def __init__(self, hidden: int = 64, use_max_pool: bool = False):
        super().__init__()
        self.hidden       = hidden
        self.use_max_pool = use_max_pool

        self.embed = nn.Sequential(
            nn.Linear(self.NODE_DIM, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden),        nn.ReLU(),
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

        # item / scen / constraint pool: 2h each (mean only) or 4h (mean+max)
        pool_dim = 4 * hidden if use_max_pool else 2 * hidden

        # h_v(2h) + h_item(pool_dim) + h_scen(pool_dim) + h_constraint(pool_dim) + g_pool(2h) + ctx(9)
        head_in = 2 * hidden + 3 * pool_dim + 2 * hidden + self.CONTEXT_DIM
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

        ctx = data.context
        if ctx.dim() == 1:
            ctx = ctx.unsqueeze(0)
        ctx_norm = self.norm_ctx(ctx)                                  # (1 or B, 9)

        # ── Message passing (identical to SLD sd_edit) ─────────────────────
        h_embed = self.norm_embed(self.embed(x))
        h  = h_embed
        h1 = self.norm1(self.conv1(h,  ei, ew))
        h2 = self.norm2(self.conv2(h1, ei, ew)) + h1
        h_v = self.proj(h2)                                            # (V, 2h)

        # ── Pooling groups through index arithmetic ─────────────────────────
        # Nodes ordered i*(m*n_g) + j*n_g + k (scenario major, then
        # constraint, then item) ⇒ at local_idx within its graph:
        #   k = local_idx % n_g
        #   rest = local_idx // n_g  =  i*m + j
        #   j = rest % m
        #   i = rest // m
        # NB: assumes n_g AND m uniform over the batch (m always is in
        # this project — fixed globally; n_g varies per B&B node but is
        # assumed constant within ONE batch, same assumption as SLD).
        n_g = data.n_g if isinstance(data.n_g, int) else int(data.n_g.item())
        m   = data.m   if isinstance(data.m,   int) else int(data.m.item())

        counts   = torch.bincount(batch, minlength=n_graphs)
        node_off = torch.zeros(n_graphs, dtype=torch.long, device=dev)
        node_off[1:] = counts[:-1].cumsum(0)
        local_idx = torch.arange(n_v, dtype=torch.long, device=dev) - node_off[batch]

        # -- item (k) --
        item_off   = torch.arange(n_graphs, device=dev) * n_g
        item_batch = item_off[batch] + (local_idx % n_g)                # (V,)

        # -- contrainte (j) --
        remaining        = local_idx // n_g                             # i*m + j
        constraint_off   = torch.arange(n_graphs, device=dev) * m
        constraint_batch = constraint_off[batch] + (remaining % m)      # (V,)

        # -- scenario (i) --
        n_scen_per = counts // (m * n_g)
        scen_off   = torch.zeros(n_graphs, dtype=torch.long, device=dev)
        scen_off[1:] = n_scen_per[:-1].cumsum(0)
        scen_batch = scen_off[batch] + (remaining // m)                 # (V,)

        def _pool(group_batch):
            h_mean = global_mean_pool(h_v, group_batch)
            if self.use_max_pool:
                h_max = global_max_pool(h_v, group_batch)
                return torch.cat([h_mean, h_max], dim=-1)
            return h_mean

        h_item = _pool(item_batch);             h_item_exp = h_item[item_batch]
        h_scen = _pool(scen_batch);             h_scen_exp = h_scen[scen_batch]
        h_cons = _pool(constraint_batch);       h_cons_exp = h_cons[constraint_batch]

        g_pool = global_mean_pool(h_v, batch)                            # (B, 2h)
        g_exp  = g_pool[batch]                                            # (V, 2h)
        ctx_exp = ctx_norm[batch]                                          # (V, 9)

        cat   = torch.cat([h_v, h_item_exp, h_scen_exp, h_cons_exp, g_exp, ctx_exp], dim=-1)
        h_out = self.head(cat).squeeze(-1)

        # Rescale: the network predicts a normalized quantity of order 1, which is
        # brought back to the actual scale of λ[i,j,k] (whose natural order of
        # magnitude is c_scale * p_ij = c_scale/(N*m), see lagrangian_dld).
        lam = h_out * data.c_scale / (float(data.N) * float(data.m))

        if return_hidden:
            extra = {
                "x": x, "h_embed": h, "h1": h1, "h2": h2, "h_v": h_v,
                "h_item": h_item, "item_batch": item_batch,
                "h_scen": h_scen, "scen_batch": scen_batch,
                "h_cons": h_cons, "constraint_batch": constraint_batch,
                "g_pool": g_pool, "h_out": h_out,
            }
            return lam, extra
        return lam


# ─────────────────────────────────────────────────────────────────────────────
# DLD bound L1(λ)
# ─────────────────────────────────────────────────────────────────────────────

def _solve_zeta_bb(cost: np.ndarray, a_row: np.ndarray, b_j: float):
    """
    Exact 0/1 knapsack by B&B with the Dantzig bound (Python fallback if the
    C++ binary solve_zeta_batch is unavailable).
    Same algorithm as solve_zeta_i_exact_bb in mkp_subproblems.hpp.
    Returns (optimal value, x* ∈ {0,1}^n).
    """
    n = len(cost)
    x = np.zeros(n, dtype=np.float32)
    val_free = 0.0

    items = []
    for k in range(n):
        if a_row[k] < 1e-9:
            if cost[k] > 0.0:
                x[k] = 1.0
                val_free += cost[k]
        elif cost[k] > 0.0:
            items.append(k)

    if not items:
        return val_free, x

    items.sort(key=lambda k: cost[k] / a_row[k], reverse=True)
    best_val = [val_free]
    best_x   = [x.copy()]

    def bound(idx, cap, val):
        b = val
        c = cap
        for kk in items[idx:]:
            if a_row[kk] <= c:
                c -= a_row[kk]; b += cost[kk]
            else:
                b += cost[kk] * c / a_row[kk]
                break
        return b

    def rec(idx, cap, val, chosen):
        if val > best_val[0]:
            best_val[0] = val
            xx = x.copy()
            for kk in chosen:
                xx[kk] = 1.0
            best_x[0] = xx
        if idx == len(items):
            return
        if bound(idx, cap, val) <= best_val[0]:
            return
        k = items[idx]
        if a_row[k] <= cap:
            chosen.append(k)
            rec(idx + 1, cap - a_row[k], val + cost[k], chosen)
            chosen.pop()
        rec(idx + 1, cap, val, chosen)

    rec(0, b_j, val_free, [])
    return best_val[0], best_x[0]


def lagrangian_dld(lam: torch.Tensor, data: pyg_data.Data) -> torch.Tensor:
    """
    Computes L1(λ) over the free scenarios, differentiable in λ.

    lam  : (N_z*m*n_g,) — raw output of the GNN (or any candidate λ)
    data : graph with A_g (N_z, m, n_g), b_res_g (N_z, m), c_g (n_g,)

    Probabilities: p_i = 1/N (original N), p_ij = 1/(N*m).
    Selection threshold: Σ p_i y_i ≥ (1−ε) − n_fixed_1_z/N.

    Algorithm (envelope theorem):
      1. Solve θ and ζ → x*_θ, x*_ζ  [detach]
      2. Greedy selection y*         [detach]
      3. L1 as a linear function of λ at fixed x*, y* → autograd
    """
    N_z = data.N_z
    N   = data.N
    m   = data.m
    n_g = data.n_g
    n_fixed_1_z = data.n_fixed_1_z
    dev = lam.device

    lam_3d = lam.view(N_z, m, n_g)

    A_g     = data.A_g.to(dev)
    b_res_g = data.b_res_g.to(dev)
    c_g     = data.c_g.to(dev)
    epsilon = data.epsilon.item()

    p_unif = 1.0 / N
    inv_m  = 1.0 / m
    p_ij   = p_unif * inv_m

    # Λ_sum_i = Σ_j λ[i,j] — PER SCENARIO (validity condition of the bound)
    Lambda_sum_i = lam_3d.sum(dim=1)                       # (N_z, n_g)

    c_brd = c_g.unsqueeze(0).unsqueeze(0)                  # (1, 1, n_g)
    L_brd = (Lambda_sum_i / p_unif).unsqueeze(1)           # (N_z, 1, n_g)
    cost  = c_brd + lam_3d / p_ij - L_brd                 # (N_z, m, n_g)

    cost_np = cost.detach().cpu().numpy()
    A_np    = A_g.cpu().numpy()
    bres_np = b_res_g.cpu().numpy()

    x_theta_np = (cost_np > 0).astype(np.float32)

    if _USE_CPP_BNB:
        x_zeta_np = _cpp_solve_zeta_batch(
            cost_np.reshape(N_z * m, n_g),
            A_np.reshape(N_z * m, 1, n_g),
            bres_np.reshape(N_z * m, 1),
        ).reshape(N_z, m, n_g)
    else:
        x_zeta_np = np.zeros_like(x_theta_np)
        for i in range(N_z):
            for j in range(m):
                _, x_z = _solve_zeta_bb(cost_np[i, j], A_np[i, j], bres_np[i, j])
                x_zeta_np[i, j] = x_z

    theta_np = np.sum(np.maximum(cost_np, 0.0), axis=2)   # (N_z, m)
    zeta_np  = np.sum(cost_np * x_zeta_np,      axis=2)   # (N_z, m)
    Delta_np = np.maximum(0.0, theta_np - zeta_np).mean(axis=1)  # (N_z,)

    required_prob = max(0.0, (1.0 - epsilon) - n_fixed_1_z * p_unif)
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

    x_theta_t = torch.tensor(x_theta_np, device=dev)
    x_zeta_t  = torch.tensor(x_zeta_np,  device=dev)
    y_star_t  = torch.tensor(y_star,     device=dev)      # (N_z,)

    theta_lam = (cost * x_theta_t).sum(dim=2)                       # (N_z, m)
    delta_lam = (cost * (x_theta_t - x_zeta_t)).sum(dim=2)         # (N_z, m)

    L1_theta = p_ij * theta_lam.sum()
    val_lam  = (p_unif * inv_m * y_star_t.unsqueeze(1) * delta_lam).sum()
    return L1_theta - val_lam


def verify_dld(
    data: pyg_data.Data,
    T: int = 500,
    precision: float | None = None,
    patience: int | None = None,
    lam_init: np.ndarray | None = None,
    return_n_iters: bool = False,
    return_lam: bool = False,
) -> float | tuple:
    """
    Independent reference: reproduces the algorithm of the DLD solver
    (subgradient 1/√(t+1)) in pure Python and returns the best L1 seen.
    Used to check that the GNN converges to a bound at least as good,
    and (return_lam=True) to generate λ* targets for the supervised warm-up
    (see train_scaled_DLD_sd_edit.py::warmup_on_roots, same use as
    verify_sld in train_SLD_sd_edit.py).

    lam_init: (N_z, m, n_g) float64; None = cold start λ=0.
    """
    N_z = data.N_z
    N   = data.N
    m   = data.m
    n_g = data.n_g
    n_fixed_1_z = data.n_fixed_1_z
    epsilon   = data.epsilon.item()
    A_np      = data.A_g.numpy()     # (N_z, m, n_g)
    b_np      = data.b_res_g.numpy() # (N_z, m)
    c_np      = data.c_g.numpy()     # (n_g,)

    p_unif = 1.0 / N
    inv_m  = 1.0 / m
    p_ij   = p_unif * inv_m
    required_prob = max(0.0, (1.0 - epsilon) - n_fixed_1_z * p_unif)

    lam = lam_init.copy() if lam_init is not None else np.zeros((N_z, m, n_g), dtype=np.float64)
    best     = np.inf
    best_lam = lam.copy()
    no_improve = 0
    n_iters = T

    for t in range(T):
        Lsum_i = lam.sum(axis=1)                                # (N_z, n_g)
        cost = c_np + lam / p_ij - (Lsum_i / p_unif)[:, None, :]  # (N_z, m, n_g)

        x_theta = (cost > 0).astype(np.float64)

        # Batched through the C++ solver when available (see lagrangian_dld) —
        # without this path, T iterations x N_z*m subproblems in pure Python B&B
        # become prohibitive as soon as N_z or m grows a little.
        if _USE_CPP_BNB:
            x_zeta = _cpp_solve_zeta_batch(
                cost.reshape(N_z * m, n_g).astype(np.float64),
                A_np.reshape(N_z * m, 1, n_g).astype(np.float64),
                b_np.reshape(N_z * m, 1).astype(np.float64),
            ).reshape(N_z, m, n_g).astype(np.float64)
        else:
            x_zeta = np.zeros((N_z, m, n_g), dtype=np.float64)
            for i in range(N_z):
                for j in range(m):
                    _, xz = _solve_zeta_bb(cost[i, j].astype(np.float32),
                                           A_np[i, j].astype(np.float32),
                                           float(b_np[i, j]))
                    x_zeta[i, j] = xz

        theta_vals = np.sum(np.maximum(cost, 0.0), axis=2)    # (N_z, m)
        delta_ij   = np.maximum(0.0, theta_vals - np.sum(cost * x_zeta, axis=2))
        Delta      = delta_ij.mean(axis=1)                     # (N_z,)

        order  = np.argsort(Delta)
        y_star = np.zeros(N_z); cumprob = 0.0
        for idx in order:
            if required_prob <= 0.0:
                break
            y_star[idx] = 1.0; cumprob += p_unif
            if cumprob >= required_prob - 1e-9: break

        val = np.sum(p_unif * y_star * Delta)
        L1  = p_ij * theta_vals.sum() - val
        if L1 < best - (precision or 0.0):
            best = L1
            best_lam = lam.copy()
            no_improve = 0
        else:
            no_improve += 1
        if patience is not None and precision is not None and no_improve >= patience:
            n_iters = t + 1
            break

        active = y_star > 0.5
        x_bar  = np.zeros(n_g)
        for i in range(N_z):
            for j in range(m):
                x_bar += p_ij * (x_zeta[i, j] if active[i] else x_theta[i, j])

        step = 1.0 / np.sqrt(t + 1)
        for i in range(N_z):
            for j in range(m):
                xij = x_zeta[i, j] if active[i] else x_theta[i, j]
                lam[i, j] += step * (x_bar - xij)

    if return_n_iters and return_lam:
        return best, n_iters, best_lam
    if return_lam:
        return best, best_lam
    if return_n_iters:
        return best, n_iters
    return best


def overfit_one_graph(data: pyg_data.Data, n_epochs: int = 1000, lr: float = 1e-3):
    """
    Architecture sanity check: trains the GNN on a single graph with the
    actual DLD bound as loss. Must converge to ≤ L1(λ=0), otherwise
    the architecture (graph/pooling/head) has a problem even before moving
    to multi-instance training.
    """
    device = torch.device("cpu")
    data   = data.to(device)

    model     = GNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=n_epochs, eta_min=1e-5)

    opt_val = data.opt.item()
    with torch.no_grad():
        lam0    = torch.zeros(data.N_z * data.m * data.n_g)
        l1_init = lagrangian_dld(lam0, data).item()

    print(f"\n{'='*60}")
    print(f"Overfit — n_g={data.n_g}  N_z={data.N_z}/{data.N}  m={data.m}")
    print(f"  opt={opt_val:.2f}   L1(λ=0)={l1_init:.2f}")
    print(f"  graphe : {data.x.shape[0]} nœuds, {data.edge_index.shape[1]} arêtes")
    print(f"{'='*60}")
    print(f"{'epoch':>6}  {'L1(λ_GNN)':>12}  {'gap_vs_opt%':>12}  {'gap_vs_L1_0%':>13}")

    for epoch in range(1, n_epochs + 1):
        model.train()
        optimizer.zero_grad()
        lam  = model(data)
        loss = lagrangian_dld(lam, data)
        loss.backward()
        optimizer.step()
        scheduler.step()

        if epoch % 10 == 0 or epoch == 1:
            b     = loss.item()
            g_opt = (b - opt_val) / opt_val * 100
            g_l0  = (b - l1_init) / l1_init * 100
            print(f"{epoch:6d}  {b:12.4f}  {g_opt:+11.2f}%  {g_l0:+12.2f}%")

    print(f"{'='*60}")
    print(f"Borne finale : {loss.item():.4f}  (opt={opt_val:.2f}, L1_0={l1_init:.2f})")


# ─────────────────────────────────────────────────────────────────────────────
# Test rapide / smoke-test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/train_DLD")
    n_val    = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    mode     = sys.argv[3] if len(sys.argv) > 3 else "inspect"

    inst_file  = data_dir / f"instances_n{n_val}.txt"
    nodes_file = data_dir / f"nodes_n{n_val}.txt"

    instances, records = load_raw_nodes(inst_file, nodes_file, max_records=5)
    lazy = LazyGraphDataset(instances, records)

    graphs = []
    for i in range(len(lazy)):
        try:
            graphs.append(lazy[i])
        except ValueError as e:
            print(f"  [skip] {e}")

    for i, g in enumerate(graphs):
        print(
            f"  graph {i:3d} | nodes={g.x.shape[0]:6d} | "
            f"edges={g.edge_index.shape[1]:8d} | "
            f"n_g={g.n_g} N_z={g.N_z}/{g.N} m={g.m} | "
            f"depth={int(g.context[0].item() * max(g.n_g,1))} | opt={g.opt.item():.2f}"
        )

    if mode in ("verify", "overfit") and graphs:
        g0 = graphs[0]
        lam0    = torch.zeros(g0.N_z * g0.m * g0.n_g)
        l1_init = lagrangian_dld(lam0, g0).item()
        print(f"\n── Vérification DLD (T=100 itérations subgradient) ──")
        print(f"  L1(λ=0)          : {l1_init:.4f}")
        py_best = verify_dld(g0, T=100)
        print(f"  subgradient T=100 : {py_best:.4f}")
        print(f"  opt               : {g0.opt.item():.4f}")
        print(f"  amélioration      : {(l1_init - py_best) / l1_init * 100:.1f}%")

    if mode == "overfit" and graphs:
        overfit_one_graph(graphs[0], n_epochs=500)
