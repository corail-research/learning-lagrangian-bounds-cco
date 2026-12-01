"""
ccpo_graph.py — Construction of the CCPO graph used as GNN input.

On the pattern of gnn/mkp/gnn_sd_edit_native.cpp (MKP), "sd_edit" topology:
one node per pair (free scenario j, free asset i), asset-asset clique per
scenario, scenario-scenario star centered on a reference scenario
(instead of a complete clique -- O(n_g·N) edges instead of O(n_g·N²)).

Adapted to CCPO (no `m` dimension as in MKP -- a single quadratic constraint
per scenario): the
features replace the `m` columns of MKP (A_ijk/b, efficiency, Dantzig
rank per dimension...) by features drawn from the risk structure
specific to CCPO (Σ_j[i][i], correlations with the other assets, tightness of the
residual budget). No access to β_j/σ_f,j (deliberate choice, see
ccpo_sld.hpp: the dense submatrix remains the only source of truth) --
everything is computed from the dense Σ_j, as zeta_solve already does.

As in MKP: no raw index/rank (k/n_g, i/N) -- "arbitrary ranks
break permutation invariance". Only a DERIVED rank (return/risk
ratio, see branch_order in gecode_bab_ccpo.hpp) is included.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch_geometric.data import Data

NODE_DIM = 10  # see build_node_features (10th feature: R_ext, see the cross-term correction)
CONTEXT_DIM = 11
NODE_DIM_V2 = 26  # see build_node_features_v2 (CCMKP-style aggregates)
NODE_DIM_V3 = 28  # see build_node_features_v3 (normalizations aligned with CCMKP)

# Edge weighting modes (MUST match ccpo_graph_cpp.hpp::EdgeMode and
# the edge_mode attribute of the scripted module): 0 = none (weight 1), 1 = Σ_ab/σ
# (ablation D, Python only), 2 = CCMKP-style (clique 1/n_free, star 1).
EDGE_MODES = {"none": 0, "sigma": 1, "mkp": 2}


def node_dim_for(feat_version: int) -> int:
    return {1: NODE_DIM, 2: NODE_DIM_V2, 3: NODE_DIM_V3}[feat_version]


@dataclass
class CCPOResidualInstance:
    """Residual subproblem passed to the graph builder (same quantities
    as those computed in CCPOSpaceSLD::more() on the C++ side -- see
    gecode_bab_ccpo.hpp)."""

    n_free: int
    N: int
    k_res: int
    Q_res: int
    L: int
    U: int
    cost_free: np.ndarray       # (n_free,) -- current Lagrangian cost (WITH λ, not cost_base alone)
    Sigma_free: np.ndarray      # (N, n_free, n_free) dense per scenario
    B_res: np.ndarray           # (N,) residual budget per scenario
    R_ext: np.ndarray           # (N, n_free) -- external linear correction per scenario
                                 # (fixed×free cross term, see ccpo_sld.hpp
                                 # / CCPOSpaceSLD::d_full) -- zeros at the root.
    infeasible: np.ndarray      # (N,) bool -- presolve, scenarios never eligible
    depth: int                  # number of q variables already fixed (0 = root)
    n_total: int                # n of the complete instance (not n_free)
    frac_fixed_active: float    # fraction of assets already fixed ACTIVE (fixed_count_active/n_total)
    cost_fixed: float           # profit already fixed (fp_running)
    c_scale: float              # cost normalization scale (e.g. S_c of the instance)
    sigma_scale: float          # risk normalization scale (e.g. Sigma_bar*S of the instance)
    epsilon: float              # ε of the chance constraint
    B_orig: float = 0.0         # budget de risque D'ORIGINE (avant fixations) -- features v3 seulement


def _dantzig_like_rank(cost_free: np.ndarray, risk_proxy: np.ndarray) -> np.ndarray:
    """Decreasing rank of the cost/risk ratio, normalized to [0,1] -- analogue
    of the dantzig_rank of MKP (never a raw index, always a DERIVED rank)."""
    n = len(cost_free)
    ratio = cost_free / np.maximum(risk_proxy, 1e-9)
    order = np.argsort(-ratio)
    rank = np.empty(n)
    rank[order] = np.arange(n) / max(1, n - 1)
    return rank


def build_node_features(inst: CCPOResidualInstance) -> np.ndarray:
    """Returns an (N_eligible * n_free, NODE_DIM) array -- one node per
    pair (ELIGIBLE scenario j, free asset i). Presolve-infeasible scenarios
    have no node (never passed to zeta_solve)."""
    n_free, N = inst.n_free, inst.N
    eligible = np.where(~inst.infeasible)[0]
    n_elig = len(eligible)

    diag = np.diagonal(inst.Sigma_free, axis1=1, axis2=2)  # (N, n_free) -- Σ_j[i][i]
    row_sum = inst.Sigma_free.sum(axis=2) - diag           # (N, n_free) -- Σ_{k≠i} Σ_j[i][k]
    row_sq_sum = (inst.Sigma_free**2).sum(axis=2) - diag**2
    denom = max(1, n_free - 1)
    corr_mean = row_sum / denom
    corr_var = np.maximum(row_sq_sum / denom - corr_mean**2, 0.0)
    corr_std = np.sqrt(corr_var)

    dantzig = _dantzig_like_rank(inst.cost_free, np.mean(diag, axis=0) + 1e-9)

    diag_mean_over_scen = diag.mean(axis=0)   # (n_free,) -- stability of the idiosyncratic risk
    diag_std_over_scen = diag.std(axis=0)

    feats = np.zeros((n_elig * n_free, NODE_DIM), dtype=np.float32)
    row = 0
    for j in eligible:
        f_c = inst.cost_free / inst.c_scale
        f_diag = diag[j] / inst.sigma_scale
        f_diag_over_bres = diag[j] / max(inst.B_res[j], 1e-9)
        f_corr_mean = corr_mean[j] / inst.sigma_scale
        f_corr_std = corr_std[j] / inst.sigma_scale
        f_dantzig = dantzig
        f_diag_mean_scen = diag_mean_over_scen / inst.sigma_scale
        f_diag_std_scen = diag_std_over_scen / inst.sigma_scale
        f_bres_tension = np.full(n_free, inst.B_res[j] / max(inst.sigma_scale * inst.Q_res**2, 1e-9))
        # Fixed×free cross term (see ccpo_sld.hpp): zero at the root,
        # indicates how much the constraint of THIS asset, for THIS scenario, has
        # been shifted by the assets already fixed active by the enclosing tree.
        f_r_ext = inst.R_ext[j] / max(inst.sigma_scale * inst.U, 1e-9)

        feats[row:row + n_free, 0] = f_c
        feats[row:row + n_free, 1] = f_diag
        feats[row:row + n_free, 2] = f_diag_over_bres
        feats[row:row + n_free, 3] = f_corr_mean
        feats[row:row + n_free, 4] = f_corr_std
        feats[row:row + n_free, 5] = f_dantzig
        feats[row:row + n_free, 6] = f_diag_mean_scen
        feats[row:row + n_free, 7] = f_diag_std_scen
        feats[row:row + n_free, 8] = f_bres_tension
        feats[row:row + n_free, 9] = f_r_ext
        row += n_free

    return feats


def _rank_desc_stable(x: np.ndarray) -> np.ndarray:
    """Decreasing rank normalized to [0,1], ties broken by increasing
    index (STABLE sort -- identical to std::stable_sort on the C++ side)."""
    n = len(x)
    order = np.argsort(-x, kind="stable")
    rank = np.empty(n)
    rank[order] = np.arange(n) / max(1, n - 1)
    return rank


def _pop_std(x: np.ndarray, axis: int) -> np.ndarray:
    """Population standard deviation (ddof=0), TWO PASSES (same formula as the C++)."""
    m = x.mean(axis=axis, keepdims=True)
    return np.sqrt(((x - m) ** 2).mean(axis=axis))


def build_node_features_v2(inst: CCPOResidualInstance) -> np.ndarray:
    """v2 features (NODE_DIM_V2 = 26), one node per (ELIGIBLE scenario j, free asset i).
    All statistics over the scenarios are taken over the ELIGIBLE ones only
    (fix F3). Normalized quantities, permutation invariant (no index).

    Notation: d_ji = Σ_j[i][i], cm_ji / cs_ji = mean / standard deviation of Σ_j[i][k≠i]
    (as in v1), q_max = max(min(U, Q_res), 0) (maximum number of lots of an asset at the node),
    r_ji = min(q_max² d_ji / max(B_res_j, 1e-9), 10): share of the residual risk budget
    consumed by asset i ALONE at q_max lots (analogue of A/b_res in MKP, clipped at 10 as
    f_frac). Without q_max² (v1, col. 2) the ratio had a median of ~4e-3: ill-conditioned.
    Saturation (col. 13): q_max² d_ji > B_res_j (the asset alone at q_max saturates the budget).

      0  c_i / c_scale                         13 frac_i(q_max² d_ji > B_res_j) [scenario]
      1  d_ji / σ                              14 mean_{a≠b} Σ_j[a][b] / σ     [scenario]
      2  r_ji                                  15 std_{a≠b} Σ_j[a][b]/σ        [scenario]
      3  cm_ji / σ                             16 std_i d_ji / σ               [scenario]
      4  cs_ji / σ                             17 mean_E cm_·i / σ             [asset]
      5  global rank c_i / mean_E d_·i         18 std_E cm_·i / σ              [asset]
      6  mean_E d_·i / σ         [asset]       19 mean_E cs_·i / σ             [asset]
      7  std_E d_·i / σ          [asset]       20 std_E cs_·i / σ              [asset]
      8  B_res_j / (σ Q_res²)    [scenario]    21 mean_E r_·i                  [asset]
      9  R_ext_ji / (σ U)                      22 std_E r_·i                   [asset]
      10 min_i r_ji              [scenario]    23 mean_E R_ext_·i / (σU)       [asset]
      11 mean_i r_ji             [scenario]    24 std_E R_ext_·i / (σU)        [asset]
      12 std_i r_ji              [scenario]    25 rank of c_i / d_ji within scenario j
    """
    n_free = inst.n_free
    eligible = np.where(~inst.infeasible)[0]
    n_elig = len(eligible)
    feats = np.zeros((n_elig * n_free, NODE_DIM_V2), dtype=np.float32)
    if n_elig == 0:
        return feats
    sig = inst.sigma_scale
    S = inst.Sigma_free[eligible]                          # (E, n, n)
    B = inst.B_res[eligible]                               # (E,)
    Rx = inst.R_ext[eligible] / max(sig * inst.U, 1e-9)    # (E, n)

    d = np.diagonal(S, axis1=1, axis2=2).copy()            # (E, n)
    denom = max(1, n_free - 1)
    row_sum = S.sum(axis=2) - d
    row_sq = (S ** 2).sum(axis=2) - d ** 2
    cm = row_sum / denom
    cs = np.sqrt(np.maximum(row_sq / denom - cm ** 2, 0.0))
    qm2 = float(max(min(inst.U, inst.Q_res), 0)) ** 2
    r = np.minimum(qm2 * d / np.maximum(B, 1e-9)[:, None], 10.0)

    # Off-diagonal per scenario (n(n-1) entries, both directions).
    if n_free > 1:
        off = ~np.eye(n_free, dtype=bool)
        offv = S[:, off]                                   # (E, n(n-1))
        off_mean = offv.mean(axis=1)
        off_std = _pop_std(offv, axis=1)
    else:
        off_mean = np.zeros(n_elig)
        off_std = np.zeros(n_elig)

    d_mean_E = d.mean(axis=0)
    dantzig = _rank_desc_stable(inst.cost_free / np.maximum(d_mean_E + 1e-9, 1e-9))

    per_asset = [d_mean_E / sig, _pop_std(d, 0) / sig,
                 cm.mean(axis=0) / sig, _pop_std(cm, 0) / sig,
                 cs.mean(axis=0) / sig, _pop_std(cs, 0) / sig,
                 r.mean(axis=0), _pop_std(r, 0),
                 Rx.mean(axis=0), _pop_std(Rx, 0)]

    f = feats.reshape(n_elig, n_free, NODE_DIM_V2)
    f[:, :, 0] = inst.cost_free[None, :] / inst.c_scale
    f[:, :, 1] = d / sig
    f[:, :, 2] = r
    f[:, :, 3] = cm / sig
    f[:, :, 4] = cs / sig
    f[:, :, 5] = dantzig[None, :]
    f[:, :, 6] = per_asset[0][None, :]
    f[:, :, 7] = per_asset[1][None, :]
    f[:, :, 8] = (B / max(sig * inst.Q_res ** 2, 1e-9))[:, None]
    f[:, :, 9] = Rx
    f[:, :, 10] = r.min(axis=1)[:, None]
    f[:, :, 11] = r.mean(axis=1)[:, None]
    f[:, :, 12] = _pop_std(r, 1)[:, None]
    f[:, :, 13] = (qm2 * d > B[:, None]).mean(axis=1)[:, None]
    f[:, :, 14] = (off_mean / sig)[:, None]
    f[:, :, 15] = (off_std / sig)[:, None]
    f[:, :, 16] = (_pop_std(d, 1) / sig)[:, None]
    for c, v in zip(range(17, 25), per_asset[2:]):
        f[:, :, c] = v[None, :]
    for s in range(n_elig):
        f[s, :, 25] = _rank_desc_stable(inst.cost_free / np.maximum(d[s], 1e-9))
    return feats


def build_node_features_v3(inst: CCPOResidualInstance) -> np.ndarray:
    """v3 features (NODE_DIM_V3 = 28): v2 with the normalizations of CCMKP
    (gnn/mkp/train_SLD_sd_edit.py::build_graph). Risk unit = ORIGINAL budget
    B (MKP: original A/b) instead of σ (global mean of the variances).
    With a_ji = U² d_ji / B (share of the original budget consumed by asset i alone
    at U lots, analogue of f_A = A/b; U fixed like b, hence independent of the node):

      0  c_i / c_scale                          14 U²·mean_{a≠b} Σ_j[a][b] / B    [scenario]
      1  a_ji                                   15 U²·std_{a≠b} Σ_j[a][b] / B     [scenario]
      2  r_ji = min(q_max² d_ji/B_res_j, 10)    16 std_i a_ji                     [scenario]
      3  U² cm_ji / B                           17 mean_E U² cm_·i / B            [asset]
      4  U² cs_ji / B                           18 std_E U² cm_·i / B             [asset]
      5  global rank c_i / mean_E d_·i          19 mean_E U² cs_·i / B            [asset]
      6  mean_E a_·i             [asset]        20 std_E U² cs_·i / B             [asset]
      7  std_E a_·i              [asset]        21 mean_E r_·i                    [asset]
      8  B_res_j / B   (= MKP f_cap)            22 std_E r_·i                     [asset]
      9  U·R_ext_ji / B                         23 mean_E U·R_ext_·i / B          [asset]
      10 min_i r_ji              [scenario]     24 std_E U·R_ext_·i / B           [asset]
      11 mean_i r_ji             [scenario]     25 rank of c_i / d_ji within scenario j
      12 std_i r_ji              [scenario]     26 log1p((c_i/c_scale) / a_ji)  (= MKP f_eff)
      13 frac_i(q_max² d_ji > B_res_j)          27 1[B_res_j / B < 0.1]  (= MKP cap_sat) [scenario]

    Columns 2, 5, 10-13, 21-22, 25: identical to v2. MUST stay identical to
    ccpo_graph_cpp.hpp::build_node_features_v3_cpp."""
    n_free = inst.n_free
    eligible = np.where(~inst.infeasible)[0]
    n_elig = len(eligible)
    feats = np.zeros((n_elig * n_free, NODE_DIM_V3), dtype=np.float32)
    if n_elig == 0:
        return feats
    B0 = max(float(inst.B_orig), 1e-9)
    u2b = float(inst.U) ** 2 / B0
    S = inst.Sigma_free[eligible]                          # (E, n, n)
    B = inst.B_res[eligible]                               # (E,)
    Rx = inst.R_ext[eligible] * (float(inst.U) / B0)       # (E, n)

    d = np.diagonal(S, axis1=1, axis2=2).copy()            # (E, n)
    denom = max(1, n_free - 1)
    row_sum = S.sum(axis=2) - d
    row_sq = (S ** 2).sum(axis=2) - d ** 2
    cm = row_sum / denom
    cs = np.sqrt(np.maximum(row_sq / denom - cm ** 2, 0.0))
    qm2 = float(max(min(inst.U, inst.Q_res), 0)) ** 2
    r = np.minimum(qm2 * d / np.maximum(B, 1e-9)[:, None], 10.0)
    a = d * u2b
    acm = cm * u2b
    acs = cs * u2b
    cap = B / B0

    if n_free > 1:
        off = ~np.eye(n_free, dtype=bool)
        offv = S[:, off]
        off_mean = offv.mean(axis=1)
        off_std = _pop_std(offv, axis=1)
    else:
        off_mean = np.zeros(n_elig)
        off_std = np.zeros(n_elig)

    d_mean_E = d.mean(axis=0)
    dantzig = _rank_desc_stable(inst.cost_free / np.maximum(d_mean_E + 1e-9, 1e-9))
    cn = inst.cost_free / inst.c_scale

    per_asset = [a.mean(axis=0), _pop_std(a, 0),
                 acm.mean(axis=0), _pop_std(acm, 0),
                 acs.mean(axis=0), _pop_std(acs, 0),
                 r.mean(axis=0), _pop_std(r, 0),
                 Rx.mean(axis=0), _pop_std(Rx, 0)]

    f = feats.reshape(n_elig, n_free, NODE_DIM_V3)
    f[:, :, 0] = cn[None, :]
    f[:, :, 1] = a
    f[:, :, 2] = r
    f[:, :, 3] = acm
    f[:, :, 4] = acs
    f[:, :, 5] = dantzig[None, :]
    f[:, :, 6] = per_asset[0][None, :]
    f[:, :, 7] = per_asset[1][None, :]
    f[:, :, 8] = cap[:, None]
    f[:, :, 9] = Rx
    f[:, :, 10] = r.min(axis=1)[:, None]
    f[:, :, 11] = r.mean(axis=1)[:, None]
    f[:, :, 12] = _pop_std(r, 1)[:, None]
    f[:, :, 13] = (qm2 * d > B[:, None]).mean(axis=1)[:, None]
    f[:, :, 14] = (off_mean * u2b)[:, None]
    f[:, :, 15] = (off_std * u2b)[:, None]
    f[:, :, 16] = _pop_std(a, 1)[:, None]
    for c, v in zip(range(17, 25), per_asset[2:]):
        f[:, :, c] = v[None, :]
    for s in range(n_elig):
        f[s, :, 25] = _rank_desc_stable(inst.cost_free / np.maximum(d[s], 1e-9))
    f[:, :, 26] = np.log1p(cn[None, :] / np.maximum(a, 1e-9))
    f[:, :, 27] = (cap < 0.1).astype(np.float64)[:, None]
    return feats


def build_context_features(inst: CCPOResidualInstance, feat_version: int = 1) -> np.ndarray:
    """Global context vector (CONTEXT_DIM,) -- analogue of the 9 context
    features of MKP, plus 2 specific to CCPO (cardinality tightness and
    lot budget tightness, absent from MKP).

    v3 (CCMKP alignment): ctx[2] = min_E B_res/B (MKP: min b_res/b),
    ctx[7] = log1p(n_elig), ctx[8] = n_elig/n_free (MKP: N_z, free scenarios)."""
    n_free, N = inst.n_free, inst.N
    n_eligible = int((~inst.infeasible).sum())
    if feat_version >= 3:
        tightest = float(np.min(inst.B_res[~inst.infeasible] / max(inst.B_orig, 1e-9))
                         ) if n_eligible > 0 else 0.0
    else:
        tightest = float(np.min(inst.B_res[~inst.infeasible] / max(inst.sigma_scale * inst.Q_res**2, 1e-9))
                         ) if n_eligible > 0 else 0.0
    n_scen = n_eligible if feat_version >= 3 else N

    return np.array([
        inst.depth / max(1, inst.n_total),                      # depth_norm
        inst.frac_fixed_active,                                  # frac_fixed
        tightest,                                                 # tightest risk budget
        inst.cost_fixed / inst.c_scale,                           # cost already fixed, normalized
        inst.epsilon,                                             # ε
        (n_eligible / max(1, N)) if feat_version >= 2 else 0.0,  # v2: fraction of eligible scenarios (v1: 0, reserved)
        np.log1p(n_free),                                         # log(n_libre)
        np.log1p(n_scen),                                         # log(N) (v3 : log(n_elig))
        n_scen / max(1, n_free),                                  # N/n_libre (v3 : n_elig/n_libre)
        inst.k_res / max(1, n_free),                              # cardinality tightness (CCPO-SPECIFIC)
        inst.Q_res / max(1, n_free * inst.U),                     # lot budget tightness (CCPO-SPECIFIC)
    ], dtype=np.float32)


def build_edges(inst: CCPOResidualInstance) -> np.ndarray:
    """Edges (2, n_edges) -- asset-asset clique per scenario + scenario-scenario
    star centered on the first eligible scenario, for a fixed asset
    ("sd_edit" topology of MKP, see the module docstring)."""
    n_free = inst.n_free
    eligible = np.where(~inst.infeasible)[0]
    n_elig = len(eligible)
    if n_elig == 0:
        return np.zeros((2, 0), dtype=np.int64)

    edges = []

    # Asset-asset clique, per scenario (block of n_free consecutive nodes).
    idx_pairs = np.array([(a, b) for a in range(n_free) for b in range(n_free) if a != b])
    for s in range(n_elig):
        base = s * n_free
        if len(idx_pairs) > 0:
            edges.append(np.stack([idx_pairs[:, 0] + base, idx_pairs[:, 1] + base]))

    # Scenario-scenario star, for a fixed asset: scenario 0 (of the eligible
    # subset) linked to all the others, for each asset i.
    if n_elig > 1:
        for i in range(n_free):
            anchor = 0 * n_free + i
            others = np.arange(1, n_elig) * n_free + i
            edges.append(np.stack([np.full(n_elig - 1, anchor), others]))
            edges.append(np.stack([others, np.full(n_elig - 1, anchor)]))  # undirected

    if not edges:
        return np.zeros((2, 0), dtype=np.int64)
    return np.concatenate(edges, axis=1).astype(np.int64)


def build_edge_weights(inst: CCPOResidualInstance) -> np.ndarray:
    """Edge weights (n_edges,), SAME order as build_edges: asset-asset clique
    per eligible scenario -> Sigma_j[a][b]/sigma_scale (the risk interaction
    between assets a and b, exactly what enters q'Sigma_j q); inter-scenario
    star -> 1.0. Used only if CCPOGNN(use_edge_weight=True)
    (ablation D: information bottleneck -- the edges
    carried no weight, the GNN only saw statistics of Sigma)."""
    n_free = inst.n_free
    eligible = np.where(~inst.infeasible)[0]
    n_elig = len(eligible)
    if n_elig == 0:
        return np.zeros(0, dtype=np.float32)
    A = np.array([a for a in range(n_free) for b in range(n_free) if a != b], dtype=np.int64)
    B = np.array([b for a in range(n_free) for b in range(n_free) if a != b], dtype=np.int64)
    ws = []
    for s in range(n_elig):
        j = eligible[s]
        ws.append(inst.Sigma_free[j][A, B] / inst.sigma_scale)
    if n_elig > 1:
        for _ in range(n_free):
            ws.append(np.ones(n_elig - 1))
            ws.append(np.ones(n_elig - 1))
    return np.concatenate(ws).astype(np.float32)


def build_edge_weights_mkp(n_free: int, n_elig: int) -> np.ndarray:
    """CCMKP-style weights (train_SLD_sd_edit.build_graph), SAME order as build_edges:
    intra-scenario clique 1/n_free, inter-scenario star 1. Depends only on
    (n_free, n_elig) -- cached on the C++ side together with the topology."""
    if n_elig == 0:
        return np.zeros(0, dtype=np.float32)
    w_clique = np.full(n_elig * n_free * (n_free - 1), 1.0 / n_free, dtype=np.float32)
    w_star = np.ones(2 * n_free * (n_elig - 1) if n_elig > 1 else 0, dtype=np.float32)
    return np.concatenate([w_clique, w_star])


def build_graph(inst: CCPOResidualInstance, feat_version: int = 1, edge_mode: str = "sigma") -> Data:
    """Assembles a torch_geometric.data.Data object ready for the GNN.

    feat_version: 1 (10 features, existing models) | 2 (NODE_DIM_V2) | 3 (NODE_DIM_V3).
    edge_mode: weights stored in data.edge_weight -- "sigma" (historical default,
    ignored if the model has use_edge_weight=False), "mkp" or "none"."""
    x = torch.from_numpy(build_node_features(inst) if feat_version == 1
                         else build_node_features_v2(inst) if feat_version == 2
                         else build_node_features_v3(inst))
    edge_index = torch.from_numpy(build_edges(inst))
    ctx = torch.from_numpy(build_context_features(inst, feat_version)).unsqueeze(0)  # (1, CONTEXT_DIM)

    eligible = np.where(~inst.infeasible)[0]
    n_elig = len(eligible)
    scenario_id = torch.arange(n_elig).repeat_interleave(inst.n_free)
    asset_id = torch.arange(inst.n_free).repeat(n_elig)

    data = Data(x=x, edge_index=edge_index)
    if edge_mode == "sigma":
        ew = build_edge_weights(inst)
    elif edge_mode == "mkp":
        ew = build_edge_weights_mkp(inst.n_free, n_elig)
    elif edge_mode == "none":
        ew = np.ones(edge_index.shape[1], dtype=np.float32)
    else:
        raise ValueError(f"edge_mode inconnu : {edge_mode}")
    data.edge_weight = torch.from_numpy(ew)
    data.ctx = ctx
    data.scenario_id = scenario_id
    data.asset_id = asset_id
    data.n_free = inst.n_free
    data.n_scenarios_eligible = n_elig
    data.eligible_scenario_idx = torch.from_numpy(eligible.astype(np.int64))
    return data
