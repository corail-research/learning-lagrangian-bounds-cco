"""
ccpo_gnn_model.py — GNN architecture for the prediction of λ (CCPO).

Taken almost as is from gnn/mkp/train_SLD_sd_edit.py::GNN (MKP) --
same skeleton, GatedGraphConv with 2 blocks + multi-level pooling readout,
input dimensions adapted to ccpo_graph.py (NODE_DIM=9, CONTEXT_DIM=11 instead
of 7m+5 and 9 on the MKP side).

    embed      : X(NODE_DIM) → hidden → ReLU → hidden → ReLU → LayerNorm
    conv1      : GatedGraphConv(hidden, 2 it.) + LayerNorm
    conv2      : GatedGraphConv(hidden, 2 it.) + LayerNorm + skip(h1)
    proj       : hidden → 4h → ReLU → 2h                    → h_v
    asset pool : node → asset i [mean(+max)]   → h_asset_i    (= MKP "item pool")
    scen pool  : node → scenario j [mean(+max)] → h_scen_j
    graph pool : scenario → graph [mean]        → g_pool
    norm_ctx   : LayerNorm on the CONTEXT_DIM context features
    head       : [h_v | h_asset | h_scen | g_pool | ctx] → h → ReLU → h → ReLU → 1

Output: lam = h_out * c_scale / N (same scaling formula as MKP).

── Design decision: λ fixed to 0 for the presolve-infeasible scenarios ──
ccpo_graph.py excludes these scenarios from the graph (no node) -- the GNN therefore
does NOT predict λ for them. This is a deliberate simplification, NOT an
approximation that breaks validity: weak duality holds for ANY
λ, including a subspace where some components are fixed to 0
(see ccpo_sld.hpp). The only risk is leaving a bound
slightly less tight than if these λ were also optimized -- never a
soundness risk. The function predict_lambda() below explicitly builds
the complete (N,n) matrix with zeros on the infeasible rows, ready for
evaluate_ccpo_lagrangian_c.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GatedGraphConv
from torch_geometric.utils import scatter

from ccpo_graph import CONTEXT_DIM, NODE_DIM


class CCPOGNN(nn.Module):
    def __init__(self, node_dim: int = NODE_DIM, context_dim: int = CONTEXT_DIM,
                 hidden: int = 64, gnn_iters: int = 2, use_max_pool: bool = True,
                 use_edge_weight: bool = False, center_lam: bool = False, relu_h1: bool = True):
        """center_lam (option A): output centered over the ELIGIBLE scenarios,
        for each asset (h - h.mean over E) -- see centering_A/MANIFEST.md: this is
        NOT a neutral reparameterization when |E| < N. relu_h1: ReLU after norm1
        (True = existing models; False = as in CCMKP). Defaults = original behavior."""
        super().__init__()
        self.use_edge_weight = use_edge_weight
        self.center_lam = center_lam
        self.relu_h1 = relu_h1
        self.hidden = hidden
        self.use_max_pool = use_max_pool

        self.embed = nn.Sequential(
            nn.Linear(node_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.LayerNorm(hidden),
        )
        self.conv1 = GatedGraphConv(hidden, num_layers=gnn_iters)
        self.norm1 = nn.LayerNorm(hidden)
        self.conv2 = GatedGraphConv(hidden, num_layers=gnn_iters)
        self.norm2 = nn.LayerNorm(hidden)

        self.proj = nn.Sequential(
            nn.Linear(hidden, 4 * hidden), nn.ReLU(),
            nn.Linear(4 * hidden, 2 * hidden),
        )
        h_v_dim = 2 * hidden
        pool_mult = 2 if use_max_pool else 1
        self.h_v_dim = h_v_dim

        self.norm_ctx = nn.LayerNorm(context_dim)

        head_in = h_v_dim + h_v_dim * pool_mult + h_v_dim * pool_mult + h_v_dim + context_dim
        self.head = nn.Sequential(
            nn.Linear(head_in, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def _pool(self, h_v: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        mean = scatter(h_v, index, dim=0, reduce="mean")
        if not self.use_max_pool:
            return mean
        mx = scatter(h_v, index, dim=0, reduce="max")
        return torch.cat([mean, mx], dim=-1)

    def forward(self, data) -> torch.Tensor:
        """Returns the raw h_out, (n_nodes,) -- one scalar per (eligible scenario,
        free asset). The scaling into λ is done in predict_lambda()."""
        x = self.embed(data.x)
        ew = data.edge_weight if self.use_edge_weight else None
        h1 = self.norm1(self.conv1(x, data.edge_index, ew))
        if self.relu_h1:
            h1 = F.relu(h1)
        h2 = self.norm2(self.conv2(h1, data.edge_index, ew)) + h1
        h_v = self.proj(h2)

        asset_id = data.asset_id
        scenario_id = data.scenario_id

        h_asset = self._pool(h_v, asset_id)
        h_scen = self._pool(h_v, scenario_id)
        h_scen_mean_only = scatter(h_v, scenario_id, dim=0, reduce="mean")
        g_pool = h_scen_mean_only.mean(dim=0, keepdim=True)

        ctx = self.norm_ctx(data.ctx)

        n_nodes = h_v.shape[0]
        combined = torch.cat([
            h_v,
            h_asset[asset_id],
            h_scen[scenario_id],
            g_pool.expand(n_nodes, -1),
            ctx.expand(n_nodes, -1),
        ], dim=-1)

        h_out = self.head(combined).squeeze(-1)
        if self.center_lam:
            n_elig = int(data.n_scenarios_eligible)
            h2d = h_out.view(n_elig, -1)
            h_out = (h2d - h2d.mean(dim=0, keepdim=True)).reshape(-1)
        return h_out

    def predict_lambda(self, data, N: int, n_free: int, c_scale: float) -> np.ndarray:
        """Rebuilds the complete (N, n_free) matrix, zeros on the rows of the
        presolve-infeasible scenarios (see the module docstring). Detaches and
        returns an ndarray ONLY for pure inference (C++) -- for
        training, use forward() + ccpo_lagrangian() directly
        on the (n_eligible*n_free,) tensor to keep the autograd graph,
        see build_lambda_tensor().
        """
        with torch.no_grad():
            h_out = self.forward(data)
        lam_full = np.zeros((N, n_free), dtype=np.float64)
        h_out_np = (h_out.double() * c_scale / N).cpu().numpy()
        eligible = data.eligible_scenario_idx.cpu().numpy()
        for s, j in enumerate(eligible):
            lam_full[j] = h_out_np[s * n_free:(s + 1) * n_free]
        return lam_full

    def build_lambda_tensor(self, data, N: int, n_free: int, c_scale: float) -> torch.Tensor:
        """DIFFERENTIABLE version of predict_lambda -- rebuilds an (N, n_free) tensor
        with gradient, infeasible rows at 0 (constants, no
        gradient needed on them). To be used directly with
        ccpo_lagrangian() during training."""
        h_out = self.forward(data)
        lam_elig = h_out * c_scale / N  # (n_eligible*n_free,)
        lam_elig = lam_elig.view(data.n_scenarios_eligible, n_free)

        lam_full = lam_elig.new_zeros((N, n_free))
        lam_full[data.eligible_scenario_idx] = lam_elig
        return lam_full
