#!/usr/bin/env python3
"""
ccpo_gnn_scriptable_batched.py — TorchScript-able, BATCHED port of
ccpo_gnn_model.CCPOGNN (see ccpo_gnn_model.py) -- on the exact pattern of
gnn_sd_edit_scriptable_batched.py (MKP): same reasons (torch_geometric.data.Data
and GatedGraphConv/MessagePassing are not scriptable, see the docstring of
gnn_sld_scriptable.py), same block-diagonal batching strategy (B graphs
stacked, topology duplicated B times with an offset, WITHOUT inter-graph edges).

Structural difference with MKP to note BEFORE using this module in the
B&B driver: on the MKP side, the graph ALWAYS contains the N scenarios
(v_per_graph = N*n_g fixed for the whole instance). On the CCPO side, ccpo_graph.py
includes ONLY the ELIGIBLE scenarios (not presolve-infeasible, see
ccpo_graph.build_node_features) -- but since the presolve is computed ONCE
per INSTANCE (never per node, see CCPOInstanceRecord.infeasible used
unchanged at each node in build_from_example), n_eligible is CONSTANT
for ALL the nodes of one B&B run (a single instance solved at a time,
as solve_gecode_bab_mkp_gnn_batched on the MKP side) -- so bucketing by
n_free ALONE is enough to guarantee a uniform v_per_graph within a batch, exactly
as bucketing by n_g is enough on the MKP side. Documented here because bucketing by
(n_free, n_eligible) would be an unjustified over-engineering mistake.

Same parameter names as CCPOGNN (embed.*, conv1.weight/conv1.rnn.*,
norm1.*, conv2.*, norm2.*, proj.*, norm_ctx.*, head.*) → load_state_dict
(strict=True) works directly from an existing production
checkpoint (e.g. ckpt_ccpo_gnn_mkpscheme_ep0030.pt), no retraining needed.

Node layout convention (MUST stay in sync with
ccpo_graph.build_node_features): for one graph, the node of index
s*n_free + i corresponds to (s-th ELIGIBLE scenario, free asset i) --
scenario-major, asset-minor. This is what allows pooling by a simple
reshape (B, n_eligible, n_free, dim) below, without a generic scatter.

forward(X, edge_index, context, n_free, n_eligible, B):
  X          : (B*V, NODE_DIM)   — V = n_eligible * n_free, V identical for the whole batch
  edge_index : (2, B*E)          — topology duplicated B times with offset b*V
  context    : (B, CONTEXT_DIM)  — one distinct context per batch member
  n_free, n_eligible, B : int    — shared by construction (one instance, one n_free per bucket)
  returns    : RAW h_out (B*V,) (not yet scaled by c_scale/N,
               as ccpo_gnn_model.CCPOGNN.forward) -- the caller applies
               h_out * c_scale / N, see build_lambda_tensor/predict_lambda.

No edge_weight (no edge weighting on the CCPO side, unlike the
DLD variant of MKP) -- GatedGraphConvScriptable reused as is with
a constant weight vector equal to 1 (see torch.ones in make_batched_edges
below), strictly equivalent to an unweighted aggregation.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT))

from gnn.mkp.gnn_sld_scriptable import GatedGraphConvScriptable  # noqa: E402

NODE_DIM = 10
CONTEXT_DIM = 11


class CCPOGNNScriptableBatched(nn.Module):
    """Batched, scriptable port of ccpo_gnn_model.CCPOGNN. Same parameter
    names -- see the module docstring for the layout contract."""

    def __init__(self, hidden: int = 64, gnn_iters: int = 2, use_max_pool: bool = True,
                 node_dim: int = NODE_DIM, feat_version: int = 1, edge_mode: int = 0,
                 center_lam: bool = False, relu_h1: bool = True):
        super().__init__()
        self.hidden = hidden
        self.use_max_pool = use_max_pool
        # Attributes read by the C++ backend (gnn_ccpo_native_batched.cpp) BEFORE freezing
        # to choose the feature builder and the edge weights. Missing from
        # old exports -> the C++ falls back to (1, 0) = original behavior.
        self.feat_version = feat_version
        self.edge_mode = edge_mode
        self.center_lam = center_lam
        self.relu_h1 = relu_h1
        # FIX: TorchScript refuses to close over a
        # module GLOBAL variable referenced in forward() ("python value
        # of type 'int' cannot be used as a value... closed over global
        # variable") -- must be a self attribute (same pattern as MKP:
        # self.CONTEXT_DIM in GNNSdEditScriptableBatched).
        self.CONTEXT_DIM = CONTEXT_DIM

        self.embed = nn.Sequential(
            nn.Linear(node_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.LayerNorm(hidden),
        )
        self.conv1 = GatedGraphConvScriptable(hidden, gnn_iters)
        self.norm1 = nn.LayerNorm(hidden)
        self.conv2 = GatedGraphConvScriptable(hidden, gnn_iters)
        self.norm2 = nn.LayerNorm(hidden)

        self.proj = nn.Sequential(
            nn.Linear(hidden, 4 * hidden), nn.ReLU(),
            nn.Linear(4 * hidden, 2 * hidden),
        )
        self.h_v_dim = 2 * hidden
        self.norm_ctx = nn.LayerNorm(CONTEXT_DIM)

        pool_mult = 2 if use_max_pool else 1
        head_in = self.h_v_dim + self.h_v_dim * pool_mult + self.h_v_dim * pool_mult + self.h_v_dim + CONTEXT_DIM
        self.head = nn.Sequential(
            nn.Linear(head_in, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, X: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor,
                context: torch.Tensor, n_free: int, n_eligible: int, B: int) -> torch.Tensor:
        v_total = X.size(0)
        v_per_graph = n_eligible * n_free
        dim_last = self.h_v_dim

        ctx_norm = self.norm_ctx(context)  # (B, CONTEXT_DIM)

        x = self.embed(X)
        h1 = self.norm1(self.conv1(x, edge_index, edge_weight))
        if self.relu_h1:
            h1 = torch.relu(h1)
        h2 = self.norm2(self.conv2(h1, edge_index, edge_weight)) + h1
        h_v = self.proj(h2)  # (B*V, 2h)

        h_v_4d = h_v.view(B, n_eligible, n_free, dim_last)
        h_asset_mean = h_v_4d.mean(1)   # (B, n_free, 2h) -- pool over the scenarios, per asset
        h_scen_mean = h_v_4d.mean(2)    # (B, n_eligible, 2h) -- pool over the assets, per scenario
        g_pool = h_asset_mean.mean(1)   # (B, 2h) -- global mean (same value, see the MKP docstring)

        if self.use_max_pool:
            h_asset_max, _ = h_v_4d.max(1)
            h_scen_max, _ = h_v_4d.max(2)
            h_asset = torch.cat([h_asset_mean, h_asset_max], dim=-1)
            h_scen = torch.cat([h_scen_mean, h_scen_max], dim=-1)
        else:
            h_asset = h_asset_mean
            h_scen = h_scen_mean

        asset_dim = h_asset.size(-1)
        scen_dim = h_scen.size(-1)

        h_asset_exp = h_asset.unsqueeze(1).expand(B, n_eligible, n_free, asset_dim).reshape(v_total, asset_dim)
        h_scen_exp = h_scen.unsqueeze(2).expand(B, n_eligible, n_free, scen_dim).reshape(v_total, scen_dim)
        g_exp = g_pool.unsqueeze(1).expand(B, v_per_graph, dim_last).reshape(v_total, dim_last)
        ctx_exp = ctx_norm.unsqueeze(1).expand(B, v_per_graph, self.CONTEXT_DIM).reshape(v_total, self.CONTEXT_DIM)

        combined = torch.cat([h_v, h_asset_exp, h_scen_exp, g_exp, ctx_exp], dim=-1)
        h_out = self.head(combined).squeeze(-1)
        if self.center_lam:
            h3 = h_out.view(B, n_eligible, n_free)
            h_out = (h3 - h3.mean(1, keepdim=True)).reshape(-1)
        return h_out


def make_batched_edges(edge_index: torch.Tensor, v_per_graph: int, B: int,
                       edge_weight: torch.Tensor | None = None):
    """Duplicates a (2,E) topology B times with offset b*v_per_graph -- block
    diagonal, no inter-graph edge (see make_batched_edges, MKP).
    Also returns edge_weight: 1 everywhere if edge_weight=None (original models),
    otherwise the (E,) weights of ONE graph duplicated B times."""
    e = edge_index.size(1)
    offsets = (torch.arange(B, device=edge_index.device) * v_per_graph).view(B, 1, 1)
    ei_rep = edge_index.unsqueeze(0).expand(B, 2, e) + offsets
    edge_index_batched = ei_rep.permute(1, 0, 2).reshape(2, B * e)
    if edge_weight is None:
        edge_weight_batched = torch.ones(B * e, dtype=torch.float32, device=edge_index.device)
    else:
        edge_weight_batched = edge_weight.to(torch.float32).unsqueeze(0).expand(B, e).reshape(B * e)
    return edge_index_batched, edge_weight_batched


def scriptable_from_args(args: dict) -> "CCPOGNNScriptableBatched":
    """Builds the scriptable module matching ckpt["args"] (train_ccpo_gnn.py).
    Old checkpoints (without feat_version/edge_mode/...) -> original configuration."""
    from ccpo_graph import EDGE_MODES, node_dim_for
    fv = int(args.get("feat_version", 1))
    em = args.get("edge_mode") or ("sigma" if args.get("edge_weight_sigma", False) else "none")
    if em == "sigma":
        raise ValueError("edge_mode=sigma (ablation D) non porté en C++ -- export refusé")
    return CCPOGNNScriptableBatched(
        hidden=int(args["hidden"]), use_max_pool=bool(args.get("use_max_pool", True)),
        node_dim=node_dim_for(fv), feat_version=fv, edge_mode=EDGE_MODES[em],
        center_lam=bool(args.get("center_lam", False)), relu_h1=bool(args.get("relu_h1", True)))


def export_batched(checkpoint_path: str, out_path: str, device_str: str = "cpu") -> None:
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    args = ckpt["args"]
    hidden = int(args["hidden"])
    use_max_pool = bool(args.get("use_max_pool", True))

    model = scriptable_from_args(args)
    missing, unexpected = model.load_state_dict(ckpt["model"], strict=True)
    assert not missing and not unexpected, (missing, unexpected)
    model.eval()

    device = torch.device(device_str)
    model = model.to(device)

    scripted = torch.jit.script(model)
    scripted.save(out_path)
    print(f"[ccpo_gnn_scriptable_batched] TorchScript exporté vers {out_path} (device={device_str})")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    a = p.parse_args()
    export_batched(a.checkpoint, a.out, a.device)
