#pragma once
/*
 * gnn_bound_backend.hpp — Interface common to the single-node GNN bound
 * backends (modes gnn, gnn_root, gnn_root_dld):
 *   - GNNSdEditNative (gnn_sd_edit_native.hpp): sd_edit graph + forward +
 *     L1(λ) in C++/LibTorch, in-process (SLD).
 *   - GNNDLDSdEditNative (gnn_dld_sd_edit_native.hpp): DLD adapter around
 *     the batched backend, batch of size 1.
 *
 * gecode_bab.hpp only calls this interface (through MKPSharedData::gnn_client,
 * a GNNBoundBackend*) — the choice of the backend AND of the variant is made once,
 * at construction, in solve_gecode_bab_mkp().
 */

#include "../../solver_generic/types.hpp"

#include <cstdint>
#include <vector>

struct GNNCallTiming {
    double t_graph_build_s   = 0.0;
    // Breakdown of t_graph_build_s (native backend only — 0.0
    // for the IPC backend, which does not fill them): features = computation of the
    // node tensors (cap_frac, dantzig_rank, etc.), edges = generation
    // of the indices/weights of the item-item and scenario-scenario edges.
    double t_graph_features_s = 0.0;
    double t_graph_edges_s     = 0.0;
    double t_forward_s       = 0.0;
    double t_bound_compute_s = 0.0;
};

class GNNBoundBackend {
public:
    virtual ~GNNBoundBackend() = default;

    // x_mask[k] ∈ {0,1,2} (0=fixed_0, 1=fixed_1, 2=free), b_res[i][j] = residual
    // capacity of scenario i / constraint j AFTER deducting the items fixed
    // to 1 (already maintained incrementally by the caller, see
    // MKPSpaceSLD::b_res in gecode_bab.hpp — NEVER recompute it from
    // x_mask here: this is precisely what more() maintains at O(delta) cost
    // to avoid summing it again at each node).
    // curr_cost = profit already fixed (fp), depth = number of fixed variables.
    // Returns ub_relative = L1(λ) on the residual subproblem (the caller
    // computes ub = fp + ub_relative). Fills timing with the time
    // breakdown.
    virtual double query(const std::vector<int8_t>& x_mask, const Vec2d& b_res,
                         double curr_cost, int depth, GNNCallTiming& timing) = 0;
};
