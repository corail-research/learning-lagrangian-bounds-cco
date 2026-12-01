#pragma once
/*
 * gnn_bound_backend_batch.hpp — BATCHED interface, separate from
 * gnn_bound_backend.hpp (does not touch it — no risk for the single-node
 * backend). One call = B B&B nodes bounded in ONE SINGLE
 * GNN forward.
 *
 * Constraint imposed by the caller (guaranteed by the bucketing by n_g
 * of the batched driver): all the x_masks of the same call
 * MUST share the same n_g (number of items still free) — the implementation
 * checks this assumption and throws an exception if it is violated, rather than
 * silently computing a wrong bound.
 */

#include "../../solver_generic/types.hpp"

#include <cstdint>
#include <vector>

struct GNNBatchCallTiming {
    double t_graph_build_s   = 0.0;
    double t_forward_s       = 0.0;
    double t_bound_compute_s = 0.0;
};

class GNNBoundBackendBatch {
public:
    virtual ~GNNBoundBackendBatch() = default;

    // x_masks: B masks (x_masks[b][k] ∈ {0,1,2}, size n); curr_costs:
    // B profits already fixed (fp); b_res_list: B residual capacities already
    // up to date (MAINTAINED INCREMENTALLY by the caller — see
    // MKPSpaceGNNBatched::b_res, gecode_bab_gnn_batched.hpp — NO LONGER
    // rebuilt from x_mask at each call);
    // depth shared by construction (same n_g for the whole batch → same
    // depth in the sense of more()). Fills ub_relative_out (same size as
    // x_masks, ub_relative_out[b] = L1(λ) of the residual subproblem of
    // mask b — the caller computes ub_b = curr_costs[b] + ub_relative_out[b],
    // as GNNBoundBackend::query()).
    virtual void query_batch(const std::vector<std::vector<int8_t>>& x_masks,
                              const std::vector<double>& curr_costs,
                              const std::vector<Vec2d>& b_res_list, int depth,
                              std::vector<double>& ub_relative_out,
                              GNNBatchCallTiming& timing) = 0;
};
