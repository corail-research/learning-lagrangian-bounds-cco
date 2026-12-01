#pragma once
/*
 * gnn_sd_edit_native_batched.hpp — BATCHED variant of GNNSdEditNative
 * (gnn_sd_edit_native.hpp): B B&B nodes bounded in a single GNN forward
 * instead of B separate calls.
 *
 * Separate file from gnn_sd_edit_native.hpp/.cpp — NO change to the
 * single-node backend (same duplication choice as already made in the repository
 * between variants, see the comment in gnn_sd_edit_native.hpp).
 * pImpl: this header does not depend on <torch/script.h> (only included in
 * the .cpp), same reason as GNNSdEditNative.
 */

#include "gnn_bound_backend_batch.hpp"
#include "../../solver_generic/types.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

class GNNSdEditNativeBatched : public GNNBoundBackendBatch {
public:
    // use_surrogate_zeta: ζ_i (solved AFTER the λ prediction of the GNN, to
    // compute L1(λ)) through MkpBnBSurr (aggregated bound, bnb_solver.cpp)
    // instead of MkpBnB (min of m separate relaxations, historical). Same exact
    // ζ_i value in both cases — validated ×2.25 faster in the equivalent sequential
    // SLD B&B (gecode_bab.hpp). Default false = historical behavior
    // unchanged.
    GNNSdEditNativeBatched(const std::string& checkpoint_path, const std::string& device,
                           int n, int m, int N, double epsilon,
                           const Vec1d& c, const Vec1d& p, const Vec3d& A, const Vec2d& b,
                           bool use_surrogate_zeta = false);

    ~GNNSdEditNativeBatched() override;

    GNNSdEditNativeBatched(const GNNSdEditNativeBatched&)            = delete;
    GNNSdEditNativeBatched& operator=(const GNNSdEditNativeBatched&) = delete;

    void query_batch(const std::vector<std::vector<int8_t>>& x_masks,
                      const std::vector<double>& curr_costs,
                      const std::vector<Vec2d>& b_res_list, int depth,
                      std::vector<double>& ub_relative_out,
                      GNNBatchCallTiming& timing) override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
