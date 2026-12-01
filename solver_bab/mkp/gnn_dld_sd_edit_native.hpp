#pragma once
/*
 * gnn_dld_sd_edit_native.hpp — Single-node adapter (GNNBoundBackend::query())
 * around GNNDLDSdEditNativeBatched (query_batch, batched interface) —
 * see gnn_dld_sd_edit_native_batched.hpp.
 *
 * Motivation: the root-only engine (bound_mode=GNN_ROOT_DLD, gecode_bab.hpp,
 * symmetric of GNN_ROOT on the SLD side) only calls the GNNBoundBackend interface
 * (one node at a time, see gnn_bound_backend.hpp) — but the only existing native
 * DLD backend (GNNDLDSdEditNativeBatched) implements the batched interface
 * GNNBoundBackendBatch (query_batch, used by gecode_bab_dld_gnn_batched.hpp).
 * This class just bridges the two: one call to query() = one call to
 * query_batch() with vectors of size 1. No new GNN logic.
 *
 * Used ONLY ONCE per solve (root only, see GNN_ROOT_DLD),
 * so the overhead of building std::vectors of size 1 at each call
 * is negligible.
 */

#include "gnn_bound_backend.hpp"
#include "gnn_dld_sd_edit_native_batched.hpp"
#include "../../solver_generic/types.hpp"

#include <memory>
#include <string>
#include <vector>

class GNNDLDSdEditNative : public GNNBoundBackend {
public:
    GNNDLDSdEditNative(const std::string& checkpoint_path, const std::string& device,
                         int n, int m, int N, double epsilon,
                         const Vec1d& c, const Vec1d& p, const Vec3d& A, const Vec2d& b,
                         bool use_surrogate_zeta = false);

    ~GNNDLDSdEditNative() override;

    GNNDLDSdEditNative(const GNNDLDSdEditNative&)            = delete;
    GNNDLDSdEditNative& operator=(const GNNDLDSdEditNative&) = delete;

    double query(const std::vector<int8_t>& x_mask, const Vec2d& b_res,
                 double curr_cost, int depth, GNNCallTiming& timing) override;

private:
    std::unique_ptr<GNNDLDSdEditNativeBatched> batched_;
};
