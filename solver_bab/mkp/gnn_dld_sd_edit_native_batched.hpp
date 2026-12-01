#pragma once
/*
 * gnn_dld_sd_edit_native_batched.hpp — DLD equivalent of
 * GNNSdEditNativeBatched (gnn_sd_edit_native_batched.hpp): B B&B nodes
 * bounded in a single GNN forward, but with λ[i,j,k] (3D, one more constraint
 * axis) instead of λ[i,k] (2D) — see gnn/mkp/train_DLD_sd_edit.py.
 *
 * Separate file from gnn_sd_edit_native_batched.hpp/.cpp — NO change
 * to the SLD backend.
 *
 * ⚠️ Assumption inherited from GNNSdEditNativeBatched, NOT revalidated separately
 * here: called only during the branching phase on x (before any
 * branching on z) — z_mask is therefore always fully free (N_z = N,
 * n_fixed_z1 = 0), as the SLD backend already assumes in its code. If this
 * backend is ever called after a partial z branching, this assumption
 * will have to be revisited (see build_graph in train_DLD_sd_edit.py, which handles
 * the general case free_z ⊊ [N]).
 */

#include "gnn_bound_backend_batch.hpp"
#include "../../solver_generic/types.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

class GNNDLDSdEditNativeBatched : public GNNBoundBackendBatch {
public:
    GNNDLDSdEditNativeBatched(const std::string& checkpoint_path, const std::string& device,
                                int n, int m, int N, double epsilon,
                                const Vec1d& c, const Vec1d& p, const Vec3d& A, const Vec2d& b,
                                bool use_surrogate_zeta = false);

    ~GNNDLDSdEditNativeBatched() override;

    GNNDLDSdEditNativeBatched(const GNNDLDSdEditNativeBatched&)            = delete;
    GNNDLDSdEditNativeBatched& operator=(const GNNDLDSdEditNativeBatched&) = delete;

    void query_batch(const std::vector<std::vector<int8_t>>& x_masks,
                      const std::vector<double>& curr_costs,
                      const std::vector<Vec2d>& b_res_list, int depth,
                      std::vector<double>& ub_relative_out,
                      GNNBatchCallTiming& timing) override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
