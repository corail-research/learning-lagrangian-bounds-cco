#pragma once
/*
 * gnn_sd_edit_native.hpp — In-process one-shot GNN bound, sd_edit variant
 * (inter-scenario star edges), without IPC.
 *
 * sd_edit graph: scenario-scenario edges in a star centered on scenario 0
 * (weight 1, O(n_g·N_z) edges) — see gnn/mkp/train_SLD_sd_edit.py.
 * Node features (7m+5), computation of L1(λ) (lagrangian_sld_cpp) and TorchScript
 * export (gnn/mkp/gnn_sld_scriptable.py, which does not depend on the
 * topology of the graph).
 *
 * pImpl: this header does NOT depend on <torch/script.h> (only included in
 * the .cpp) — so as not to force the LibTorch include
 * on all the binaries that compile gecode_bab.hpp.
 */

#include "gnn_bound_backend.hpp"
#include "../../solver_generic/types.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

class GNNSdEditNative : public GNNBoundBackend {
public:
    GNNSdEditNative(const std::string& checkpoint_path, const std::string& device,
                     int n, int m, int N, double epsilon,
                     const Vec1d& c, const Vec1d& p, const Vec3d& A, const Vec2d& b);

    ~GNNSdEditNative() override;

    GNNSdEditNative(const GNNSdEditNative&)            = delete;
    GNNSdEditNative& operator=(const GNNSdEditNative&) = delete;

    double query(const std::vector<int8_t>& x_mask, const Vec2d& b_res,
                 double curr_cost, int depth, GNNCallTiming& timing) override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
