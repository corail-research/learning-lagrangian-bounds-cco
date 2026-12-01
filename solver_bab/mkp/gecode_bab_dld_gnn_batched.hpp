#pragma once
/*
 * gecode_bab_dld_gnn_batched.hpp — DLD equivalent of
 * gecode_bab_gnn_batched.hpp/solve_gecode_bab_mkp_gnn_batched: same
 * DFS engine + bucketing by n_g, same MKPSpaceGNNBatched (REUSED as is
 * — it is already bound-agnostic: post_gnn_bound(int) only knows the
 * scalar value of the bound, never the shape of the λ that produced it), same
 * GNNBatchedBabResult (likewise) — ONLY the GNN backend changes
 * (GNNDLDSdEditNativeBatched instead of GNNSdEditNativeBatched).
 *
 * Separate file from gecode_bab_gnn_batched.hpp/.cpp — NO change to the
 * SLD driver.
 *
 * Only supported backend: "native" (GNNDLDSdEditNativeBatched,
 * validated against train_DLD_sd_edit.py).
 */

#include "gecode_bab_gnn_batched.hpp"
#include "gnn_dld_sd_edit_native_batched.hpp"

GNNBatchedBabResult solve_gecode_bab_mkp_dld_gnn_batched(
    int n, int m, int N, double epsilon,
    const Vec1d& c, const Vec1d& p, const Vec3d& A, const Vec2d& b,
    double time_lim, int K,
    std::string gnn_checkpoint_path, std::string gnn_device = "cuda",
    double gnn_max_depth_frac = 1.0,
    bool use_surrogate_zeta = false,
    int gnn_node_stride = 1,
    std::string gnn_backend = "native",
    bool stop_after_first_level = false);
