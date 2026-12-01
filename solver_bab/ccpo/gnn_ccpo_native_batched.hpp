#pragma once
/*
 * gnn_ccpo_native_batched.hpp — native CCPO GNN backend (libtorch/TorchScript),
 * batched. Mirror of
 * mkp/gnn_sd_edit_native_batched.{hpp,cpp}: graph construction 100 % C++
 * (ccpo_graph_cpp.hpp, validated against ccpo_graph.py), forward = ONE
 * TorchScript call for the whole batch (module exported by
 * gnn/ccpo/ccpo_gnn_scriptable_batched.py).
 *
 * Header without libtorch (pimpl) so that it can be included from the Gecode TUs.
 */
#include "ccpo_gnn_backend_batch.hpp"

#include <memory>
#include <string>

class CCPOGNNNativeBatched : public CCPOGNNBackendBatch {
public:
    // scripted_path: .scripted_batched.pt; torch_threads: intra-op threads
    // of the forward (beware: shares libgomp with the OpenMP evaluation, see the
    // known pitfall -- the driver reasserts omp_set_num_threads before each evaluation).
    CCPOGNNNativeBatched(const std::string& scripted_path, int torch_threads,
                         const std::string& device = "cpu");  // "cpu" | "cuda"
    ~CCPOGNNNativeBatched() override;

    void query_batch(const CCPOInstanceCtx& ctx,
                     const std::vector<const CCPOQuery*>& batch,
                     std::vector<std::vector<std::vector<double>>>& lambda_out) override;

    // Cumulative timing (seconds) of the substeps of query_batch.
    double t_graph_s = 0.0;    // features + context + tensor assembly
    double t_forward_s = 0.0;  // module.forward
    double t_post_s = 0.0;     // reshaping of λ
    long long n_queries = 0, n_members = 0;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
