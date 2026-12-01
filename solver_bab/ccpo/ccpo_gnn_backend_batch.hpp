#pragma once
/*
 * ccpo_gnn_backend_batch.hpp — batched GNN backend interface, WITHOUT a Gecode
 * dependency (nor libtorch): the actual backend (gnn_ccpo_native_batched.cpp) includes
 * libtorch and must NOT see the `using namespace Gecode` of gecode_bab_ccpo.hpp
 * (risk of name collisions) -- same separation as MKP
 * (gnn_bound_backend_batch.hpp).
 */

#include <cstddef>
#include <vector>

// Residual subproblem of a node (built by CCPOSpaceSLD::build_residual).
struct CCPOResidualData {
    std::vector<int> free_vars;
    int n_free = 0, Q_res = 0, k_res = 0;
    std::vector<double> cost_free;
    std::vector<std::vector<std::vector<double>>> Sigma_free;  // (N,n_free,n_free)
    std::vector<std::vector<double>> R_ext;                     // (N,n_free)
};

// Snapshot of a node waiting for its bound.
struct CCPOQuery {
    CCPOResidualData res;
    std::vector<double> b_res;        // (N,) residual budget per scenario (copy)
    int depth = 0;                    // DFS depth (definition used by the training collection)
    double frac_fixed_active = 0.0;   // fixed_count_active / n
    double cost_fixed = 0.0;          // fp_running
};

// Instance constants shared by all the nodes of a run.
struct CCPOInstanceCtx {
    int n = 0, N = 0, L = 0, U = 0, k = 0, Q = 0, min_feas = 0;
    double c_scale = 1.0, sigma_scale = 1.0, epsilon = 0.0;
    double B = 0.0;  // budget de risque d'origine (features v3)
    const std::vector<bool>* infeasible = nullptr;
};

// Contract: all members of the batch have the SAME n_free. lambda_out[b] is
// (N, n_free) -- rows of the presolve-infeasible scenarios at 0.
class CCPOGNNBackendBatch {
public:
    virtual ~CCPOGNNBackendBatch() = default;
    virtual void query_batch(const CCPOInstanceCtx& ctx,
                             const std::vector<const CCPOQuery*>& batch,
                             std::vector<std::vector<std::vector<double>>>& lambda_out) = 0;
};

// Dummy backend: λ = 0 (validation of the mechanics, without GNN).
class CCPOZeroBackend : public CCPOGNNBackendBatch {
public:
    void query_batch(const CCPOInstanceCtx& ctx,
                     const std::vector<const CCPOQuery*>& batch,
                     std::vector<std::vector<std::vector<double>>>& lambda_out) override
    {
        lambda_out.assign(batch.size(), {});
        for (std::size_t b = 0; b < batch.size(); ++b)
            lambda_out[b].assign(ctx.N, std::vector<double>(batch[b]->res.n_free, 0.0));
    }
};
