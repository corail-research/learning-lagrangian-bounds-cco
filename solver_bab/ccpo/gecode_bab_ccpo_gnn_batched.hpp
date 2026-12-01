#pragma once
/*
 * gecode_bab_ccpo_gnn_batched.hpp — CCPO B&B driver with a Lagrangian bound
 * at λ PREDICTED by a GNN, evaluated PER BATCH of nodes. Mirror of solver_bab/mkp/gecode_bab_gnn_batched.*:
 *
 *   - manual DFS (explicit stack `open`), as solve_gecode_bab_ccpo;
 *   - a child node, once cloned + committed + propagated by pure CP
 *     (status()), is NOT bounded right away: its residual subproblem
 *     is put on hold in pending[n_free];
 *   - when pending[n_free] reaches K nodes (or when `open` becomes empty), the
 *     bucket is "flushed": ONE single backend->query_batch() call predicts the
 *     λ of all members (all with the same n_free, hence the same graph shape),
 *     then the bound L(λ) is evaluated per member (evaluate_ccpo_lagrangian_omp,
 *     scenario loop parallelized with OpenMP) and posted (obj <= floor(fp+L)).
 *
 * Validity: L(λ) is a valid upper bound for ANY λ
 * (weak duality), so whatever the quality of the backend the optimum
 * found must be IDENTICAL to that of REF -- only the number of nodes/time
 * varies. This is the main validation criterion (see the test with the dummy
 * backend ZeroBackend, λ=0).
 *
 * Bucketing by n_free ALONE (not (n_free, n_eligible)): n_eligible is
 * constant for a whole run (one instance, presolve done once), see
 * gnn/ccpo/ccpo_gnn_scriptable_batched.py.
 */

#include "ccpo_gnn_backend_batch.hpp"
#include "gecode_bab_ccpo.hpp"

#include <limits>
#include <memory>
#include <vector>

struct CCPOGNNBatchedResult : public CCPOResult {
    int64_t n_bucket_flushes = 0;
    double  mean_bucket_fill = 0.0;
    int64_t max_pending_live = 0;
    int64_t nodes_bypassed_leaf = 0;   // without a free variable on q (branching on z) -- no bound
    int64_t infeas_inherited = 0;      // scenarios fixed to z_j=0 after an infeasibility proof of zeta_solve (inheritance)
    double  t_backend_s = 0.0;         // cumulative time in backend->query_batch
    double  t_eval_s = 0.0;            // cumulative time in evaluate_ccpo_lagrangian_omp
    // FIRST-LEVEL bound (as in CCMKP): max over the direct children of the root of (cost_fixed + L(lambda)) = valid upper bound on the global optimum;
    // NaN if no child evaluated (e.g. root solved by propagation). The root gap (%) is computed OFFLINE with respect to the proven optimum.
    double  first_level_bound = std::numeric_limits<double>::quiet_NaN();
    int64_t first_level_children = 0;  // number of children of the root actually evaluated (usually 2)
};

CCPOGNNBatchedResult solve_gecode_bab_ccpo_gnn_batched(
    int n, int N, int k, int Q, int L, int U, long long B, int min_feas,
    const std::vector<int>& c_int,
    const std::vector<std::vector<SigmaTriplet>>& sigma,
    double time_lim,
    int K,                          // bucket size triggering a flush
    CCPOGNNBackendBatch& backend,
    int omp_threads);               // OpenMP threads for the scenario loop (reasserted before EACH flush)
