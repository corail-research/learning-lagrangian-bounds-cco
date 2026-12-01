/*
 * ccpo_lagrangian_bind.cpp — C interface for evaluate_ccpo_lagrangian, on
 * the pattern of solver_bab/mkp/bnb_solver.cpp (CCMKP): no external dependency (no
 * pybind11, no Gecode), extern "C" function with raw pointers,
 * called from Python through ctypes.
 *
 * Compilation: CMake target ccpo_lagrangian (solver_generic/CMakeLists.txt), with OpenMP
 * (evaluate_ccpo_lagrangian_omp_c).
 *
 * This binding exposes evaluate_ccpo_lagrangian (ccpo_sld.hpp): L(λ) and its
 * subgradient for a GIVEN λ, valid for ANY λ (weak
 * duality) -- this is the building block for training a GNN (see
 * train_ccpo_gnn.py): the PyTorch forward calls this
 * function, the backward directly uses subgrad_out (envelope
 * theorem, no differentiation of the combinatorial code itself).
 */

#include "ccpo_sld.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <omp.h>

extern "C" {

/*
 * ccpo_omp_set_num_threads — forces the number of OpenMP threads for THIS
 * process. NEEDED when this .so is loaded (through ctypes) into a
 * Python process that also imports torch: torch.set_num_threads(k)
 * calls omp_set_num_threads(k) at the libgomp level, a library
 * SHARED by the whole process -- this silently overrides OMP_NUM_THREADS
 * for THIS .so too (observed: speedup of exactly 1.00x despite
 * OMP_NUM_THREADS=32, because train_ccpo_gnn.py calls
 * torch.set_num_threads(1) at import). Call this AFTER importing torch,
 * BEFORE any call to evaluate_ccpo_lagrangian_omp_c, to take back control.
 */
void ccpo_omp_set_num_threads(int n) {
    omp_set_num_threads(n);
}

/*
 * ccpo_omp_diag — DIAGNOSTIC: prints on stderr the number of
 * threads actually seen by THIS .so, BEFORE and DURING a trivial parallel
 * region -- isolates whether the problem comes from omp_set_num_threads
 * itself or from something else (schedule(dynamic) on a too fine-grained update,
 * silent exception, etc.).
 */
void ccpo_omp_diag() {
    fprintf(stderr, "[ccpo_omp_diag] omp_get_max_threads()=%d\n", omp_get_max_threads());
    #pragma omp parallel
    {
        #pragma omp critical
        fprintf(stderr, "[ccpo_omp_diag] thread %d/%d\n", omp_get_thread_num(), omp_get_num_threads());
    }
}

/*
 * evaluate_ccpo_lagrangian_c — evaluates L(λ) and its subgradient.
 *
 * Parameters (all C-contiguous, row-major):
 *   n, N, k, Q, L, U, min_feas : scalar dimensions/parameters
 *   cost_base            : (n,) float64            -- base cost, WITHOUT λ
 *   Sigma                : (N, n, n) float64        -- dense covariance per scenario
 *   B_vec                : (N,) float64             -- residual risk budget per scenario
 *   infeasible_scenario  : (N,) uint8 (0/1)         -- presolve (see ccpo_sld.hpp)
 *   lambda               : (N, n) float64           -- multipliers (input)
 *   order                : (n,) int32               -- branching order for zeta_solve
 *                           (precomputed by the caller -- only depends on
 *                           cost_base, avoids sorting it again at each call
 *                           in a training loop)
 *   R_ext                : (N, n) float64            -- external linear correction per
 *                           scenario (fixed×free cross term, see ccpo_sld.hpp
 *                           "FIX -- cross term") -- (N,n) zeros for a
 *                           ROOT subproblem (no variable fixed by
 *                           the enclosing tree).
 *
 * Outputs:
 *   subgrad_out : (N, n) float64, pre-allocated by the caller -- ∂L/∂λ_j[i]
 *   L_out       : (1,) float64 -- L(λ). NaN if feasible_out=0.
 *   feasible_out: (1,) uint8 -- 0 iff the subproblem is proven infeasible
 *                 (see SLDResult::feasible / LagrangianEval::feasible);
 *                 in that case subgrad_out is NOT written -- the Python
 *                 caller must check this flag before using subgrad_out.
 */
void evaluate_ccpo_lagrangian_c(
    int n, int N, int k, int Q, int L, int U, int min_feas,
    const double* cost_base,
    const double* Sigma,
    const double* B_vec,
    const uint8_t* infeasible_scenario,
    const double* lambda,
    const int* order,
    const double* R_ext,
    double* subgrad_out,
    double* L_out,
    uint8_t* feasible_out)
{
    std::vector<double> cost_base_v(cost_base, cost_base + n);

    std::vector<std::vector<std::vector<double>>> Sigma_v(
        N, std::vector<std::vector<double>>(n, std::vector<double>(n)));
    for (int j = 0; j < N; ++j)
        for (int i = 0; i < n; ++i)
            std::memcpy(Sigma_v[j][i].data(), Sigma + (static_cast<size_t>(j) * n + i) * n,
                        sizeof(double) * n);

    std::vector<double> B_vec_v(B_vec, B_vec + N);

    std::vector<bool> infeasible_v(N);
    for (int j = 0; j < N; ++j) infeasible_v[j] = (infeasible_scenario[j] != 0);

    std::vector<std::vector<double>> lambda_v(N, std::vector<double>(n));
    for (int j = 0; j < N; ++j)
        std::memcpy(lambda_v[j].data(), lambda + static_cast<size_t>(j) * n, sizeof(double) * n);

    std::vector<int> order_v(order, order + n);

    std::vector<std::vector<double>> R_ext_v(N, std::vector<double>(n));
    for (int j = 0; j < N; ++j)
        std::memcpy(R_ext_v[j].data(), R_ext + static_cast<size_t>(j) * n, sizeof(double) * n);

    LagrangianEval ev = evaluate_ccpo_lagrangian(
        n, N, k, Q, L, U, cost_base_v, Sigma_v, B_vec_v, min_feas,
        infeasible_v, lambda_v, order_v, R_ext_v);

    feasible_out[0] = ev.feasible ? 1 : 0;
    L_out[0] = ev.L;
    if (ev.feasible) {
        for (int j = 0; j < N; ++j)
            std::memcpy(subgrad_out + static_cast<size_t>(j) * n, ev.subgrad[j].data(),
                        sizeof(double) * n);
    }
}

/*
 * solve_ccpo_sld_c — full SLD subgradient (T iterations), to compute
 * the λ* targets of the supervised warm-up (on the pattern of
 * warmup_on_roots in train_scaled_sd_edit.py on the MKP side: verify_sld(g,T) there
 * computes a reference λ* by subgradient BEFORE training on the
 * Lagrangian loss itself).
 *
 * Same input parameters as evaluate_ccpo_lagrangian_c, plus T (number
 * of iterations), rel_tol/tol_window (same defaults as solve_ccpo_sld) and
 * lambda_init (N,n) -- 0 for a cold start. Output: lambda_star (N,n),
 * L_star (1,), feasible_out (1,).
 */
/*
 * evaluate_ccpo_lagrangian_omp_c — IDENTICAL to evaluate_ccpo_lagrangian_c
 * (same parameters, same contract), but calls evaluate_ccpo_lagrangian_omp
 * (scenario loop parallelized with OpenMP, see ccpo_sld.hpp) -- to test
 * correctness (bit-for-bit comparison of the result with the sequential version)
 * and the time gain.
 */
void evaluate_ccpo_lagrangian_omp_c(
    int n, int N, int k, int Q, int L, int U, int min_feas,
    const double* cost_base,
    const double* Sigma,
    const double* B_vec,
    const uint8_t* infeasible_scenario,
    const double* lambda,
    const int* order,
    const double* R_ext,
    double* subgrad_out,
    double* L_out,
    uint8_t* feasible_out)
{
    std::vector<double> cost_base_v(cost_base, cost_base + n);

    std::vector<std::vector<std::vector<double>>> Sigma_v(
        N, std::vector<std::vector<double>>(n, std::vector<double>(n)));
    for (int j = 0; j < N; ++j)
        for (int i = 0; i < n; ++i)
            std::memcpy(Sigma_v[j][i].data(), Sigma + (static_cast<size_t>(j) * n + i) * n,
                        sizeof(double) * n);

    std::vector<double> B_vec_v(B_vec, B_vec + N);

    std::vector<bool> infeasible_v(N);
    for (int j = 0; j < N; ++j) infeasible_v[j] = (infeasible_scenario[j] != 0);

    std::vector<std::vector<double>> lambda_v(N, std::vector<double>(n));
    for (int j = 0; j < N; ++j)
        std::memcpy(lambda_v[j].data(), lambda + static_cast<size_t>(j) * n, sizeof(double) * n);

    std::vector<int> order_v(order, order + n);

    std::vector<std::vector<double>> R_ext_v(N, std::vector<double>(n));
    for (int j = 0; j < N; ++j)
        std::memcpy(R_ext_v[j].data(), R_ext + static_cast<size_t>(j) * n, sizeof(double) * n);

    LagrangianEval ev = evaluate_ccpo_lagrangian_omp(
        n, N, k, Q, L, U, cost_base_v, Sigma_v, B_vec_v, min_feas,
        infeasible_v, lambda_v, order_v, R_ext_v);

    feasible_out[0] = ev.feasible ? 1 : 0;
    L_out[0] = ev.L;
    if (ev.feasible) {
        for (int j = 0; j < N; ++j)
            std::memcpy(subgrad_out + static_cast<size_t>(j) * n, ev.subgrad[j].data(),
                        sizeof(double) * n);
    }
}

/*
 * ccpo_zeta_timing_diag_c — DIAGNOSTIC: INDIVIDUAL time of
 * each zeta_solve(j), j=0..N-1 (sequential, timed one by one) --
 * tests the hypothesis "cost dominated by a few 'hard' scenarios (stragglers),
 * not uniform over the N scenarios". Same parameters as
 * evaluate_ccpo_lagrangian_c, output: t_ms_out (N,) -- 0.0 if
 * infeasible_scenario[j] (zeta_solve never called on it, see ccpo_sld.hpp).
 */
void ccpo_zeta_timing_diag_c(
    int n, int N, int k, int Q, int L, int U,
    const double* cost_base,
    const double* Sigma,
    const double* B_vec,
    const uint8_t* infeasible_scenario,
    const double* lambda,
    const int* order,
    const double* R_ext,
    double* t_ms_out)
{
    std::vector<double> cost_base_v(cost_base, cost_base + n);
    std::vector<std::vector<std::vector<double>>> Sigma_v(
        N, std::vector<std::vector<double>>(n, std::vector<double>(n)));
    for (int j = 0; j < N; ++j)
        for (int i = 0; i < n; ++i)
            std::memcpy(Sigma_v[j][i].data(), Sigma + (static_cast<size_t>(j) * n + i) * n,
                        sizeof(double) * n);
    std::vector<double> B_vec_v(B_vec, B_vec + N);
    std::vector<bool> infeasible_v(N);
    for (int j = 0; j < N; ++j) infeasible_v[j] = (infeasible_scenario[j] != 0);
    std::vector<std::vector<double>> lambda_v(N, std::vector<double>(n));
    for (int j = 0; j < N; ++j)
        std::memcpy(lambda_v[j].data(), lambda + static_cast<size_t>(j) * n, sizeof(double) * n);
    std::vector<int> order_v(order, order + n);
    std::vector<std::vector<double>> R_ext_v(N, std::vector<double>(n));
    for (int j = 0; j < N; ++j)
        std::memcpy(R_ext_v[j].data(), R_ext + static_cast<size_t>(j) * n, sizeof(double) * n);

    const std::vector<double> p(N, 1.0 / N);
    std::vector<double> Lambda_sum(n, 0.0);
    for (int j = 0; j < N; ++j)
        for (int i = 0; i < n; ++i) Lambda_sum[i] += lambda_v[j][i];

    for (int j = 0; j < N; ++j) {
        if (infeasible_v[j]) { t_ms_out[j] = 0.0; continue; }
        std::vector<double> cost_j(n);
        for (int i = 0; i < n; ++i)
            cost_j[i] = cost_base_v[i] + lambda_v[j][i] / p[j] - Lambda_sum[i];
        auto t0 = std::chrono::steady_clock::now();
        ZetaResult zr = zeta_solve(n, Q, k, L, U, cost_j, Sigma_v[j], B_vec_v[j], order_v, R_ext_v[j]);
        auto t1 = std::chrono::steady_clock::now();
        (void)zr;
        t_ms_out[j] = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
}

/*
 * ccpo_zeta_omp_timeline_diag_c — DIAGNOSTIC: IDENTICAL to
 * ccpo_zeta_timing_diag_c, but the loop IS parallelized with OpenMP (as
 * evaluate_ccpo_lagrangian_omp), and each iteration prints on stderr its
 * thread id + start/end time (omp_get_wtime(), absolute wall clock)
 * -- shows directly whether the threads overlap in time
 * (true parallelism) or actually run in series despite the correct thread
 * count (malloc contention? another global lock?).
 */
void ccpo_zeta_omp_timeline_diag_c(
    int n, int N, int k, int Q, int L, int U,
    const double* cost_base,
    const double* Sigma,
    const double* B_vec,
    const uint8_t* infeasible_scenario,
    const double* lambda,
    const int* order,
    const double* R_ext)
{
    std::vector<double> cost_base_v(cost_base, cost_base + n);
    std::vector<std::vector<std::vector<double>>> Sigma_v(
        N, std::vector<std::vector<double>>(n, std::vector<double>(n)));
    for (int j = 0; j < N; ++j)
        for (int i = 0; i < n; ++i)
            std::memcpy(Sigma_v[j][i].data(), Sigma + (static_cast<size_t>(j) * n + i) * n,
                        sizeof(double) * n);
    std::vector<double> B_vec_v(B_vec, B_vec + N);
    std::vector<bool> infeasible_v(N);
    for (int j = 0; j < N; ++j) infeasible_v[j] = (infeasible_scenario[j] != 0);
    std::vector<std::vector<double>> lambda_v(N, std::vector<double>(n));
    for (int j = 0; j < N; ++j)
        std::memcpy(lambda_v[j].data(), lambda + static_cast<size_t>(j) * n, sizeof(double) * n);
    std::vector<int> order_v(order, order + n);
    std::vector<std::vector<double>> R_ext_v(N, std::vector<double>(n));
    for (int j = 0; j < N; ++j)
        std::memcpy(R_ext_v[j].data(), R_ext + static_cast<size_t>(j) * n, sizeof(double) * n);

    const std::vector<double> p(N, 1.0 / N);
    std::vector<double> Lambda_sum(n, 0.0);
    for (int j = 0; j < N; ++j)
        for (int i = 0; i < n; ++i) Lambda_sum[i] += lambda_v[j][i];

    const double t_ref = omp_get_wtime();
    fprintf(stderr, "[timeline] omp_get_max_threads()=%d  N=%d  t_ref=0.0\n", omp_get_max_threads(), N);

    #pragma omp parallel for schedule(dynamic)
    for (int j = 0; j < N; ++j) {
        if (infeasible_v[j]) continue;
        std::vector<double> cost_j(n);
        for (int i = 0; i < n; ++i)
            cost_j[i] = cost_base_v[i] + lambda_v[j][i] / p[j] - Lambda_sum[i];
        const double t0 = omp_get_wtime() - t_ref;
        ZetaResult zr = zeta_solve(n, Q, k, L, U, cost_j, Sigma_v[j], B_vec_v[j], order_v, R_ext_v[j]);
        const double t1 = omp_get_wtime() - t_ref;
        (void)zr;
        fprintf(stderr, "[timeline] j=%3d thread=%2d/%2d  t0=%8.3f  t1=%8.3f  dt=%7.3f\n",
                j, omp_get_thread_num(), omp_get_num_threads(), t0, t1, t1 - t0);
    }
}

/*
 * ccpo_zeta_order_diag_c — DIAGNOSTIC: why is zeta_solve much
 * slower with lambda_GNN than with lambda=0? Hypothesis: the BRANCHING ORDER `order` is
 * computed ONCE on cost_base (see evaluate_ccpo_lagrangian) whereas zeta_solve
 * optimizes cost_j = cost_base + lambda_j/p_j - Sigma_lambda, different per scenario as soon
 * as lambda != 0: the first dive (high value first, in this order) then gives
 * a bad incumbent -> late pruning. mode=0: `order` given; mode=1: order specific to
 * each scenario, argsort(-cost_j). zeta_solve is EXACT whatever the order: the value
 * ζ_j must be identical (checked on the Python side). Outputs (N,): time in ms, nodes explored,
 * ζ value, feasibility.
 */
void ccpo_zeta_order_diag_c(
    int n, int N, int k, int Q, int L, int U, int mode,
    const double* cost_base, const double* Sigma, const double* B_vec,
    const uint8_t* infeasible_scenario, const double* lambda, const int* order,
    const double* R_ext,
    double* t_ms_out, int64_t* nodes_out, double* value_out, uint8_t* feas_out)
{
    std::vector<double> cost_base_v(cost_base, cost_base + n);
    std::vector<std::vector<std::vector<double>>> Sigma_v(
        N, std::vector<std::vector<double>>(n, std::vector<double>(n)));
    for (int j = 0; j < N; ++j)
        for (int i = 0; i < n; ++i)
            std::memcpy(Sigma_v[j][i].data(), Sigma + (static_cast<size_t>(j) * n + i) * n, sizeof(double) * n);
    std::vector<std::vector<double>> lambda_v(N, std::vector<double>(n)), R_ext_v(N, std::vector<double>(n));
    for (int j = 0; j < N; ++j) {
        std::memcpy(lambda_v[j].data(), lambda + static_cast<size_t>(j) * n, sizeof(double) * n);
        std::memcpy(R_ext_v[j].data(), R_ext + static_cast<size_t>(j) * n, sizeof(double) * n);
    }
    std::vector<int> order_v(order, order + n);
    const double pj = 1.0 / N;
    std::vector<double> Lambda_sum(n, 0.0);
    for (int j = 0; j < N; ++j)
        for (int i = 0; i < n; ++i) Lambda_sum[i] += lambda_v[j][i];

    for (int j = 0; j < N; ++j) {
        t_ms_out[j] = 0.0; nodes_out[j] = 0; value_out[j] = 0.0; feas_out[j] = 0;
        if (infeasible_scenario[j]) continue;
        std::vector<double> cost_j(n);
        for (int i = 0; i < n; ++i) cost_j[i] = cost_base_v[i] + lambda_v[j][i] / pj - Lambda_sum[i];
        std::vector<int> ord = order_v;
        if (mode == 1)
            std::sort(ord.begin(), ord.end(), [&](int a, int b) { return cost_j[a] > cost_j[b]; });
        auto t0 = std::chrono::steady_clock::now();
        ZetaResult zr = zeta_solve(n, Q, k, L, U, cost_j, Sigma_v[j], B_vec[j], ord, R_ext_v[j]);
        auto t1 = std::chrono::steady_clock::now();
        t_ms_out[j] = std::chrono::duration<double, std::milli>(t1 - t0).count();
        nodes_out[j] = zr.nodes_explored;
        value_out[j] = zr.value;
        feas_out[j] = zr.feasible ? 1 : 0;
    }
}

void ccpo_zeta_warm_diag_c(
    int n, int N, int k, int Q, int L, int U, int warm_mode,
    const double* cost_base, const double* Sigma, const double* B_vec,
    const uint8_t* infeasible_scenario, const double* lambda, const int* order,
    const double* R_ext,
    double* t_ms_out, int64_t* nodes_out, double* value_out, uint8_t* feas_out, double* warm_out)
{
    std::vector<double> cost_base_v(cost_base, cost_base + n);
    std::vector<std::vector<std::vector<double>>> Sigma_v(
        N, std::vector<std::vector<double>>(n, std::vector<double>(n)));
    for (int j = 0; j < N; ++j)
        for (int i = 0; i < n; ++i)
            std::memcpy(Sigma_v[j][i].data(), Sigma + (static_cast<size_t>(j) * n + i) * n, sizeof(double) * n);
    std::vector<std::vector<double>> lambda_v(N, std::vector<double>(n)), R_ext_v(N, std::vector<double>(n));
    for (int j = 0; j < N; ++j) {
        std::memcpy(lambda_v[j].data(), lambda + static_cast<size_t>(j) * n, sizeof(double) * n);
        std::memcpy(R_ext_v[j].data(), R_ext + static_cast<size_t>(j) * n, sizeof(double) * n);
    }
    std::vector<int> order_v(order, order + n);
    const double pj = 1.0 / N;
    std::vector<double> Lambda_sum(n, 0.0);
    for (int j = 0; j < N; ++j)
        for (int i = 0; i < n; ++i) Lambda_sum[i] += lambda_v[j][i];

    for (int j = 0; j < N; ++j) {
        t_ms_out[j] = 0.0; nodes_out[j] = 0; value_out[j] = 0.0; feas_out[j] = 0; warm_out[j] = std::nan("");
        if (infeasible_scenario[j]) continue;
        std::vector<double> cost_j(n);
        for (int i = 0; i < n; ++i) cost_j[i] = cost_base_v[i] + lambda_v[j][i] / pj - Lambda_sum[i];
        const std::vector<int>& ord = order_v;
        auto t0 = std::chrono::steady_clock::now();
        ZetaResult zr = zeta_solve(n, Q, k, L, U, cost_j, Sigma_v[j], B_vec[j], ord, R_ext_v[j], warm_mode);
        auto t1 = std::chrono::steady_clock::now();
        t_ms_out[j] = std::chrono::duration<double, std::milli>(t1 - t0).count();
        nodes_out[j] = zr.nodes_explored;
        value_out[j] = zr.value;
        feas_out[j] = zr.feasible ? 1 : 0;
        warm_out[j] = zr.warm_value;
    }
}

/*
 * ccpo_zeta_branch_diag_c — DIAGNOSTIC: effect of the BRANCHING ORDER on zeta_solve (exact
 * in all cases: ζ must be identical, checked on the Python side). strategy:
 *   0 naive increasing (0..n-1) | 1 current order (`order`, cost_base desc) | 2 cost_j[i]/sqrt(Sigma_ii) desc
 *   3 Sigma_ii increasing | 4 root q* (relaxation) decreasing | 5 DYNAMIC: argmax q* of the node, values
 *   by proximity to q* | 6 static root q* + values by proximity (isolates the effect of the value order).
 * Orders 2,3,4,6 computed PER SCENARIO. warm_mode as in zeta_solve (0/1/2).
 */
void ccpo_zeta_branch_diag_c(
    int n, int N, int k, int Q, int L, int U, int strategy, int warm_mode,
    const double* cost_base, const double* Sigma, const double* B_vec,
    const uint8_t* infeasible_scenario, const double* lambda, const int* order,
    const double* R_ext,
    double* t_ms_out, int64_t* nodes_out, double* value_out, uint8_t* feas_out)
{
    std::vector<double> cost_base_v(cost_base, cost_base + n);
    std::vector<std::vector<std::vector<double>>> Sigma_v(
        N, std::vector<std::vector<double>>(n, std::vector<double>(n)));
    for (int j = 0; j < N; ++j)
        for (int i = 0; i < n; ++i)
            std::memcpy(Sigma_v[j][i].data(), Sigma + (static_cast<size_t>(j) * n + i) * n, sizeof(double) * n);
    std::vector<std::vector<double>> lambda_v(N, std::vector<double>(n)), R_ext_v(N, std::vector<double>(n));
    for (int j = 0; j < N; ++j) {
        std::memcpy(lambda_v[j].data(), lambda + static_cast<size_t>(j) * n, sizeof(double) * n);
        std::memcpy(R_ext_v[j].data(), R_ext + static_cast<size_t>(j) * n, sizeof(double) * n);
    }
    std::vector<int> order_v(order, order + n);
    const double pj = 1.0 / N;
    std::vector<double> Lambda_sum(n, 0.0);
    for (int j = 0; j < N; ++j)
        for (int i = 0; i < n; ++i) Lambda_sum[i] += lambda_v[j][i];

    for (int j = 0; j < N; ++j) {
        t_ms_out[j] = 0.0; nodes_out[j] = 0; value_out[j] = 0.0; feas_out[j] = 0;
        if (infeasible_scenario[j]) continue;
        std::vector<double> cost_j(n);
        for (int i = 0; i < n; ++i) cost_j[i] = cost_base_v[i] + lambda_v[j][i] / pj - Lambda_sum[i];
        auto t0 = std::chrono::steady_clock::now();
        std::vector<int> ord = order_v;
        const auto& S = Sigma_v[j];
        if (strategy == 0) { for (int i = 0; i < n; ++i) ord[i] = i; }
        else if (strategy == 2) {
            std::vector<double> key(n);
            for (int i = 0; i < n; ++i) key[i] = cost_j[i] / std::sqrt(std::max(S[i][i], 1e-12));
            std::sort(ord.begin(), ord.end(), [&](int a, int b) { return key[a] > key[b]; });
        } else if (strategy == 3) {
            std::sort(ord.begin(), ord.end(), [&](int a, int b) { return S[a][a] < S[b][b]; });
        } else if (strategy == 4 || strategy == 6) {
            std::vector<double> qs;
            solve_quadratic_relaxation_bound(S, cost_j, R_ext_v[j], static_cast<double>(Q), B_vec[j], &qs);
            std::sort(ord.begin(), ord.end(), [&](int a, int b) { return qs[a] > qs[b]; });
        }
        const int var_sel = (strategy == 5) ? 1 : 0;
        const int val_sel = (strategy >= 5) ? 1 : 0;
        ZetaResult zr = zeta_solve_ex(n, Q, k, L, U, cost_j, S, B_vec[j], ord, R_ext_v[j], warm_mode, var_sel, val_sel,
                                     ccpo_zeta_config().infeas_prune);
        auto t1 = std::chrono::steady_clock::now();
        t_ms_out[j] = std::chrono::duration<double, std::milli>(t1 - t0).count();
        nodes_out[j] = zr.nodes_explored;
        value_out[j] = zr.value;
        feas_out[j] = zr.feasible ? 1 : 0;
    }
}

/* ccpo_zeta_set_config_c / ccpo_zeta_get_config_c — settings of zeta_solve from Python (tests, see ccpo_sld.hpp).
 * To be called outside a parallel section. */
void ccpo_zeta_set_config_c(int warm_mode, int branching)
{
    ccpo_zeta_config().warm_mode = warm_mode;
    ccpo_zeta_config().branching = branching;
}
void ccpo_zeta_set_config2_c(int warm_mode, int branching, int infeas_prune, int inherit_infeas)
{
    ccpo_zeta_config().warm_mode = warm_mode;
    ccpo_zeta_config().branching = branching;
    ccpo_zeta_config().infeas_prune = infeas_prune;
    ccpo_zeta_config().inherit_infeas = inherit_infeas;
}
void ccpo_zeta_get_config_c(int* warm_mode, int* branching)
{
    *warm_mode = ccpo_zeta_config().warm_mode;
    *branching = ccpo_zeta_config().branching;
}

void solve_ccpo_sld_c(
    int n, int N, int k, int Q, int L, int U, int min_feas,
    const double* cost_base,
    const double* Sigma,
    const double* B_vec,
    const uint8_t* infeasible_scenario,
    const double* R_ext,
    const double* lambda_init,
    int T,
    double rel_tol,
    int tol_window,
    double* lambda_star_out,
    double* L_out,
    uint8_t* feasible_out)
{
    std::vector<double> cost_base_v(cost_base, cost_base + n);

    std::vector<std::vector<std::vector<double>>> Sigma_v(
        N, std::vector<std::vector<double>>(n, std::vector<double>(n)));
    for (int j = 0; j < N; ++j)
        for (int i = 0; i < n; ++i)
            std::memcpy(Sigma_v[j][i].data(), Sigma + (static_cast<size_t>(j) * n + i) * n,
                        sizeof(double) * n);

    std::vector<double> B_vec_v(B_vec, B_vec + N);

    std::vector<bool> infeasible_v(N);
    for (int j = 0; j < N; ++j) infeasible_v[j] = (infeasible_scenario[j] != 0);

    std::vector<std::vector<double>> R_ext_v(N, std::vector<double>(n));
    for (int j = 0; j < N; ++j)
        std::memcpy(R_ext_v[j].data(), R_ext + static_cast<size_t>(j) * n, sizeof(double) * n);

    std::vector<std::vector<double>> lambda_v(N, std::vector<double>(n));
    for (int j = 0; j < N; ++j)
        std::memcpy(lambda_v[j].data(), lambda_init + static_cast<size_t>(j) * n, sizeof(double) * n);

    SLDResult res = solve_ccpo_sld(
        n, N, k, Q, L, U, cost_base_v, Sigma_v, B_vec_v, min_feas, infeasible_v,
        T, lambda_v, R_ext_v, rel_tol, tol_window);

    feasible_out[0] = res.feasible ? 1 : 0;
    L_out[0] = res.L_star;
    if (res.feasible) {
        for (int j = 0; j < N; ++j)
            std::memcpy(lambda_star_out + static_cast<size_t>(j) * n, res.lambda_star[j].data(),
                        sizeof(double) * n);
    }
}

}  // extern "C"
