/*
 * dld_solver.cpp — Generic pipeline of the DLD algorithm.
 *
 * DLD is the decomposed version of SLD. The original problem
 *
 *   max  c^T x   s.t.  Pr[ x ∈ X^i_1 ∩ … ∩ X^i_m ] ≥ 1−ε
 *
 * is relaxed by dualizing, for each (i,j), the consensus between the copies
 * x_{i,j} (local to each subproblem) and the mean x̄:
 *
 *   L1(λ) = Σ_{i,j} p_{i,j} θ_{i,j}(λ)
 *           − min_y { Σ_i p_i Δ_i(λ) y_i | Σ_i p_i y_i ≥ 1−ε }
 *
 * with p_{i,j} = p_i / m.
 *
 * Structure of an iteration
 * ─────────────────────────
 * (A) Λ_sum    = Σ_{i,j} λ_{i,j}                      ← global aggregate
 * (B) For each (i,j):
 *       cost_{i,j} = c + λ_{i,j}/p_{i,j} − Λ_sum      ← Lagrangian cost
 *       θ_{i,j}   = solve_theta(j, cost_{i,j})          ← max without constraint j
 *       ζ_{i,j}   = solve_zeta(i, j, cost_{i,j})        ← max with constraint j
 *       δ_{i,j}   = max(0, θ_{i,j} − ζ_{i,j})          ← lost profit
 * (C) Δ_i       = (1/m) Σ_j δ_{i,j}                   ← aggregated penalty
 *     y*, val   = greedy knapsack over Δ              ← selection of the scenarios
 * (D) L1        = Σ_{i,j} p_{i,j} θ_{i,j} − val       ← upper bound
 * (E) x̄        = Σ_{i,j} p_{i,j} x_{i,j}*             ← current consensus
 * (F) g_{i,j}  = x_{i,j}* − x̄                         ← subgradient in λ_{i,j}
 *     ||g||²   = Σ_{i,j} ||g_{i,j}||²
 * (G) Logging + stopping criteria
 * (H) Update: λ_{i,j} += step · (x̄ − x_{i,j}*)        ← descent
 */

#include "dld_solver.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <numeric>
#include <tuple>

// ── Greedy knapsack ───────────────────────────────────────────────────────────
// min Σ_i p_i z_i Δ_i  s.t.  Σ_i p_i z_i ≥ 1−ε,  z ∈ {0,1}^N
// Sorts by increasing Δ: the least expensive scenarios are selected first.
static std::pair<Vec1d, double>
knapsack_min(const Vec1d& delta, const Vec1d& p, double eps)
{
    int N = static_cast<int>(delta.size());
    std::vector<int> order(N);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(),
              [&](int a, int b){ return delta[a] < delta[b]; });

    Vec1d  z(N, 0.0);
    double cumsum = 0.0, val = 0.0;
    for (int idx : order) {
        z[idx]  = 1.0;
        cumsum += p[idx];
        val    += p[idx] * delta[idx];
        if (cumsum >= 1.0 - eps - 1e-9) break;
    }
    return {z, val};
}

// ── Generic DLD solver ──────────────────────────────────────────────────────
DLDResult solve_dld(
    DLDProblem& problem,
    int T, int log_interval, bool verbose,
    double time_limit_s, double rel_tol, int tol_window,
    double v_lower, const Vec3d& lambda_init, double target_bound)
{
    const int    d   = problem.n_vars();
    const int    N   = problem.N_scen();
    const int    m   = problem.n_constraints();
    const double eps = problem.epsilon();
    const Vec1d& p   = problem.p();
    const Vec1d& c   = problem.c();
    const double inv_m = 1.0 / m;

    // λ[i][j] ∈ R^d, initialized to zero if not provided
    Vec3d lam = lambda_init.empty()
                ? Vec3d(N, Vec2d(m, Vec1d(d, 0.0)))
                : lambda_init;

    double best_upper        = +1e18;
    double best_at_tol_check = +1e18;
    Vec3d  best_lam          = lam;

    Vec1d convergence, times_vec, gnorm_vec, zchanges_vec;
    convergence.reserve(std::min(T, 1 << 20));
    times_vec.reserve(convergence.capacity());
    gnorm_vec.reserve(convergence.capacity());
    zchanges_vec.reserve(convergence.capacity());

    Vec1d prev_y(N, 0.0);
    auto  t0 = std::chrono::high_resolution_clock::now();
    int   iters_run = 0;
    double t_zeta_theta_accum_s = 0.0;  // cf. DLDResult::t_zeta_theta_s

    // Buffers reused at each iteration
    // Lambda_sum_i is kept PER SCENARIO (N x d): weak duality
    // theta_i(0) <= mean_j theta_ij(lambda) (likewise for zeta_i) requires
    // Sum_j lambda[i][j] = 0 for EACH scenario i; a global centering
    // Sum_{i,j} lambda[i][j] = 0 does not guarantee the validity of the bound.
    Vec2d Lambda_sum_i(N, Vec1d(d));
    Vec1d cost_ij(d);

    // θ_{i,j}, δ_{i,j}, x_{i,j} and x_{i,j}^ζ (N × m × d)
    Vec2d theta_vals(N, Vec1d(m, 0.0));
    Vec2d delta_ij(N,   Vec1d(m, 0.0));
    Vec3d x_theta(N,    Vec2d(m, Vec1d(d, 0.0)));
    Vec3d x_zeta(N,     Vec2d(m, Vec1d(d, 0.0)));

    Vec1d effective_delta(N, 0.0);
    Vec1d x_bar(d);
    Vec1d y_star(N);

    for (int t = 0; t < T; ++t) {

        // ── (A) Λ_sum_i = Σ_j λ_{i,j}  (PER SCENARIO, not global) ────────────
        for (int i = 0; i < N; ++i) {
            std::fill(Lambda_sum_i[i].begin(), Lambda_sum_i[i].end(), 0.0);
            for (int j = 0; j < m; ++j)
                for (int k = 0; k < d; ++k)
                    Lambda_sum_i[i][k] += lam[i][j][k];
        }

        // ── (B) Subproblems θ_{i,j} and ζ_{i,j} ─────────────────────────────
        auto t_zeta_theta_t0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < N; ++i) {
            const double p_ij = p[i] * inv_m;
            for (int j = 0; j < m; ++j) {

                // cost_{i,j} = c + λ_{i,j}/p_{i,j} − Λ_sum_i/p_i  (centrage par scenario)
                for (int k = 0; k < d; ++k)
                    cost_ij[k] = c[k] + lam[i][j][k] / p_ij - Lambda_sum_i[i][k] / p[i];

                // θ_{i,j}: max over the base domain, without constraint j
                auto [vt, xt] = problem.solve_theta(j, cost_ij);
                theta_vals[i][j] = vt;
                x_theta[i][j]    = std::move(xt);

                // ζ_{i,j}: max over the base domain, with constraint j of scenario i
                auto [vz, xz] = problem.solve_zeta(i, j, cost_ij);
                // δ_{i,j} = profit lost by imposing constraint j
                delta_ij[i][j] = std::max(0.0, vt - vz);
                x_zeta[i][j]   = std::move(xz);
            }
        }
        t_zeta_theta_accum_s += std::chrono::duration<double>(
            std::chrono::high_resolution_clock::now() - t_zeta_theta_t0).count();

        // ── (C) Aggregated penalty per scenario + greedy knapsack ────────────
        // Δ_i = (1/m) Σ_j δ_{i,j}
        for (int i = 0; i < N; ++i) {
            double sum = 0.0;
            for (int j = 0; j < m; ++j) sum += delta_ij[i][j];
            effective_delta[i] = inv_m * sum;
        }
        double knapsack_val;
        std::tie(y_star, knapsack_val) = knapsack_min(effective_delta, p, eps);

        // ── (D) L1 = Σ_{i,j} p_{i,j} θ_{i,j} − val ─────────────────────────
        double L1 = -knapsack_val;
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < m; ++j)
                L1 += p[i] * inv_m * theta_vals[i][j];

        if (L1 < best_upper) { best_upper = L1; best_lam = lam; }
        iters_run = t + 1;

        // ── (E) x̄ = Σ_{i,j} p_{i,j} x_{i,j}* ──────────────────────────────
        // If y*_i = 1, x^ζ_{i,j} is used (scenario selected by the knapsack);
        // otherwise x^θ_{i,j} (relaxed scenario).
        std::fill(x_bar.begin(), x_bar.end(), 0.0);
        for (int i = 0; i < N; ++i) {
            const bool active = (y_star[i] > 0.5);
            for (int j = 0; j < m; ++j) {
                const Vec1d& xij = active ? x_zeta[i][j] : x_theta[i][j];
                for (int k = 0; k < d; ++k)
                    x_bar[k] += p[i] * inv_m * xij[k];
            }
        }

        // ── (F) Subgradient g_{i,j} = x_{i,j}* − x̄; computation of ||g||² ───
        // ||g||² = Σ_{i,j} ||x_{i,j}* − x̄||²
        double gnorm_sq = 0.0;
        for (int i = 0; i < N; ++i) {
            const bool active = (y_star[i] > 0.5);
            for (int j = 0; j < m; ++j) {
                const Vec1d& xij = active ? x_zeta[i][j] : x_theta[i][j];
                for (int k = 0; k < d; ++k) {
                    double g = xij[k] - x_bar[k];
                    gnorm_sq += g * g;
                }
            }
        }

        // ── (G) Logging + stopping criteria ──────────────────────────────────
        if (log_interval > 0 && t % log_interval == 0) {
            auto now = std::chrono::high_resolution_clock::now();
            convergence.push_back(L1);
            times_vec.push_back(std::chrono::duration<double>(now - t0).count());
            gnorm_vec.push_back(std::sqrt(gnorm_sq));
            double zchg = 0.0;
            for (int i = 0; i < N; ++i)
                if (std::abs(y_star[i] - prev_y[i]) > 0.5) zchg += 1.0;
            zchanges_vec.push_back(zchg);
            std::copy(y_star.begin(), y_star.end(), prev_y.begin());
        }

        if (verbose && t % 50 == 0)
            std::cout << "  iter " << t
                      << " | L1="   << L1
                      << "  best="  << best_upper
                      << "  ||g||=" << std::sqrt(gnorm_sq) << "\n";

        if (time_limit_s > 0.0 && t % 50 == 0) {
            auto now = std::chrono::high_resolution_clock::now();
            if (std::chrono::duration<double>(now - t0).count() >= time_limit_s) break;
        }

        if (rel_tol > 0.0 && tol_window > 0 && t > 0 && t % tol_window == 0) {
            double impr = best_at_tol_check - best_upper;
            if (impr / std::max(std::abs(best_upper), 1e-10) < rel_tol) break;
            best_at_tol_check = best_upper;
        }
        // Early stop: comparison with an already known bound (e.g. root GNN
        // forward) — see the symmetric doc of solve_sld (sld_solver.cpp).
        // Guard target_bound < 1e17: see the detailed comment on the SLD side
        // (without it, the stop would trigger at the 1st iteration).
        if (target_bound < 1e17 && best_upper <= target_bound) break;

        // ── (H) Descent step + update of λ_{i,j} ─────────────────────────────
        // Polyak step if v_lower is given, otherwise 1/√(t+1).
        double step;
        if (v_lower > -1e17 && gnorm_sq > 1e-14) {
            double gap = L1 - v_lower;
            step = (gap > 0.0) ? gap / gnorm_sq
                               : 1.0 / std::sqrt(static_cast<double>(t + 1));
        } else {
            step = 1.0 / std::sqrt(static_cast<double>(t + 1));
        }

        // λ_{i,j} += step · (x̄ − x_{i,j}*)   ← descente (on minimise L1)
        for (int i = 0; i < N; ++i) {
            const bool active = (y_star[i] > 0.5);
            for (int j = 0; j < m; ++j) {
                const Vec1d& xij = active ? x_zeta[i][j] : x_theta[i][j];
                for (int k = 0; k < d; ++k)
                    lam[i][j][k] += step * (x_bar[k] - xij[k]);
            }
        }
    }

    auto t1 = std::chrono::high_resolution_clock::now();

    DLDResult res;
    res.DLD_star     = best_upper;
    res.lambda_star    = std::move(best_lam);
    res.convergence    = std::move(convergence);
    res.times_s        = std::move(times_vec);
    res.gnorm_history  = std::move(gnorm_vec);
    res.z_changes      = std::move(zchanges_vec);
    res.solve_time_s   = std::chrono::duration<double>(t1 - t0).count();
    res.iterations_run = iters_run;
    res.t_zeta_theta_s = t_zeta_theta_accum_s;
    return res;
}
