#pragma once
/*
 * ccpo_sld.hpp — SLD Lagrangian bound for CCPO (scenario decomposition).
 *
 * Faithful to the MKP pattern (solver_generic/sld_base.hpp, sld_solver.cpp,
 * mkp_problem_bnb.hpp): same roles for θ_j/ζ_j/δ_j, same master (min-cost
 * knapsack over z), same subgradient loop. The breaking point with
 * MKP:
 *
 *   - MKP: ζ_i is a LINEAR 0/1 knapsack -> B&B with an LP bound per
 *     dimension (Dantzig), fast.
 *   - CCPO: ζ_j = max_{q∈D} cost'q  s.t.  q'Σ_j q ≤ B  -- QUADRATIC.
 *
 * ζ_j MUST be solved EXACTLY over the same integer set D as θ_j (no
 * continuous relaxation returned as is): otherwise nothing guarantees
 * ζ_j(λ) ≤ θ_j(λ), the inequality δ_j=θ_j-ζ_j≥0 breaks, and the reformulation as a
 * min-cost knapsack (which assumes costs δ_j≥0) is no longer valid -- the
 * bound L(λ) would lose its guarantee L(λ)≥v*. Hence:
 * ζ_j exact, WITHOUT an internal time/node budget, whatever the cost.
 *
 * The continuous relaxation (shifted ellipsoid, KKT) is used ONLY as a pruning
 * bound INSIDE the B&B that solves ζ_j exactly -- never as the
 * returned value -- exactly the role of the LP bound in MKPProblemBnB.
 *
 * FIX -- missing fixed×free cross term: at a
 * residual node (≥1 asset already fixed ACTIVE by the enclosing tree), the true
 * constraint is q_free'Sigma_j q_free + 2·r_j'q_free ≤ B_res, where r_j[a] =
 * Σ_{i fixed active} v_i·Sigma_j[i][free_vars[a]] (LINEAR term, of any
 * sign). The old version of more()/zeta_solve only removed from B
 * the fixed-fixed part (constant) and ENTIRELY omitted r_j -- a potentially
 * INVALID bound (too optimistic if r_j'q_free>0 for the optimal q)
 * as soon as at least one variable is fixed active. zeta_solve now receives
 * r_init (= r_j) and uses it BOTH in the pruning bound (already wired
 * for a generic linear term) AND in the EXACT check at the
 * leaf (which did not use it at all before) -- see zeta_solve.
 *
 * Design choice: the pruning
 * bound directly uses the DENSE submatrix of Sigma_int (the one that
 * REF checks), factorized by Cholesky on the fly -- NOT a separate
 * reconstruction through (beta_j, sigma_f_j). Crucial difference: Sigma_int is rounded
 * ENTRY BY ENTRY at generation (see generators/ccpo/discretize.py), hence slightly different
 * from an idealized rank-1 factorization rebuilt a posteriori (measured
 * gap: λ2/λ1 < 5%, see the tests of generators/ccpo). Using the dense Sigma_int
 * directly for THE BOUND guarantees that it stays valid WITH RESPECT TO WHAT
 * REF ACTUALLY CHECKS -- no risk of wrongly pruning a branch
 * that would truly be feasible. At n≤30, one Cholesky factorization per node
 * (O(n³) ≤ 27000 flops) is negligible; no need for Sherman-Morrison nor
 * to extend scenarios.txt with beta_int/sigma_f_int.
 */

#include "ccpo_presolve_exact.hpp"
#include <algorithm>
#include <array>
#include <functional>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numeric>
#include <omp.h>
#include <vector>

using SigmaTriplet3 = std::array<int, 3>;  // (i, k, val), i<=k -- same type as in gecode_bab_ccpo.hpp

// ═════════════════════════════════════════════════════════════════════════
// theta_solve — max_{q∈D} cost'q, WITHOUT risk constraint (exact, integer)
// ═════════════════════════════════════════════════════════════════════════
//
// D = { q∈Z^n : Σq_i=Q, |supp(q)|≤k, q_i∈{0}∪{L,...,U} }.
//
// Exchange argument: for a fixed support size s,
// the optimal allocation is "water-filling" -- L to each, then the
// remaining budget (Q-sL) goes first to the highest cost of the support up to U,
// then to the next one. The best support of size s is the top-s by cost
// (exchanging a member of the support for an item outside the support with a higher
// cost can only improve). All valid sizes s are tried.

struct ThetaResult {
    double value;
    std::vector<int> q;  // (n,), integer solution reaching `value`
    // false iff NO support size is structurally feasible
    // (can happen on a RESIDUAL subproblem: k_res only decreases with
    // ACTIVE fixings, not with exclusions, so n_free can become
    // < min(k_res, Q_res/L) -- latent bug found under gdb:
    // max_support = min(k,Q/L) without a cap by `n` caused an out-of-bounds
    // access to `order[idx]` when s > n. Fixed by capping by `n`, AND
    // by explicitly signaling infeasibility rather than continuing
    // silently with best.value=-infinity.
    bool feasible = true;
};

inline ThetaResult theta_solve(
    int n, int Q, int k, int L, int U, const std::vector<double>& cost)
{
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(),
              [&](int a, int b) { return cost[a] > cost[b]; });

    const int min_support = std::max(1, (Q + U - 1) / U);  // ceil(Q/U)
    const int max_support = std::min({k, Q / L, n});        // capped by n (see above)

    ThetaResult best{-std::numeric_limits<double>::infinity(), std::vector<int>(n, 0), false};

    for (int s = min_support; s <= max_support; ++s) {
        const int R = Q - s * L;  // budget beyond the floor L, to distribute
        if (R < 0 || R > s * (U - L)) continue;  // size s infeasible for Q

        std::vector<int> q(n, 0);
        double value = 0.0;
        int remaining = R;
        for (int idx = 0; idx < s; ++idx) {
            const int i = order[idx];
            const int extra = std::min(U - L, remaining);
            q[i] = L + extra;
            remaining -= extra;
            value += cost[i] * q[i];
        }
        // remaining must be exactly 0 here (R <= s*(U-L) guaranteed above,
        // and we always distribute the maximum before moving to the next one).
        if (!best.feasible || value > best.value) {
            best.value = value;
            best.q = std::move(q);
            best.feasible = true;
        }
    }
    return best;
}

// ═════════════════════════════════════════════════════════════════════════
// Dense Cholesky (M symmetric positive definite, guaranteed by construction:
// diag(psi)>0 dominates, plus a PSD rank-1 term added on top).
// ═════════════════════════════════════════════════════════════════════════

// Decomposes M = LL', returns L (lower triangular). Throws if M is
// not positive definite (should never happen here -- see above).
inline std::vector<std::vector<double>> cholesky(const std::vector<std::vector<double>>& M) {
    const int m = static_cast<int>(M.size());
    std::vector<std::vector<double>> Lmat(m, std::vector<double>(m, 0.0));
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = M[i][j];
            for (int t = 0; t < j; ++t) s -= Lmat[i][t] * Lmat[j][t];
            if (i == j) {
                if (s <= 0.0) s = 1e-12;  // numerical safeguard (PD expected by construction)
                Lmat[i][j] = std::sqrt(s);
            } else {
                Lmat[i][j] = s / Lmat[j][j];
            }
        }
    }
    return Lmat;
}

// Solves M x = b through the Cholesky factorization L (forward then backward substitution).
inline std::vector<double> cholesky_solve(const std::vector<std::vector<double>>& Lmat,
                                           const std::vector<double>& b) {
    const int m = static_cast<int>(b.size());
    std::vector<double> y(m), x(m);
    for (int i = 0; i < m; ++i) {
        double s = b[i];
        for (int t = 0; t < i; ++t) s -= Lmat[i][t] * y[t];
        y[i] = s / Lmat[i][i];
    }
    for (int i = m - 1; i >= 0; --i) {
        double s = y[i];
        for (int t = i + 1; t < m; ++t) s -= Lmat[t][i] * x[t];
        x[i] = s / Lmat[i][i];
    }
    return x;
}

// ═════════════════════════════════════════════════════════════════════════
// solve_quadratic_relaxation_bound — PRUNING bound (upper bound), not ζ_j
// ═════════════════════════════════════════════════════════════════════════
//
//   max_{q∈R^m} cost'q   s.t.   1'q = R,   q'Mq + 2 r'q ≤ Bres
//
// M dense symmetric positive definite (submatrix of Sigma_int_j restricted
// to the indices still free at this node -- see the file docstring: NO
// rank-1 reconstruction, the exact dense submatrix). Solved through KKT:
// stationarity gives q(mu,rho) = [M^{-1}cost - mu M^{-1}1]/(2rho) - M^{-1}r,
// then mu(rho) derived from the sum constraint; rho* in CLOSED FORM (formerly bisection)
// to saturate the quadratic constraint (always active here: without box
// bounds, the problem would be unbounded if it were not).

inline double solve_quadratic_relaxation_bound(
    const std::vector<std::vector<double>>& M,
    const std::vector<double>& cost,
    const std::vector<double>& r,
    double R, double Bres,
    std::vector<double>* q_out = nullptr,   // if non-null: solution q* of the relaxation (branching diagnostic)
    bool* relax_infeasible_out = nullptr)   // if non-null: true iff min{q'Mq+2r'q : 1'q=R} > Bres (+margin) -> subtree
                                            // PROVEN infeasible (relaxation ⊇ feasible set); then returns -inf
{
    const int m = static_cast<int>(cost.size());
    if (m == 0) { if (q_out) q_out->clear(); return 0.0; }  // nothing free: no residual contribution

    // PD checked STRICTLY. cholesky() replaces a pivot <= 0 by 1e-12 (silent
    // safeguard) -> wrong minimum / bound if M is not numerically positive definite. In that case: no proof
    // of infeasibility, bound +inf (no pruning) -- safe. No effect (bit for bit) when M is PD.
    {
        std::vector<std::vector<double>> Lchk;
        if (!ccpo_presolve_exact::chol_strict(M, Lchk)) {
            if (relax_infeasible_out) *relax_infeasible_out = false;
            if (q_out) q_out->assign(m, static_cast<double>(R) / m);
            return std::numeric_limits<double>::infinity();
        }
    }
    auto Lmat = cholesky(M);
    std::vector<double> ones(m, 1.0);
    std::vector<double> a = cholesky_solve(Lmat, cost);  // M^{-1} cost
    std::vector<double> e = cholesky_solve(Lmat, ones);  // M^{-1} 1
    std::vector<double> b = cholesky_solve(Lmat, r);     // M^{-1} r

    double sum_a = std::inner_product(a.begin(), a.end(), ones.begin(), 0.0);
    double sum_e = std::inner_product(e.begin(), e.end(), ones.begin(), 0.0);
    double sum_b = std::inner_product(b.begin(), b.end(), ones.begin(), 0.0);

    // Infeasibility of the continuous relaxation: EXACT minimum (closed form, convex problem on the affine
    // subspace 1'q=R) of q'Mq+2r'q: q_min = nu*M^-1 1 - M^-1 r, nu=(R+sum_b)/sum_e. If this minimum exceeds Bres
    // (margin >= 1e-6, the tolerance of the leaf test, + a relative numerical margin), no integer q fits.
    if (relax_infeasible_out) {
        const double nu = (R + sum_b) / sum_e;
        std::vector<double> qm(m);
        for (int t = 0; t < m; ++t) qm[t] = nu * e[t] - b[t];
        double qMq = 0.0, rq = 0.0;
        for (int i = 0; i < m; ++i) {
            double Mq_i = 0.0;
            for (int t = 0; t < m; ++t) Mq_i += M[i][t] * qm[t];
            qMq += qm[i] * Mq_i;
            rq += r[i] * qm[i];
        }
        const double rmin = qMq + 2.0 * rq;
        *relax_infeasible_out = (rmin > Bres + 1e-6 + 1e-9 * (std::abs(Bres) + std::abs(rmin)));
        if (*relax_infeasible_out) {
            if (q_out) q_out->clear();
            return -std::numeric_limits<double>::infinity();
        }
    }

    // Exact CLOSED FORM (replaces the bisection on rho). With q_min = nu*M^-1 1 - M^-1 r
    // (minimum of the risk on 1'q=R) and d = M^-1 cost - (sum_a/sum_e) M^-1 1 (1'd = 0), stationarity gives
    // q(rho) = q_min + t d (t = 1/(2 rho)); since M q_min + r = nu 1 and 1'd = 0:
    //   risk(q_min + t d) = rmin + t^2 g,  cost'(q_min + t d) = cost'q_min + t g,  g = d'Md = cost'd >= 0.
    // Max of cost'q under risk <= Bres:  cost'q_min + sqrt(g * (Bres - rmin)).  Exact for all g >= 0 (g = 0:
    // constant cost on the hyperplane, e.g. a single free variable -- a case where the bisection, or its bracketing, drifted).
    // Empty relaxation (Bres < rmin): empty feasible set, any value is an upper bound; cost'q_min is kept (safe).
    const double nu_c = (R + sum_b) / sum_e, ratio = sum_a / sum_e;
    std::vector<double> qmin_c(m), d_c(m);
    for (int t = 0; t < m; ++t) { qmin_c[t] = nu_c * e[t] - b[t]; d_c[t] = a[t] - ratio * e[t]; }
    double rmin_c = 0.0;
    for (int i = 0; i < m; ++i) {
        double Mq_i = 0.0;
        for (int t = 0; t < m; ++t) Mq_i += M[i][t] * qmin_c[t];
        rmin_c += qmin_c[i] * (Mq_i + 2.0 * r[i]);
    }
    const double g_c = std::max(0.0, std::inner_product(cost.begin(), cost.end(), d_c.begin(), 0.0));
    const double slack_c = std::max(0.0, Bres - rmin_c);
    // q* (only used for the branching choice): if g is at the level of the rounding noise (cost ~constant on
    // the hyperplane), d is only noise and t* = sqrt(slack/g) would amplify it -> q* = q_min. The returned VALUE keeps g as is.
    const double g_scale = std::abs(std::inner_product(cost.begin(), cost.end(), a.begin(), 0.0));
    const double tstar = (g_c > 1e-12 * g_scale && g_c > 0.0) ? std::sqrt(slack_c / g_c) : 0.0;
    if (q_out) {
        q_out->assign(m, 0.0);
        for (int t = 0; t < m; ++t) (*q_out)[t] = qmin_c[t] + tstar * d_c[t];
    }
    return std::inner_product(cost.begin(), cost.end(), qmin_c.begin(), 0.0) + std::sqrt(g_c * slack_c);
}

// ═════════════════════════════════════════════════════════════════════════
// zeta_solve — max_{q∈D} cost'q  s.t.  q'Σ_j q ≤ B   (EXACT, no budget)
// ═════════════════════════════════════════════════════════════════════════
//
// B&B along the order `order` (branching permutation, e.g. branch_order of
// CCPOSharedData); at each node, value tried from U down to L, then 0. Pruning
// through solve_quadratic_relaxation_bound on the DENSE submatrix (exact,
// no rank-1 reconstruction) restricted to the indices still free.
// NO time/node limit: runs until optimality is proven, a deliberate
// choice (see the file docstring).

struct ZetaResult {
    double value;
    std::vector<int> q;
    bool feasible;
    int64_t nodes_explored = 0;  // DEBUG: cost diagnostic
    // DIAGNOSTIC (warm_mode>=1): value of the initial greedy incumbent (NaN if none found).
    double warm_value = std::numeric_limits<double>::quiet_NaN();
    // true iff the search was INTERRUPTED by the node budget (zeta_solve_ex, node_limit>0): value/q = best
    // incumbent found (feasible=true) or nothing (feasible=false); this is NOT an exact result.
    bool aborted = false;
};

namespace ccpo_zeta_detail {

struct State {
    int n, Q, k, L, U;
    const std::vector<double>* cost;
    const std::vector<std::vector<double>>* Sigma;  // dense n×n, symmetric
    double B;
    const std::vector<int>* order;
    // r_init[i]: EXTERNAL linear correction -- interaction between asset i
    // (still free in THIS zeta_solve) and the assets already fixed by the enclosing
    // tree (more(), gecode_bab_ccpo.hpp):
    //   q'Sigma_j q = C_ff (constant, already removed from B before the call)
    //               + 2 r_init'q_free   (LINEAR, here)
    //               + q_free'Sigma_free q_free
    // Zero (vector of zeros) at the root, where no variable is fixed
    // from outside yet.
    const std::vector<double>* r_init;

    std::vector<int> q;
    double best_value = -std::numeric_limits<double>::infinity();
    std::vector<int> best_q;
    bool found = false;
    int64_t nodes_explored = 0;  // DEBUG: cost diagnostic
    // Global upper bound ζ ≤ θ (θ = same problem WITHOUT risk constraint): as soon as the incumbent
    // reaches it, it is optimal -> stop. +inf = disabled (warm_mode<2).
    double cap = std::numeric_limits<double>::infinity();
};

// Checks that there is a way to distribute `remaining_q` among
// at most `remaining_k` active slots, chosen among `n_free` free indices,
// each in {0}∪{L,...,U}. Necessary and sufficient condition: there exists
// s ∈ [max(0,?), min(remaining_k,n_free)] with s*L ≤ remaining_q ≤ s*U and
// remaining_q ≤ (n_free chosen...) -- we only look for whether a valid s exists.
inline bool feasible_to_complete(int remaining_q, int remaining_k, int n_free, int L, int U) {
    if (remaining_q == 0) return true;  // s=0 marche toujours
    int s_max = std::min(remaining_k, n_free);
    for (int s = 1; s <= s_max; ++s)
        if (s * L <= remaining_q && remaining_q <= s * U) return true;
    return false;
}

inline void recurse(State& st, int pos, int remaining_q, int remaining_k,
                     double fixed_cost, double fixed_risk, double linear_contrib,
                     std::vector<double>& r)
{
    // fixed_risk       = q_S'Sigma_SS q_S       (purely internal to THIS zeta_solve, unchanged)
    // linear_contrib   = Σ_{i∈S} r_init[i]*q_i  (interaction of q_S with the OUTSIDE --
    //                    uses the CONSTANT r_init, never the accumulated `r` below,
    //                    which mixes r_init and the internal contribution S->F and
    //                    must ONLY be used for the pruning bound, see the State docstring).
    st.nodes_explored++;
    const int n = st.n;
    if (st.found && st.best_value >= st.cap - 1e-9) return;  // incumbent = θ: optimal, nothing to prove
    if (pos == n) {
        if (remaining_q == 0 && fixed_risk + 2.0 * linear_contrib <= st.B + 1e-6
            && fixed_cost > st.best_value) {
            st.best_value = fixed_cost;
            st.best_q = st.q;
            st.found = true;
        }
        return;
    }

    const int n_free = n - pos;
    if (!feasible_to_complete(remaining_q, remaining_k, n_free, st.L, st.U)) return;

    // Pruning bound: residual subproblem on the free indices. Remaining
    // budget = B minus the internal quadratic part ALREADY committed AND the external
    // linear part ALREADY committed by S (2*linear_contrib) -- r_free carries the
    // remaining linear field (r_init + internal contribution of S) for each
    // index still free, see solve_quadratic_relaxation_bound.
    std::vector<int> free_idx(st.order->begin() + pos, st.order->end());
    const int m = static_cast<int>(free_idx.size());
    std::vector<std::vector<double>> M(m, std::vector<double>(m));
    std::vector<double> cost_free(m), r_free(m);
    for (int a = 0; a < m; ++a) {
        cost_free[a] = (*st.cost)[free_idx[a]];
        r_free[a] = r[free_idx[a]];
        for (int b = 0; b < m; ++b) M[a][b] = (*st.Sigma)[free_idx[a]][free_idx[b]];
    }
    const double bound = fixed_cost + solve_quadratic_relaxation_bound(
                                           M, cost_free, r_free,
                                           static_cast<double>(remaining_q),
                                           st.B - fixed_risk - 2.0 * linear_contrib);
    if (st.found && bound <= st.best_value + 1e-9) return;

    const int i = (*st.order)[pos];

    // q[i] = v, v from U down to L (high value first -- quickly finds a good incumbent)
    for (int v = st.U; v >= st.L; --v) {
        if (v > remaining_q || remaining_k <= 0) continue;
        double delta_risk = (*st.Sigma)[i][i] * v * v;
        for (int p = 0; p < pos; ++p) {
            const int j = (*st.order)[p];
            if (st.q[j] != 0) delta_risk += 2.0 * (*st.Sigma)[i][j] * v * st.q[j];
        }
        st.q[i] = v;
        std::vector<double> new_r = r;
        for (int l : free_idx)
            if (l != i) new_r[l] += (*st.Sigma)[i][l] * v;
        recurse(st, pos + 1, remaining_q - v, remaining_k - 1,
                fixed_cost + (*st.cost)[i] * v, fixed_risk + delta_risk,
                linear_contrib + (*st.r_init)[i] * v, new_r);
    }
    // q[i] = 0 (excluded) -- contributes neither to the internal risk nor to the external term
    st.q[i] = 0;
    recurse(st, pos + 1, remaining_q, remaining_k, fixed_cost, fixed_risk,
            linear_contrib, r);
}

// ── Initial GREEDY incumbent (warm_mode>=1) ──────────────────────────────────
// NEVER changes the value returned by zeta_solve: the B&B then looks for strictly
// better; the incumbent is only accepted if it is RE-CHECKED exactly (sum, cardinality,
// values ∈ {0}∪[L,U], risk q'Σq+2r'q ≤ B+1e-6, same test as at the leaf of recurse()).
// Principle: for each support size s, starting point = top-s water-filling of θ
// (optimal without risk); "repair" phase: while the risk exceeds B, apply the
// transfer (i->j, d units) with the best ratio risk reduction / cost loss; "improvement"
// phase: feasible transfers that increase the cost (best improvement).
// A transfer (i->j,d) preserves Σq=Q; it covers a one-unit shift, a support exchange,
// opening (inactive j receives d>=L) and closing (i gives everything). Cost O(n²·U) per iteration.
inline double risk_exact(int n, const std::vector<std::vector<double>>& S,
                         const std::vector<double>& r, const std::vector<int>& q) {
    double v = 0.0;
    for (int i = 0; i < n; ++i) {
        if (q[i] == 0) continue;
        double gi = 0.0;
        for (int j = 0; j < n; ++j) gi += S[i][j] * q[j];
        v += q[i] * (gi + 2.0 * r[i]);
    }
    return v;
}

struct GreedyIncumbent {
    bool found = false;
    double value = -std::numeric_limits<double>::infinity();
    std::vector<int> q;
};

inline GreedyIncumbent greedy_incumbent(
    int n, int Q, int k, int L, int U, const std::vector<double>& cost,
    const std::vector<std::vector<double>>& S, double B, const std::vector<double>& r)
{
    GreedyIncumbent best;
    best.q.assign(n, 0);
    std::vector<int> ord(n);
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return cost[a] > cost[b]; });
    const int s_min = std::max(1, (Q + U - 1) / U);
    const int s_max = std::min({k, Q / L, n});
    const double tolB = B + 1e-6;

    for (int s = s_min; s <= s_max; ++s) {
        const int Rb = Q - s * L;
        if (Rb < 0 || Rb > s * (U - L)) continue;
        std::vector<int> q(n, 0);
        int rem = Rb;
        for (int t = 0; t < s; ++t) {
            const int extra = std::min(U - L, rem);
            q[ord[t]] = L + extra; rem -= extra;
        }
        std::vector<double> g(n, 0.0);  // g = Σ q
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) g[i] += S[i][j] * q[j];
        auto risk_of = [&]() {
            double v = 0.0;
            for (int i = 0; i < n; ++i) v += q[i] * (g[i] + 2.0 * r[i]);
            return v;
        };
        int active = s;
        double risk = risk_of();

        // enumerates the valid transfers (i->j, d); f(i,j,d,d_risk,d_cost,active') -> void
        auto for_moves = [&](auto&& f) {
            for (int i = 0; i < n; ++i) {
                if (q[i] == 0) continue;
                for (int j = 0; j < n; ++j) {
                    if (j == i) continue;
                    for (int d = 1; d <= q[i]; ++d) {
                        const int qi2 = q[i] - d, qj2 = q[j] + d;
                        if (qi2 != 0 && qi2 < L) continue;
                        if (qj2 > U || (qj2 < L)) continue;  // qj2>=1; must be >=L
                        const int act2 = active - (qi2 == 0 ? 1 : 0) + (q[j] == 0 ? 1 : 0);
                        if (act2 > k) continue;
                        const double dr = 2.0 * d * (g[j] - g[i] + r[j] - r[i])
                                          + double(d) * d * (S[j][j] + S[i][i] - 2.0 * S[i][j]);
                        f(i, j, d, dr, (cost[j] - cost[i]) * d, act2);
                    }
                }
            }
        };
        auto apply = [&](int i, int j, int d, int act2) {
            q[i] -= d; q[j] += d; active = act2;
            for (int t = 0; t < n; ++t) g[t] += d * (S[t][j] - S[t][i]);
            risk = risk_of();  // exact recomputation from g (O(n)), no drift
        };

        // repair phase
        bool ok = (risk <= tolB);
        for (int it = 0; !ok && it < 100; ++it) {
            double best_score = 0.0; int bi = -1, bj = -1, bd = 0, ba = 0;
            for_moves([&](int i, int j, int d, double dr, double dc, int a2) {
                if (dr >= -1e-12) return;
                const double loss = -dc;
                const double score = (loss <= 1e-12) ? 1e30 - dr : (-dr) / loss;
                if (score > best_score) { best_score = score; bi = i; bj = j; bd = d; ba = a2; }
            });
            if (bi < 0) break;
            apply(bi, bj, bd, ba);
            ok = (risk <= tolB);
        }
        if (!ok) continue;
        // improvement phase (strictly increasing cost -> termination; safety cap)
        for (int it = 0; it < 200; ++it) {
            double best_gain = 1e-12; int bi = -1, bj = -1, bd = 0, ba = 0;
            for_moves([&](int i, int j, int d, double dr, double dc, int a2) {
                if (dc <= best_gain) return;
                if (risk + dr > tolB) return;
                best_gain = dc; bi = i; bj = j; bd = d; ba = a2;
            });
            if (bi < 0) break;
            apply(bi, bj, bd, ba);
        }
        // independent EXACT check (no trust in the incremental updates)
        int sum = 0, act = 0; bool valid = true;
        for (int i = 0; i < n; ++i) {
            sum += q[i];
            if (q[i] != 0) { ++act; if (q[i] < L || q[i] > U) valid = false; }
        }
        if (!valid || sum != Q || act > k) continue;
        if (risk_exact(n, S, r, q) > tolB) continue;
        double val = 0.0;
        for (int i = 0; i < n; ++i) val += cost[i] * q[i];
        if (!best.found || val > best.value) { best.found = true; best.value = val; best.q = q; }
    }
    return best;
}

}  // namespace ccpo_zeta_detail

inline ZetaResult zeta_solve(
    int n, int Q, int k, int L, int U,
    const std::vector<double>& cost,
    const std::vector<std::vector<double>>& Sigma,  // dense n×n
    double B,
    const std::vector<int>& order,
    const std::vector<double>& r_init,  // (n,) -- external linear correction, 0 at the root
    int warm_mode = 0)  // 0 = comportement historique ; 1 = + incumbent glouton ; 2 = + plafond θ
{
    ccpo_zeta_detail::State st;
    st.n = n; st.Q = Q; st.k = k; st.L = L; st.U = U;
    st.cost = &cost; st.Sigma = &Sigma; st.B = B; st.order = &order;
    st.r_init = &r_init;
    st.q.assign(n, 0);

    double warm_value = std::numeric_limits<double>::quiet_NaN();
    if (warm_mode >= 1) {
        ccpo_zeta_detail::GreedyIncumbent gi =
            ccpo_zeta_detail::greedy_incumbent(n, Q, k, L, U, cost, Sigma, B, r_init);
        if (gi.found) {
            st.best_value = gi.value; st.best_q = gi.q; st.found = true;
            warm_value = gi.value;
        }
    }
    if (warm_mode >= 2) {
        ThetaResult th = theta_solve(n, Q, k, L, U, cost);
        if (th.feasible) st.cap = th.value;
    }

    std::vector<double> r = r_init;  // seed: the linear field "seen" by an index
                                      // still free starts at r_init, then accumulates
                                      // the contribution of the internal fixings S->F.
    ccpo_zeta_detail::recurse(st, 0, Q, k, 0.0, 0.0, 0.0, r);

    if (!st.found) return {0.0, std::vector<int>(n, 0), false, st.nodes_explored, warm_value};
    return {st.best_value, st.best_q, true, st.nodes_explored, warm_value};
}

// ── Configuration of zeta_solve for all the evaluations of L(λ) ──
// PRODUCTION DEFAULT = (warm_mode 2, branching 1): greedy incumbent + cap ζ ≤ θ + DYNAMIC
// branching (all EXACT: ζ identical to the old solver, checked on 64 nodes x 7 strategies, 0 difference).
// Used by evaluate_ccpo_lagrangian(_omp) -> SLD, batched GNN driver,
// Python bindings, AND by the FEAS_ONLY mode. Does NOT AFFECT the REF mode (Gecode alone, no zeta_solve).
// Back to the old behavior: CCPO_ZETA_WARM=0 CCPO_ZETA_BRANCH=0 (environment variables, read ONCE
// at first use -> read-only afterwards, thread-safe under OpenMP), or ccpo_zeta_set_config(0,0).
//   warm_mode : 0 historical | 1 + greedy incumbent | 2 + greedy incumbent + θ cap
//   branching : 0 given `order`, values U..L,0 | 1 DYNAMIC (zeta_solve_ex: argmax q* of the node,
//               values by proximity to q*)
//   infeas_prune : 1 = zeta_solve_ex prunes the subtrees whose continuous relaxation is infeasible (exact; no effect if branching=0)
//   inherit_infeas : 1 = an infeasibility proof of a scenario is INHERITED (λ-independent, monotone in the tree):
//                    z_j fixed to 0 in the Gecode space (GNN driver) and excluded from the following iterations (SLD loop)
//   scip_mode : 0 = disabled (default); 1 = HYBRID: zeta_solve_ex with a node budget scip_nodes; if exceeded AND if a feasible
//               incumbent exists AND n_free >= scip_nf0 -> SCIP (through the hook, see scip_zeta.cpp); fallback to the full B&B if
//               SCIP fails. Only has an effect if the binary installed the hook (CCPO_WITH_SCIP) and if branching=1.
//   scip_nodes / scip_nf0 / scip_tlim : node budget (~1.8 µs/node: 6000 ≈ 10 ms), n_free threshold, SCIP time limit (s)
struct CCPOZetaConfig {
    int warm_mode = 2; int branching = 1; int infeas_prune = 1; int inherit_infeas = 1;
    int scip_mode = 0; long long scip_nodes = 6000; int scip_nf0 = 11; double scip_tlim = 20.0;
    // PRUNING-DRIVEN evaluation of L(λ) in the batched driver (see evaluate_ccpo_lagrangian_lazy_omp).
    // lazy = 0: exact computation of all ζ_j (default, historical behavior); 1: bracketing + refinement until a decision.
    // lazy_check = 1: ALSO computes the exact L and counts the inconsistencies (validation; costs the exact computation).
    int lazy = 0; int lazy_check = 0;
    // node_theta = 1 -> in zeta_solve_ex, node bound = fixed cost + min(continuous relaxation, residual θ),
    // residual θ = integer max of the cost over the free assets WITHOUT the variance constraint (theta_solve, exact: bounds L..U,
    // cardinality, integrality). Valid upper bound -> ζ unchanged (exact); 0 = historical behavior.
    int node_theta = 0;
};
inline CCPOZetaConfig ccpo_zeta_config_from_env() {
    CCPOZetaConfig c;
    if (const char* e = std::getenv("CCPO_ZETA_WARM"))   c.warm_mode = std::atoi(e);
    if (const char* e = std::getenv("CCPO_ZETA_BRANCH")) c.branching = std::atoi(e);
    if (const char* e = std::getenv("CCPO_ZETA_INFEAS_PRUNE")) c.infeas_prune = std::atoi(e);
    if (const char* e = std::getenv("CCPO_ZETA_INHERIT")) c.inherit_infeas = std::atoi(e);
    if (const char* e = std::getenv("CCPO_ZETA_SCIP")) c.scip_mode = std::atoi(e);
    if (const char* e = std::getenv("CCPO_ZETA_SCIP_NODES")) c.scip_nodes = std::atoll(e);
    if (const char* e = std::getenv("CCPO_ZETA_SCIP_NF0")) c.scip_nf0 = std::atoi(e);
    if (const char* e = std::getenv("CCPO_ZETA_SCIP_TLIM")) c.scip_tlim = std::atof(e);
    if (const char* e = std::getenv("CCPO_ZETA_LAZY")) c.lazy = std::atoi(e);
    if (const char* e = std::getenv("CCPO_ZETA_NODE_THETA")) c.node_theta = std::atoi(e);
    if (const char* e = std::getenv("CCPO_ZETA_LAZY_CHECK")) c.lazy_check = std::atoi(e);
    return c;
}
inline CCPOZetaConfig& ccpo_zeta_config() { static CCPOZetaConfig c = ccpo_zeta_config_from_env(); return c; }

// ═════════════════════════════════════════════════════════════════════════
// zeta_solve_ex — EXPERIMENTAL variant (diagnostic of the branching order)
// ═════════════════════════════════════════════════════════════════════════
// Same problem, same pruning bound, same exactness as zeta_solve; only the choice of the
// variable changes (var_sel: 0 = 1st of the free list, order `order`; 1 = DYNAMIC: largest component
// of the solution q* of the relaxation of the node) together with the value order (val_sel: 0 = U..L then 0;
// 1 = by proximity to q*_i, ties: highest value first). The free assets are kept in
// a list (no longer a suffix of `order` in dynamic mode). Not used in production.
namespace ccpo_zeta_ex {
struct StateX {
    int n, Q, k, L, U;
    const std::vector<double>* cost;
    const std::vector<std::vector<double>>* Sigma;
    double B;
    const std::vector<double>* r_init;
    int var_sel = 0, val_sel = 0;
    bool prune_infeas = false;   // pruning of the subtrees whose continuous relaxation is infeasible
    bool node_theta = false;     // node bound strengthened by the residual θ (see CCPOZetaConfig::node_theta)
    int64_t node_limit = 0;      // >0: abort (aborted=true) beyond this number of nodes (SCIP hybrid)
    bool aborted = false;
    std::vector<int> q;
    double best_value = -std::numeric_limits<double>::infinity();
    std::vector<int> best_q;
    bool found = false;
    int64_t nodes = 0;
    double cap = std::numeric_limits<double>::infinity();
};

inline void recurse_x(StateX& st, const std::vector<int>& free_list, int remaining_q, int remaining_k,
                      double fixed_cost, double fixed_risk, double linear_contrib, std::vector<double>& r)
{
    if (st.aborted) return;
    st.nodes++;
    if (st.node_limit > 0 && st.nodes > st.node_limit) { st.aborted = true; return; }
    if (st.found && st.best_value >= st.cap - 1e-9) return;
    const int m = static_cast<int>(free_list.size());
    if (m == 0) {
        if (remaining_q == 0 && fixed_risk + 2.0 * linear_contrib <= st.B + 1e-6 && fixed_cost > st.best_value) {
            st.best_value = fixed_cost; st.best_q = st.q; st.found = true;
        }
        return;
    }
    if (!ccpo_zeta_detail::feasible_to_complete(remaining_q, remaining_k, m, st.L, st.U)) return;

    std::vector<std::vector<double>> M(m, std::vector<double>(m));
    std::vector<double> cost_free(m), r_free(m);
    for (int a = 0; a < m; ++a) {
        cost_free[a] = (*st.cost)[free_list[a]];
        r_free[a] = r[free_list[a]];
        for (int b = 0; b < m; ++b) M[a][b] = (*st.Sigma)[free_list[a]][free_list[b]];
    }
    std::vector<double> qstar;
    bool relax_infeasible = false;
    double bound = fixed_cost + solve_quadratic_relaxation_bound(
        M, cost_free, r_free, static_cast<double>(remaining_q),
        st.B - fixed_risk - 2.0 * linear_contrib, &qstar, st.prune_infeas ? &relax_infeasible : nullptr);
    if (relax_infeasible) return;   // no q (even continuous) satisfies the risk: infeasible subtree
    if (st.node_theta) {            // residual θ: integer max without variance over the free ones (exact upper bound of the subtree)
        const double th_res = (remaining_q == 0) ? 0.0
            : theta_solve(m, remaining_q, remaining_k, st.L, st.U, cost_free).value;   // −∞ impossible here (feasible_to_complete)
        if (std::isfinite(th_res)) bound = std::min(bound, fixed_cost + th_res);
    }
    if (st.found && bound <= st.best_value + 1e-9) return;

    int pick = 0;
    if (st.var_sel == 1)
        for (int a = 1; a < m; ++a) if (qstar[a] > qstar[pick]) pick = a;
    const int i = free_list[pick];
    std::vector<int> rest = free_list;
    rest.erase(rest.begin() + pick);

    std::vector<int> vals;
    for (int v = st.U; v >= st.L; --v) vals.push_back(v);
    vals.push_back(0);
    if (st.val_sel == 1) {
        const double t = qstar[pick];
        std::stable_sort(vals.begin(), vals.end(), [&](int a, int b) {
            return std::abs(a - t) < std::abs(b - t);
        });
    }
    for (int v : vals) {
        if (st.aborted) return;
        if (v == 0) {
            st.q[i] = 0;
            recurse_x(st, rest, remaining_q, remaining_k, fixed_cost, fixed_risk, linear_contrib, r);
            continue;
        }
        if (v > remaining_q || remaining_k <= 0) continue;
        // r[i]-r_init[i] = Σ_{j fixed active} Σ_ij q_j  (see the update of new_r below)
        const double delta_risk = (*st.Sigma)[i][i] * v * v + 2.0 * v * (r[i] - (*st.r_init)[i]);
        st.q[i] = v;
        std::vector<double> new_r = r;
        for (int l : rest) new_r[l] += (*st.Sigma)[i][l] * v;
        recurse_x(st, rest, remaining_q - v, remaining_k - 1, fixed_cost + (*st.cost)[i] * v,
                  fixed_risk + delta_risk, linear_contrib + (*st.r_init)[i] * v, new_r);
    }
    st.q[i] = 0;
}
}  // namespace ccpo_zeta_ex

inline ZetaResult zeta_solve_ex(
    int n, int Q, int k, int L, int U, const std::vector<double>& cost,
    const std::vector<std::vector<double>>& Sigma, double B, const std::vector<int>& order,
    const std::vector<double>& r_init, int warm_mode, int var_sel, int val_sel, int infeas_prune = 0,
    int64_t node_limit = 0)
{
    ccpo_zeta_ex::StateX st;
    st.prune_infeas = (infeas_prune != 0);
    st.node_theta = (ccpo_zeta_config().node_theta != 0);
    st.node_limit = node_limit;
    st.n = n; st.Q = Q; st.k = k; st.L = L; st.U = U;
    st.cost = &cost; st.Sigma = &Sigma; st.B = B; st.r_init = &r_init;
    st.var_sel = var_sel; st.val_sel = val_sel;
    st.q.assign(n, 0);
    double warm_value = std::numeric_limits<double>::quiet_NaN();
    if (warm_mode >= 1) {
        ccpo_zeta_detail::GreedyIncumbent gi = ccpo_zeta_detail::greedy_incumbent(n, Q, k, L, U, cost, Sigma, B, r_init);
        if (gi.found) { st.best_value = gi.value; st.best_q = gi.q; st.found = true; warm_value = gi.value; }
    }
    if (warm_mode >= 2) {
        ThetaResult th = theta_solve(n, Q, k, L, U, cost);
        if (th.feasible) st.cap = th.value;
    }
    std::vector<double> r = r_init;
    ccpo_zeta_ex::recurse_x(st, order, Q, k, 0.0, 0.0, 0.0, r);
    ZetaResult out;
    out.nodes_explored = st.nodes; out.warm_value = warm_value; out.aborted = st.aborted;
    if (!st.found) { out.value = 0.0; out.q.assign(n, 0); out.feasible = false; }
    else { out.value = st.best_value; out.q = st.best_q; out.feasible = true; }
    return out;
}


// SCIP hook (installed by the binary if compiled with SCIP, see scip_zeta.cpp): solves max c'q (same problem as zeta_solve) with a
// MIQCP solver, with (init_q, init_val) as initial solution. Returns: 0 optimal (primal/dual valid, q checked exactly),
// 1 infeasible, 2 limit, 3 error. No #ifdef here (avoids any ODR violation between compilation units).
using ScipZetaFn = int (*)(int n, int Q, int k, int L, int U, const std::vector<double>& cost,
                           const std::vector<std::vector<double>>& Sigma, double B, const std::vector<double>& r,
                           const std::vector<int>& init_q, double init_val, double tlim,
                           std::vector<int>& q_out, double& primal, double& dual);
inline ScipZetaFn& ccpo_scip_hook() { static ScipZetaFn f = nullptr; return f; }

struct CCPOZetaStats {                       // global counters (diagnostic; atomic, readable at the end of the run)
    std::atomic<long long> calls{0};         // zeta_solve_cfg calls in hybrid mode (n_free >= nf0)
    std::atomic<long long> aborted{0};       // node budget exceeded
    std::atomic<long long> scip_ok{0};       // solved by SCIP (optimal, checked)
    std::atomic<long long> scip_fail{0};     // SCIP failed/hit a limit/not checked -> fallback to the full B&B
    std::atomic<long long> no_incumbent{0};  // budget exceeded without an incumbent -> full B&B (no SCIP)
    std::atomic<long long> scip_ns{0};       // time spent in SCIP (ns, cumulated over the threads)
    // pruning-driven (lazy) evaluation:
    std::atomic<long long> lazy_evals{0};        // evaluations of L in lazy mode (excluding the nodes proven infeasible upfront)
    std::atomic<long long> lazy_prune_cheap{0};  // decided « prune » by the initial bracketing (no exact ζ)
    std::atomic<long long> lazy_keep_cheap{0};   // decided « keep » by the initial bracketing (no exact ζ)
    std::atomic<long long> lazy_refined{0};      // evaluations that required exact ζ
    std::atomic<long long> lazy_exact_solves{0}; // exact ζ solved (sum)
    std::atomic<long long> lazy_scen{0};         // eligible scenarios seen (sum)
    std::atomic<long long> lazy_check_bad{0};    // lazy_check: decision ≠ exact one, or L_lazy < L_exact
    std::atomic<long long> lazy_check_n{0};      // lazy_check: evaluations checked
    std::atomic<long long> lazy_fallback{0};     // safeguard: non-finite L⁺ -> fallback to the exact evaluation
};
inline CCPOZetaStats& ccpo_zeta_stats() { static CCPOZetaStats st; return st; }

inline ZetaResult zeta_solve_cfg(
    int n, int Q, int k, int L, int U, const std::vector<double>& cost,
    const std::vector<std::vector<double>>& Sigma, double B, const std::vector<int>& order,
    const std::vector<double>& r_init)
{
    const CCPOZetaConfig& c = ccpo_zeta_config();
    if (c.branching == 1) {
        const bool hybrid = (c.scip_mode == 1 && ccpo_scip_hook() != nullptr && n >= c.scip_nf0 && c.scip_nodes > 0);
        if (!hybrid)
            return zeta_solve_ex(n, Q, k, L, U, cost, Sigma, B, order, r_init, c.warm_mode, 1, 1, c.infeas_prune);
        ccpo_zeta_stats().calls++;
        ZetaResult zr = zeta_solve_ex(n, Q, k, L, U, cost, Sigma, B, order, r_init, c.warm_mode, 1, 1, c.infeas_prune,
                                      static_cast<int64_t>(c.scip_nodes));
        if (!zr.aborted) return zr;                       // finished within the budget: exact, as without the hybrid
        ccpo_zeta_stats().aborted++;
        if (zr.feasible) {                                // infeasibility proofs are never delegated to SCIP
            std::vector<int> qs; double primal = 0.0, dual = 0.0;
            const auto t0 = std::chrono::steady_clock::now();
            const int rc = ccpo_scip_hook()(n, Q, k, L, U, cost, Sigma, B, r_init, zr.q, zr.value, c.scip_tlim, qs, primal, dual);
            ccpo_zeta_stats().scip_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
            // accepted only if optimal, checked (by the hook) and with a negligible primal-dual gap; the returned value is the UPPER BOUND
            // max(primal, dual) (valid for L(lambda)), the primal q is used for the subgradient.
            const double tol = 1e-6 * std::max(1.0, std::abs(primal));
            if (rc == 0 && !qs.empty() && std::isfinite(primal) && std::isfinite(dual) && dual >= primal - tol && dual - primal <= tol
                && primal >= zr.value - tol) {
                ccpo_zeta_stats().scip_ok++;
                ZetaResult out;
                out.value = std::max(primal, dual); out.q = qs; out.feasible = true;
                out.nodes_explored = zr.nodes_explored; out.warm_value = zr.warm_value;
                return out;
            }
            ccpo_zeta_stats().scip_fail++;
        } else {
            ccpo_zeta_stats().no_incumbent++;
        }
        // repli : B&B complet sans budget (exact)
        return zeta_solve_ex(n, Q, k, L, U, cost, Sigma, B, order, r_init, c.warm_mode, 1, 1, c.infeas_prune);
    }
    return zeta_solve(n, Q, k, L, U, cost, Sigma, B, order, r_init, c.warm_mode);
}

// ═════════════════════════════════════════════════════════════════════════
// Presolve — eliminates the PROVABLY infeasible scenarios (z_j=0 forced)
// ═════════════════════════════════════════════════════════════════════════
//
// The feasibility of ζ_j (∃q∈D : q'Σ_j q ≤ B) does NOT depend on λ -- it is a
// fixed property of the scenario, computable ONCE before REF/BOUND (fixing
// variables in the outer tree can only
// SHRINK the feasible set, never enlarge it -- a scenario infeasible
// at the root stays so at every descendant node).
//
// Test: min_{0≤q≤U, Σq=Q} q'Σ_j q  >  B  ⟹  scenario proven infeasible.
// Valid relaxation (D ⊆ {0≤q≤U, Σq=Q}: box without the floor L, without
// cardinality) -- this is not an upper bound on the true integer minimum,
// it is a LOWER BOUND (the true minimum over D can only be ≥ this result),
// so if even this lower bound exceeds B, the true minimum does too -- with no risk
// of a false positive (wrongly eliminating a feasible scenario).
//
// Convex active set (bound, box, equality) -- convergence in at most n+2
// iterations, each one an O(n³) Cholesky solve. Measured: ~0.02 ms/scenario at
// n=30 -- negligible compared with the cost of zeta_solve on a hard case.

inline double presolve_min_variance_box(
    int n, double Q, double U, const std::vector<std::vector<double>>& Sigma)
{
    std::vector<char> fixed(n, 0);  // 0=free, 1=fixed at 0, 2=fixed at U
    std::vector<double> qval(n, 0.0);

    for (int iter = 0; iter < n + 2; ++iter) {
        std::vector<int> free_idx;
        double fixed_sum = 0.0;
        for (int i = 0; i < n; ++i) {
            if (fixed[i] == 0) free_idx.push_back(i);
            else fixed_sum += qval[i];
        }
        const int m = static_cast<int>(free_idx.size());
        if (m == 0) break;
        const double R = Q - fixed_sum;

        std::vector<std::vector<double>> M(m, std::vector<double>(m));
        std::vector<double> r(m, 0.0);
        for (int a = 0; a < m; ++a) {
            for (int b = 0; b < m; ++b) M[a][b] = Sigma[free_idx[a]][free_idx[b]];
            for (int i = 0; i < n; ++i)
                if (fixed[i]) r[a] += Sigma[free_idx[a]][i] * qval[i];
        }

        auto Lmat = cholesky(M);
        std::vector<double> ones(m, 1.0);
        std::vector<double> e = cholesky_solve(Lmat, ones);
        std::vector<double> b = cholesky_solve(Lmat, r);
        const double sum_e = std::inner_product(e.begin(), e.end(), ones.begin(), 0.0);
        const double sum_b = std::inner_product(b.begin(), b.end(), ones.begin(), 0.0);
        const double mu = 2.0 * (R + sum_b) / sum_e;

        bool any_violation = false;
        for (int a = 0; a < m; ++a) {
            const double q_a = mu / 2.0 * e[a] - b[a];
            if (q_a < -1e-9) {
                fixed[free_idx[a]] = 1; qval[free_idx[a]] = 0.0; any_violation = true;
            } else if (q_a > U + 1e-9) {
                fixed[free_idx[a]] = 2; qval[free_idx[a]] = U; any_violation = true;
            } else {
                qval[free_idx[a]] = q_a;
            }
        }
        if (!any_violation) break;
    }

    double value = 0.0;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) value += Sigma[i][j] * qval[i] * qval[j];
    return value;
}

// ═════════════════════════════════════════════════════════════════════════
// solve_ccpo_sld — subgradient loop, scenario decomposition
// ═════════════════════════════════════════════════════════════════════════
//
// Faithful to the MKP pattern (sld_solver.cpp) -- same reformulation as a
// min-cost knapsack over z (problem-agnostic), same centering reparameterization,
// same decreasing step rule 1/√(t+1), same "best iterate" (best_upper).
// Only θ_j/ζ_j change in nature (see ccpo_sld.hpp, above).
//
// p_j = 1/N (uniform) -- consistent with the SAA chance constraint
// Σ_j z_j ≥ ⌈(1-ε)N⌉ (a count, not a weighted sum).
//
// Presolve-infeasible scenarios (infeasible_scenario[j]=true): never
// eligible for z_j=1 (excluded from the knapsack), always contribute θ_j --
// zeta_solve is NEVER called on them (direct saving).

struct SLDResult {
    double L_star;                                     // best (= smallest) bound seen
    std::vector<std::vector<double>> lambda_star;      // (N,n) -- lambda l'ayant atteinte
    int iterations_run;
    // false iff this RESIDUAL subproblem is proven infeasible (fewer than
    // min_feas eligible scenarios remain actually satisfiable once
    // the variables already fixed are taken into account -- independent of λ:
    // the feasibility of zeta_j never depends on λ, so
    // a single evaluation is enough to conclude). If false, L_star/lambda_star
    // are meaningless -- the caller must treat the node as an immediate
    // failure, NOT post a bound computed from infinite values
    // (this caused a Gecode::Int::OutOfLimits crash, now fixed).
    bool feasible = true;
};

// ═════════════════════════════════════════════════════════════════════════
// evaluate_ccpo_lagrangian — "one-shot" evaluation of L(λ), for a GIVEN λ
// ═════════════════════════════════════════════════════════════════════════
//
// Basic building block extracted from the subgradient loop (used by
// solve_ccpo_sld below) and meant to be called directly from
// outside -- in particular from a Python binding for training a
// GNN: `L(λ)` is a VALID
// UPPER bound for ANY λ (weak duality) -- a GNN can therefore propose any λ without the risk
// of breaking validity, only the TIGHTNESS of the bound depends on the quality
// of λ. The returned subgradient allows training through the envelope
// theorem (analytical backward, without differentiating the combinatorial code
// theta_solve/zeta_solve itself) -- same mechanism as MKP
// (lagrangian_sld_cpp + loss.backward()).
//
// `order` (branching order for zeta_solve) is a parameter rather than
// recomputed here: it only depends on cost_base (fixed for the whole subtree),
// avoids sorting it again at each call in a training loop.

struct LagrangianEval {
    double L;                                     // L(λ) -- valid bound for THIS λ
    std::vector<std::vector<double>> subgrad;     // (N,n) : ∂L/∂λ_j[i] = x_j*[i] - x̄[i]
    bool feasible = true;                         // false iff residual subproblem proven infeasible
    // (N,): 1 iff zeta_solve PROVED scenario j infeasible at this node (independent of λ; also true for
    // any descendant) -> to be inherited (see CCPOZetaConfig::inherit_infeas). Empty if not filled.
    std::vector<uint8_t> infeasible_found;
};

inline LagrangianEval evaluate_ccpo_lagrangian(
    int n, int N, int k, int Q, int L, int U,
    const std::vector<double>& cost_base,
    const std::vector<std::vector<std::vector<double>>>& Sigma,
    const std::vector<double>& B_vec,
    int min_feas,
    const std::vector<bool>& infeasible_scenario,
    const std::vector<std::vector<double>>& lambda,
    const std::vector<int>& order,
    const std::vector<std::vector<double>>& R_ext)  // (N,n) -- external linear
                                                      // correction per scenario, see
                                                      // zeta_solve::r_init. Always
                                                      // (N,n) zeros at the root.
{
    const std::vector<double> p(N, 1.0 / N);

    std::vector<double> Lambda_sum(n, 0.0);
    for (int j = 0; j < N; ++j)
        for (int i = 0; i < n; ++i) Lambda_sum[i] += lambda[j][i];

    std::vector<double> theta_val(N, 0.0), delta(N, 0.0);
    std::vector<std::vector<int>> theta_q(N), sel_q(N);
    std::vector<uint8_t> infeas_found(N, 0);
    int n_feasible_eligible = 0;

    for (int j = 0; j < N; ++j) {
        std::vector<double> cost_j(n);
        for (int i = 0; i < n; ++i)
            cost_j[i] = cost_base[i] + lambda[j][i] / p[j] - Lambda_sum[i];

        ThetaResult tr = theta_solve(n, Q, k, L, U, cost_j);
        theta_val[j] = tr.value;
        theta_q[j] = tr.q;

        if (infeasible_scenario[j]) {
            delta[j] = std::numeric_limits<double>::infinity();  // never selected
            sel_q[j] = tr.q;                                     // sans objet (z_j=0 toujours)
            continue;
        }
        ZetaResult zr = zeta_solve_cfg(n, Q, k, L, U, cost_j, Sigma[j], B_vec[j], order, R_ext[j]);
        if (!zr.feasible) {
            infeas_found[j] = 1;
            // Can legitimately happen on a RESIDUAL subproblem (see the
            // docstring of SLDResult::feasible) -- the feasibility of ζ_j does
            // not depend on λ, so this conclusion is valid for any λ.
            delta[j] = std::numeric_limits<double>::infinity();
            sel_q[j] = tr.q;
            continue;
        }
        ++n_feasible_eligible;
        delta[j] = std::max(0.0, theta_val[j] - zr.value);
        sel_q[j] = zr.q;
    }

    if (n_feasible_eligible < min_feas) {
        // Fewer than min_feas scenarios can be satisfied even when
        // ignoring any return trade-off -- RESIDUAL subproblem
        // proven infeasible, independently of λ. DO NOT continue towards
        // knap_cost=+∞/L=-∞ (this caused a Gecode::Int::OutOfLimits crash,
        // now fixed).
        return {std::numeric_limits<double>::quiet_NaN(), {}, false, infeas_found};
    }

    // ── Master: min-cost knapsack, exact by sorting (see sld_solver.cpp) ──
    std::vector<int> eligible;
    for (int j = 0; j < N; ++j)
        if (!infeasible_scenario[j]) eligible.push_back(j);
    std::sort(eligible.begin(), eligible.end(),
              [&](int a, int b) { return delta[a] < delta[b]; });

    std::vector<char> z(N, 0);
    double knap_cost = 0.0;
    for (int idx = 0; idx < min_feas && idx < static_cast<int>(eligible.size()); ++idx) {
        const int j = eligible[idx];
        z[j] = 1;
        knap_cost += p[j] * delta[j];
    }

    double sum_p_theta = 0.0;
    for (int j = 0; j < N; ++j) sum_p_theta += p[j] * theta_val[j];
    const double L1 = sum_p_theta - knap_cost;

    // x̄ and subgradient: x_j* = zeta solution if z_j=1 (kept), otherwise theta.
    std::vector<double> x_bar(n, 0.0);
    std::vector<std::vector<double>> x_star(N, std::vector<double>(n));
    for (int j = 0; j < N; ++j) {
        const std::vector<int>& chosen = z[j] ? sel_q[j] : theta_q[j];
        for (int i = 0; i < n; ++i) {
            x_star[j][i] = chosen[i];
            x_bar[i] += p[j] * chosen[i];
        }
    }

    std::vector<std::vector<double>> subgrad(N, std::vector<double>(n));
    for (int j = 0; j < N; ++j)
        for (int i = 0; i < n; ++i)
            subgrad[j][i] = x_star[j][i] - x_bar[i];

    return {L1, subgrad, true, infeas_found};
}

// ═════════════════════════════════════════════════════════════════════════
// evaluate_ccpo_lagrangian_omp — IDENTICAL to evaluate_ccpo_lagrangian
// above, scenario loop (theta_solve + zeta_solve) parallelized with
// OpenMP (same scheme as solve_zeta_batch on the MKP side, solver_bab/mkp/bnb_solver.cpp).
//
// Each iteration j writes ONLY into theta_val[j]/theta_q[j]/
// delta[j]/sel_q[j] (disjoint indices, pre-allocated before the loop) --
// no dependence between iterations, hence parallelizable without a critical
// section or lock. Only n_feasible_eligible is shared -- reduction.
// theta_solve/zeta_solve are pure functions (no mutable static/global
// state, checked) -- thread-safe as they are.
//
// The "master" part (sort + min-cost knapsack over δ_j, after the loop)
// stays sequential: cost O(N log N), negligible compared with N calls to
// zeta_solve (each potentially seconds for an exact quadratic B&B
// without budget -- up to ~55 s per call measured on the largest cells).
// ═════════════════════════════════════════════════════════════════════════

inline LagrangianEval evaluate_ccpo_lagrangian_omp(
    int n, int N, int k, int Q, int L, int U,
    const std::vector<double>& cost_base,
    const std::vector<std::vector<std::vector<double>>>& Sigma,
    const std::vector<double>& B_vec,
    int min_feas,
    const std::vector<bool>& infeasible_scenario,
    const std::vector<std::vector<double>>& lambda,
    const std::vector<int>& order,
    const std::vector<std::vector<double>>& R_ext)
{
    const std::vector<double> p(N, 1.0 / N);

    std::vector<double> Lambda_sum(n, 0.0);
    for (int j = 0; j < N; ++j)
        for (int i = 0; i < n; ++i) Lambda_sum[i] += lambda[j][i];

    std::vector<double> theta_val(N, 0.0), delta(N, 0.0);
    std::vector<std::vector<int>> theta_q(N), sel_q(N);
    std::vector<uint8_t> infeas_found(N, 0);
    int n_feasible_eligible = 0;

    #pragma omp parallel for schedule(dynamic) reduction(+:n_feasible_eligible)
    for (int j = 0; j < N; ++j) {
        std::vector<double> cost_j(n);
        for (int i = 0; i < n; ++i)
            cost_j[i] = cost_base[i] + lambda[j][i] / p[j] - Lambda_sum[i];

        ThetaResult tr = theta_solve(n, Q, k, L, U, cost_j);
        theta_val[j] = tr.value;
        theta_q[j] = tr.q;

        if (infeasible_scenario[j]) {
            delta[j] = std::numeric_limits<double>::infinity();
            sel_q[j] = tr.q;
            continue;
        }
        ZetaResult zr = zeta_solve_cfg(n, Q, k, L, U, cost_j, Sigma[j], B_vec[j], order, R_ext[j]);
        if (!zr.feasible) {
            infeas_found[j] = 1;
            delta[j] = std::numeric_limits<double>::infinity();
            sel_q[j] = tr.q;
            continue;
        }
        ++n_feasible_eligible;
        delta[j] = std::max(0.0, theta_val[j] - zr.value);
        sel_q[j] = zr.q;
    }

    if (n_feasible_eligible < min_feas) {
        return {std::numeric_limits<double>::quiet_NaN(), {}, false, infeas_found};
    }

    std::vector<int> eligible;
    for (int j = 0; j < N; ++j)
        if (!infeasible_scenario[j]) eligible.push_back(j);
    std::sort(eligible.begin(), eligible.end(),
              [&](int a, int b) { return delta[a] < delta[b]; });

    std::vector<char> z(N, 0);
    double knap_cost = 0.0;
    for (int idx = 0; idx < min_feas && idx < static_cast<int>(eligible.size()); ++idx) {
        const int j = eligible[idx];
        z[j] = 1;
        knap_cost += p[j] * delta[j];
    }

    double sum_p_theta = 0.0;
    for (int j = 0; j < N; ++j) sum_p_theta += p[j] * theta_val[j];
    const double L1 = sum_p_theta - knap_cost;

    std::vector<double> x_bar(n, 0.0);
    std::vector<std::vector<double>> x_star(N, std::vector<double>(n));
    for (int j = 0; j < N; ++j) {
        const std::vector<int>& chosen = z[j] ? sel_q[j] : theta_q[j];
        for (int i = 0; i < n; ++i) {
            x_star[j][i] = chosen[i];
            x_bar[i] += p[j] * chosen[i];
        }
    }

    std::vector<std::vector<double>> subgrad(N, std::vector<double>(n));
    for (int j = 0; j < N; ++j)
        for (int i = 0; i < n; ++i)
            subgrad[j][i] = x_star[j][i] - x_bar[i];

    return {L1, subgrad, true, infeas_found};
}

// ═════════════════════════════════════════════════════════════════════════
// evaluate_ccpo_lagrangian_lazy_omp — PRUNING-DRIVEN evaluation of L(λ)
// ═════════════════════════════════════════════════════════════════════════
// The B&B driver only needs L(λ) to decide « L < tau » (node pruned) and to post obj ≤ ⌊cost_fixed + L⌋.
// L(δ) = Σ p θ_j − (sum of the min_feas smallest p δ_j), δ_j = θ_j − ζ_j, is DECREASING in each δ_j.
// For each eligible scenario, without search:
//   ζ_j⁻ = value of the greedy incumbent (feasible point) ≤ ζ_j; −∞ if none;
//   ζ_j⁺ = min(θ_j, bound of the continuous relaxation at the root) ≥ ζ_j;
//   infeasible relaxation (if infeas_prune) -> scenario PROVEN infeasible (same proof as zeta_solve_ex at the root).
// Hence δ_j ∈ [θ_j − ζ_j⁺, θ_j − ζ_j⁻] and L⁻ = L(δ⁺) ≤ L(λ) ≤ L⁺ = L(δ⁻).
//   L⁺ < tau  -> prune (decision identical to the exact computation);
//   L⁻ ≥ tau  -> no pruning possible even with exact ζ; L⁺ is returned (VALID bound, possibly looser);
//   otherwise -> exact ζ (zeta_solve_cfg, unchanged) on the scenarios with the widest interval, in packets, until a decision.
// All scenarios refined -> exact L. The computed ζ remain EXACT; only the scenarios that are not needed are not solved.
// tau = −∞: no pruning possible -> returns L⁺ without any exact ζ. Subgradient NOT computed (useless for the driver).
// feasible = false iff fewer than min_feas scenarios not proven infeasible (exact proofs only), as for the exact version.
inline double ccpo_L_from_delta(const std::vector<double>& theta_val, const std::vector<double>& delta,
                                const std::vector<int>& eligible, int min_feas, int N)
{
    const double p = 1.0 / N;
    std::vector<double> d;
    d.reserve(eligible.size());
    for (int j : eligible) d.push_back(delta[j]);
    if (static_cast<int>(d.size()) < min_feas) return -std::numeric_limits<double>::infinity();
    std::nth_element(d.begin(), d.begin() + std::max(0, min_feas - 1), d.end());
    double knap = 0.0;
    for (int i = 0; i < min_feas; ++i) {
        if (!std::isfinite(d[i])) return -std::numeric_limits<double>::infinity();
        knap += p * d[i];
    }
    double sum_p_theta = 0.0;
    for (int j = 0; j < N; ++j) sum_p_theta += p * theta_val[j];
    return sum_p_theta - knap;
}

inline LagrangianEval evaluate_ccpo_lagrangian_lazy_omp(
    int n, int N, int k, int Q, int L, int U,
    const std::vector<double>& cost_base,
    const std::vector<std::vector<std::vector<double>>>& Sigma,
    const std::vector<double>& B_vec,
    int min_feas,
    const std::vector<bool>& infeasible_scenario,
    const std::vector<std::vector<double>>& lambda,
    const std::vector<int>& order,
    const std::vector<std::vector<double>>& R_ext,
    double tau)
{
    const double INF = std::numeric_limits<double>::infinity();
    const double p = 1.0 / N;
    const CCPOZetaConfig& cfg = ccpo_zeta_config();
    std::vector<double> Lambda_sum(n, 0.0);
    for (int j = 0; j < N; ++j)
        for (int i = 0; i < n; ++i) Lambda_sum[i] += lambda[j][i];

    std::vector<std::vector<double>> cost(N, std::vector<double>(n));
    std::vector<double> theta_val(N, 0.0), dlo(N, INF), dhi(N, INF);
    std::vector<uint8_t> infeas_found(N, 0), exact(N, 0), elig_flag(N, 0);

    #pragma omp parallel for schedule(dynamic)
    for (int j = 0; j < N; ++j) {
        for (int i = 0; i < n; ++i) cost[j][i] = cost_base[i] + lambda[j][i] / p - Lambda_sum[i];
        const ThetaResult thr = theta_solve(n, Q, k, L, U, cost[j]);
        theta_val[j] = thr.value;
        if (infeasible_scenario[j]) continue;                       // δ = +∞ (jamais retenu), comme l'exact
        // empty set D (Σq = Q, cardinality, bounds unattainable): ζ_j ≤ θ_j = −∞ -> scenario PROVEN infeasible
        // (fix: otherwise δ⁻ = −∞ − (−∞) = NaN -> L NaN -> Gecode::Int::OutOfLimits)
        if (!thr.feasible || !std::isfinite(thr.value)) { infeas_found[j] = 1; exact[j] = 1; continue; }
        // upper bound: continuous relaxation at the root (same arguments as recurse_x at the root)
        bool relax_inf = false;
        const double rb = solve_quadratic_relaxation_bound(Sigma[j], cost[j], R_ext[j], static_cast<double>(Q), B_vec[j],
                                                           nullptr, cfg.infeas_prune ? &relax_inf : nullptr);
        if (relax_inf) { infeas_found[j] = 1; exact[j] = 1; continue; }   // preuve exacte -> δ = +∞
        elig_flag[j] = 1;
        const double zhi = (std::isnan(rb) || rb == -std::numeric_limits<double>::infinity()) ? theta_val[j] : std::min(theta_val[j], rb);
        dlo[j] = std::max(0.0, theta_val[j] - zhi);
        const ccpo_zeta_detail::GreedyIncumbent gi = ccpo_zeta_detail::greedy_incumbent(n, Q, k, L, U, cost[j], Sigma[j], B_vec[j], R_ext[j]);
        dhi[j] = gi.found ? std::max(0.0, theta_val[j] - gi.value) : INF;
        if (gi.found && gi.value >= theta_val[j] - 1e-9 * std::max(1.0, std::abs(theta_val[j]))) { dlo[j] = dhi[j]; exact[j] = 1; }
    }
    std::vector<int> eligible;                                       // not proven infeasible (presolve or relaxation)
    for (int j = 0; j < N; ++j) if (elig_flag[j]) eligible.push_back(j);
    // feasibility: same rule as the exact version, with the only exact proofs available
    if (static_cast<int>(eligible.size()) < min_feas)
        return {std::numeric_limits<double>::quiet_NaN(), {}, false, infeas_found};

    auto& st = ccpo_zeta_stats();
    st.lazy_evals++; st.lazy_scen += static_cast<long long>(eligible.size());
    double Lhi = ccpo_L_from_delta(theta_val, dlo, eligible, min_feas, N);
    double Llo = ccpo_L_from_delta(theta_val, dhi, eligible, min_feas, N);
    if (std::isnan(Lhi) || !std::isfinite(Lhi)) {                   // safeguard: never a non-finite bound -> exact computation
        st.lazy_fallback++;
        return evaluate_ccpo_lagrangian_omp(n, N, k, Q, L, U, cost_base, Sigma, B_vec, min_feas, infeasible_scenario,
                                            lambda, order, R_ext);
    }
    if (Lhi < tau) { st.lazy_prune_cheap++; return {Lhi, {}, true, infeas_found}; }
    if (Llo >= tau) { st.lazy_keep_cheap++; return {Lhi, {}, true, infeas_found}; }

    st.lazy_refined++;
    std::vector<int> todo;
    for (int j : eligible) if (!exact[j]) todo.push_back(j);
    std::sort(todo.begin(), todo.end(), [&](int a, int b) { return dhi[a] - dlo[a] > dhi[b] - dlo[b]; });   // ∞ d'abord
    const int chunk = std::max(1, omp_get_max_threads());
    size_t pos = 0;
    while (pos < todo.size()) {
        const size_t end = std::min(todo.size(), pos + static_cast<size_t>(chunk));
        #pragma omp parallel for schedule(dynamic)
        for (size_t t = pos; t < end; ++t) {
            const int j = todo[t];
            ZetaResult zr = zeta_solve_cfg(n, Q, k, L, U, cost[j], Sigma[j], B_vec[j], order, R_ext[j]);
            if (!zr.feasible) { infeas_found[j] = 1; dlo[j] = dhi[j] = INF; }
            else dlo[j] = dhi[j] = std::max(0.0, theta_val[j] - zr.value);
            exact[j] = 1;
        }
        st.lazy_exact_solves += static_cast<long long>(end - pos);
        pos = end;
        std::vector<int> elig2;                                      // the infeasible ones discovered leave (δ = +∞ in both)
        for (int j : eligible) if (!(infeas_found[j])) elig2.push_back(j);
        if (static_cast<int>(elig2.size()) < min_feas)
            return {std::numeric_limits<double>::quiet_NaN(), {}, false, infeas_found};
        Lhi = ccpo_L_from_delta(theta_val, dlo, eligible, min_feas, N);
        Llo = ccpo_L_from_delta(theta_val, dhi, eligible, min_feas, N);
        if (Lhi < tau || Llo >= tau) break;
    }
    return {Lhi, {}, true, infeas_found};
}

// ═════════════════════════════════════════════════════════════════════════
// solve_ccpo_sld — subgradient loop (calls evaluate_ccpo_lagrangian
// at each iteration, without duplicating its logic)
// ═════════════════════════════════════════════════════════════════════════

inline SLDResult solve_ccpo_sld(
    int n, int N, int k, int Q, int L, int U,
    const std::vector<double>& cost_base,                          // c, SANS lambda
    const std::vector<std::vector<std::vector<double>>>& Sigma,    // (N,n,n) dense per scenario
    const std::vector<double>& B_vec,                              // residual budget PER scenario
                                                                    // (= B everywhere at the root;
                                                                    // B - fixed_risk_j at a node)
    int min_feas,
    const std::vector<bool>& infeasible_scenario,
    int T,
    std::vector<std::vector<double>> lambda,                       // (N,n) -- init (0 = cold start)
    const std::vector<std::vector<double>>& R_ext,                 // (N,n) -- cf. evaluate_ccpo_lagrangian
    double rel_tol = 1e-4, int tol_window = 30,
    bool use_omp = false)   // evaluates L(lambda) with the OpenMP scenario loop (comparison with the GNN path at equal parallelism)
{
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(),
              [&](int a, int b) { return cost_base[a] > cost_base[b]; });

    // STRUCTURAL feasibility of the residual subproblem (independent of the
    // scenario AND of λ -- only depends on n,Q,k,L,U): if theta_solve
    // finds no feasible support size, no q can complete
    // this node, whatever the cost used. Checked ONCE here rather
    // than redundantly at each scenario/iteration (see the latent bug found
    // under gdb).
    {
        ThetaResult probe = theta_solve(n, Q, k, L, U, cost_base);
        if (!probe.feasible)
            return {std::numeric_limits<double>::quiet_NaN(), lambda, 0, false};
    }

    double best_L = std::numeric_limits<double>::infinity();
    std::vector<std::vector<double>> best_lambda = lambda;
    std::vector<double> L_history;

    // Inheritance of the infeasibility proofs between iterations: the feasibility of zeta_j does not depend on λ, so a
    // scenario proven infeasible at iteration t stays so at all the following ones (no need to prove it again T times).
    std::vector<bool> infeas_local = infeasible_scenario;
    const bool inherit = ccpo_zeta_config().inherit_infeas != 0;

    int iter = 0;
    for (; iter < T; ++iter) {
        LagrangianEval ev = use_omp
            ? evaluate_ccpo_lagrangian_omp(n, N, k, Q, L, U, cost_base, Sigma, B_vec, min_feas,
                                           infeas_local, lambda, order, R_ext)
            : evaluate_ccpo_lagrangian(n, N, k, Q, L, U, cost_base, Sigma, B_vec, min_feas,
                                       infeas_local, lambda, order, R_ext);

        if (!ev.feasible)
            return {std::numeric_limits<double>::quiet_NaN(), lambda, iter, false};
        if (inherit)
            for (int j = 0; j < N && j < static_cast<int>(ev.infeasible_found.size()); ++j)
                if (ev.infeasible_found[j]) infeas_local[j] = true;

        if (ev.L < best_L) {
            best_L = ev.L;
            best_lambda = lambda;
        }
#ifdef CCPO_SLD_TRACE
        std::cerr << "iter=" << iter << " L1=" << ev.L << " best_L=" << best_L << "\n";
#endif

        // Stopping criterion: relative improvement of best_L over a sliding window.
        L_history.push_back(best_L);
        if (static_cast<int>(L_history.size()) > tol_window) {
            const double old = L_history[L_history.size() - 1 - tol_window];
            const double rel_impr = std::abs(old - best_L) / std::max(1.0, std::abs(old));
            if (rel_impr < rel_tol) { ++iter; break; }
        }

        // Decreasing step + update (λ_j ← λ_j − step·subgradient_j).
        const double step = 1.0 / std::sqrt(static_cast<double>(iter + 1));
        for (int j = 0; j < N; ++j)
            for (int i = 0; i < n; ++i)
                lambda[j][i] -= step * ev.subgrad[j][i];
    }

    return {best_L, best_lambda, iter};
}

// Returns, for each scenario j (0..N-1), true if PROVEN infeasible
// (z_j must be fixed to 0). `sigma`: upper triangle per scenario, same
// format as CCPOSharedData::sigma. `dense_buf` reused between calls to
// avoid n O(n²) reallocations per scenario.
inline std::vector<bool> presolve_infeasible_scenarios(
    int n, int Q, int U, double B,
    const std::vector<std::vector<SigmaTriplet3>>& sigma)
{
    const int N = static_cast<int>(sigma.size());
    std::vector<bool> infeasible(N, false);
    std::vector<std::vector<double>> dense(n, std::vector<double>(n, 0.0));
    // Default: certified exact presolve; CCPO_PRESOLVE=legacy: old presolve (reproduction only, may wrongly discard).
    const bool exact = ccpo_presolve_exact::use_exact_from_env();

    for (int j = 0; j < N; ++j) {
        for (auto& row : dense) std::fill(row.begin(), row.end(), 0.0);
        for (const auto& t : sigma[j]) {
            dense[t[0]][t[1]] = t[2];
            dense[t[1]][t[0]] = t[2];
        }
        if (exact) {
            // CERTIFIED (exact) lower bound of the box min, see ccpo_presolve_exact.hpp.
            const auto r = ccpo_presolve_exact::box_min_certified(n, Q, U, dense);
            infeasible[j] = r.lower > B * (1.0 + ccpo_presolve_exact::kRelTol);
        } else {
            const double var_min = presolve_min_variance_box(n, Q, U, dense);
            infeasible[j] = var_min > B;
        }
    }
    std::fprintf(stderr, "[presolve] mode=%s n_infeasible=%d/%d\n", exact ? "exact" : "legacy",
                 static_cast<int>(std::count(infeasible.begin(), infeasible.end(), true)), N);
    return infeasible;
}
