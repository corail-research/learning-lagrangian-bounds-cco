#pragma once
/*
 * mkp_surrogate_bound.hpp — Shared surrogate bound for ζ_i (deterministic MKP).
 *
 * The bound of MKPProblemBnB (mkp_problem_bnb.cpp) solves m SEPARATE 1D
 * relaxations (one per constraint j, ignoring the others) and takes the MINIMUM.
 * It is a valid bound (each separate relaxation bounds the joint LP relaxation
 * from above, hence so does their min) but structurally looser than needed.
 *
 * Here: SURROGATE relaxation — aggregates the m constraints into ONE through
 * weights u_j ≥ 0, reducing the problem to a 1D fractional knapsack (sort +
 * greedy filling, as before, just on an aggregated weight instead
 * of a weight per dimension). Standard mathematical result (Dyer 1980,
 * MDKP literature): for any u_j ≥ 0, this bound is valid
 * (Σ_j u_j·(A_j x) ≤ Σ_j u_j·b_j is implied by the m original constraints,
 * so the max under this aggregated constraint ≥ the max under the m constraints) — and
 * with good weights (e.g. u_j = 1/b_j, normalizing each dimension), often
 * STRICTLY tighter than min_j(bound_j).
 *
 * Weights u_j and SORT ORDER computed ONCE per solve_zeta(i, cost) call,
 * from the ORIGINAL capacity b_i[j] (not recomputed at each residual
 * node — validity does not depend on the choice of u_j, only the tightness;
 * keeping u_j fixed allows sorting only once per call).
 *
 * 'active' is physically REORDERED by decreasing ratio cost/agg_w (not
 * a separate permutation index): branching AND bound computation
 * then use the SAME simple convention "positions idx..end = undecided"
 * (see its use in mkp_problem_bnb_surrogate.cpp).
 *
 * Used by MKPProblemBnBSurrogate (mkp_problem_bnb_surrogate.cpp): same skeleton
 * of recursive B&B as MKPProblemBnB, different bound.
 */

#include "types.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

struct MkpSurrogatePrep {
    Vec1d            u;             // (m,) poids par dimension, 1/b_i[j] (garde epsilon)
    std::vector<int> active_sorted; // ORIGINAL indices of the active items, sorted by decreasing ratio
    Vec1d            agg_w_sorted;  // aggregated weight, aligned with active_sorted
};

// Prepares weights/order — called ONCE per solve_zeta(i, cost), before the
// recursion. 'active': original indices of the non-trivial items (cost>0,
// not "free" — see the filtering in the caller, identical to MKPProblemBnB).
inline MkpSurrogatePrep prepare_mkp_surrogate(
    const std::vector<int>& active,
    const Vec1d&            cost,
    const Vec2d&             Ai,      // (m, n) — Ai[j][k], k = indice ORIGINAL
    const Vec1d&             bi,      // (m,) ORIGINAL capacity of the scenario
    int                      m)
{
    constexpr double EPS = 1e-9;
    constexpr double LARGE_PENALTY = 1e12;

    MkpSurrogatePrep prep;
    prep.u.resize(m);
    for (int j = 0; j < m; ++j)
        prep.u[j] = (bi[j] > EPS) ? (1.0 / bi[j]) : LARGE_PENALTY;

    int na = static_cast<int>(active.size());
    Vec1d agg_w(na);
    for (int idx = 0; idx < na; ++idx) {
        int k = active[idx];
        double w = 0.0;
        for (int j = 0; j < m; ++j) w += prep.u[j] * Ai[j][k];
        agg_w[idx] = w;
    }

    std::vector<int> order(na);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        int ka = active[a], kb = active[b];
        double ra = (agg_w[a] > EPS) ? cost[ka] / agg_w[a] : 1e18;
        double rb = (agg_w[b] > EPS) ? cost[kb] / agg_w[b] : 1e18;
        return ra > rb;
    });

    prep.active_sorted.resize(na);
    prep.agg_w_sorted.resize(na);
    for (int idx = 0; idx < na; ++idx) {
        prep.active_sorted[idx] = active[order[idx]];
        prep.agg_w_sorted[idx]  = agg_w[order[idx]];
    }
    return prep;
}

// Bound on the residual subproblem: items at position >= idx in
// prep.active_sorted (position < idx == already decided, sequential branching).
// Only recomputes the residual aggregated capacity (O(m), no re-sort) and
// fills greedily in the pre-sorted order.
inline double mkp_surrogate_bound(
    const MkpSurrogatePrep& prep,
    const Vec1d&            cost,
    int                     idx,
    const Vec1d&            rem_b,   // (m,) current residual capacity
    double                  val,     // value already acquired (items fixed to 1)
    int                     m)
{
    constexpr double EPS = 1e-9;
    double cap = 0.0;
    for (int j = 0; j < m; ++j) cap += prep.u[j] * rem_b[j];

    double v = val;
    int na = static_cast<int>(prep.active_sorted.size());
    for (int pos = idx; pos < na; ++pos) {
        double a = prep.agg_w_sorted[pos];
        int    k = prep.active_sorted[pos];
        if (a < EPS)              { v += cost[k]; }
        else if (a <= cap + EPS)  { v += cost[k]; cap -= a; }
        else                      { v += cost[k] * cap / a; break; }
    }
    return v;
}
