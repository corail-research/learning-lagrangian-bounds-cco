/*
 * mkp_problem_bnb_surrogate.cpp — solve_zeta by exact Branch-and-Bound,
 * surrogate bound (see mkp_surrogate_bound.hpp).
 *
 * Search skeleton IDENTICAL to mkp_problem_bnb.cpp (same "free" items
 * auto-included, same greedy fractional filling style for the bound)
 * — only (a) the bound function (aggregated instead of
 * min-per-dimension) and (b) the branching order change, the latter now following the sort
 * by aggregated ratio (prep.active_sorted) instead of the ad hoc "decreasing surrogate"
 * sort of MKPProblemBnB — the two are conceptually close, but here
 * the SAME sort is used both for the branching order and for the bound.
 */

#include "mkp_problem_bnb_surrogate.hpp"
#include "mkp_surrogate_bound.hpp"

#include <vector>

namespace {

struct MkpBnBSurr {
    const MkpSurrogatePrep* prep;   // active_sorted/agg_w_sorted = branching AND bounding order
    const Vec1d*            cost;
    int na, m;
    double best_val;
    std::vector<int8_t> x_bits, best_x_bits;

    void run(int idx, Vec1d& rem_b, double val, const Vec2d& A_rows) {
        if (idx == na) {
            if (val > best_val + 1e-9) { best_val = val; best_x_bits = x_bits; }
            return;
        }
        double ub = mkp_surrogate_bound(*prep, *cost, idx, rem_b, val, m);
        if (ub <= best_val + 1e-9) return;

        int k = prep->active_sorted[idx];
        bool feasible = true;
        for (int j = 0; j < m; ++j)
            if (A_rows[j][k] > rem_b[j] + 1e-12) { feasible = false; break; }
        if (feasible) {
            for (int j = 0; j < m; ++j) rem_b[j] -= A_rows[j][k];
            x_bits[idx] = 1;
            run(idx + 1, rem_b, val + (*cost)[k], A_rows);
            x_bits[idx] = 0;
            for (int j = 0; j < m; ++j) rem_b[j] += A_rows[j][k];
        }
        run(idx + 1, rem_b, val, A_rows);
    }
};

} // anonymous namespace

std::pair<double, Vec1d> MKPProblemBnBSurrogate::solve_zeta(int i, const Vec1d& cost) const
{
    Vec1d  x_out(n_, 0.0);
    double val_free = 0.0;
    const Vec2d& Ai = A_[i];
    const Vec1d& bi = b_[i];

    std::vector<int> active;
    active.reserve(n_);
    for (int k = 0; k < n_; ++k) {
        if (cost[k] <= 0.0) continue;
        bool free_item = true;
        for (int j = 0; j < m_; ++j)
            if (Ai[j][k] >= 1e-9) { free_item = false; break; }
        if (free_item) { x_out[k] = 1.0; val_free += cost[k]; }
        else           { active.push_back(k); }
    }
    if (active.empty()) return {val_free, std::move(x_out)};

    MkpSurrogatePrep prep = prepare_mkp_surrogate(active, cost, Ai, bi, m_);
    int na = static_cast<int>(prep.active_sorted.size());

    MkpBnBSurr bb;
    bb.prep = &prep;
    bb.cost = &cost;
    bb.na = na; bb.m = m_;
    bb.best_val = val_free;
    bb.x_bits.assign(na, 0); bb.best_x_bits.assign(na, 0);

    Vec1d rem_b(bi.begin(), bi.end());
    bb.run(0, rem_b, val_free, Ai);

    for (int ki = 0; ki < na; ++ki)
        if (bb.best_x_bits[ki]) x_out[prep.active_sorted[ki]] = 1.0;

    return {bb.best_val, std::move(x_out)};
}
