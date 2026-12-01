#include "mkp_dld_problem_dp.hpp"
#include "mkp_subproblems.hpp"

#include <algorithm>
#include <cmath>

// SCALE=10000 — same value as MKPSharedData::SCALE (solver_bab/mkp/gecode_bab.hpp),
// duplicated here since solver_generic does not depend on solver_bab. Needed so that
// the DP indexes on integer weights/capacities WITHOUT loss: the instances
// are generated with round(v, 4) (generate_song_tempfile), so any multiple of
// 1/10000 is exact. A raw round() on the float (without this scaling, as before)
// truncated the decimals and could make ζ_{i,j} diverge from the exact value
// of the B&B.
static constexpr int SCALE = 10000;

MKPDLDProblemDP::MKPDLDProblemDP(Vec1d c, Vec1d p, Vec3d A, Vec2d b, double epsilon)
    : MKPDLDProblem(std::move(c), std::move(p), std::move(A), std::move(b), epsilon)
{
    // Pre-allocates for the largest possible table (ni+1)×(B+1),
    // i.e., (n+1) × (W_max+1), using stride = W_max+1.
    // stride = B+1 is then used at call time to avoid
    // cache misses when B << W_max.
    // BEWARE: with SCALE=10000, W_max_ can become huge for realistic
    // capacities b_j (e.g. b_j~3771 -> W_max_~3.77e7) — the table
    // dp_buf_ ((n+1)×(W_max_+1) doubles) can then reach several GB.
    // Accepted complexity risk, to be measured by bench_dld_subproblems —
    // not fixed here (the point is precisely to quantify it).
    W_max_ = 0;
    for (int i = 0; i < N_; ++i)
        for (int j = 0; j < m_; ++j)
            // floor, not round: same convention as b_int in MKPSharedData
            // (gecode_bab.hpp) — never OVERESTIMATE the scaled capacity.
            W_max_ = std::max(W_max_, static_cast<int>(std::floor(b_[i][j] * SCALE)));

    // Reserves the buffer for the largest possible table.
    // Reallocation will never happen if all capacities are ≤ W_max_.
    dp_buf_.reserve(static_cast<size_t>(n_ + 1) * (W_max_ + 1));
}

std::pair<double, Vec1d>
MKPDLDProblemDP::solve_zeta(int i, int j, const Vec1d& cost) const
{
    int n = n_;
    Vec1d x(n, 0.0);
    double val_free = 0.0;

    const Vec1d& a_row = A_[i][j];
    const double  b_j  = b_[i][j];

    // Items with zero weight: included if cost > 0. Items with cost ≤ 0: excluded.
    std::vector<int> items;
    items.reserve(n);
    for (int k = 0; k < n; ++k) {
        if (a_row[k] < 1e-9) {
            if (cost[k] > 0.0) { x[k] = 1.0; val_free += cost[k]; }
        } else if (cost[k] > 0.0) {
            items.push_back(k);
        }
    }

    int ni = static_cast<int>(items.size());
    if (ni == 0) return {val_free, std::move(x)};

    int B = std::max(0, static_cast<int>(std::floor(b_j * SCALE)));

    std::vector<int> w(ni);
    for (int ii = 0; ii < ni; ++ii)
        w[ii] = static_cast<int>(std::llround(a_row[items[ii]] * SCALE));

    // Buffer with stride = B+1 (compact, cache-friendly).
    // Only reallocates if the current table is larger than all
    // the previous ones (high-watermark strategy).
    const int stride  = B + 1;
    const int needed  = (ni + 1) * stride;
    if (static_cast<int>(dp_buf_.size()) < needed)
        dp_buf_.resize(needed);
    std::fill(dp_buf_.begin(), dp_buf_.begin() + needed, 0.0);

    // DP : dp_buf_[row * stride + c]
    for (int ii = 0; ii < ni; ++ii) {
        const double pi = cost[items[ii]];
        const int    wi = w[ii];
        double* cur  = dp_buf_.data() + (ii + 1) * stride;
        double* prev = dp_buf_.data() +  ii      * stride;
        for (int c = 0; c <= B; ++c) {
            cur[c] = prev[c];
            if (wi <= c) {
                double cand = prev[c - wi] + pi;
                if (cand > cur[c]) cur[c] = cand;
            }
        }
    }

    // Reconstruction par backtracking
    int cap = B;
    for (int ii = ni - 1; ii >= 0; --ii) {
        if (w[ii] <= cap) {
            double* prev = dp_buf_.data() + ii * stride;
            if (prev[cap - w[ii]] + cost[items[ii]] > prev[cap] + 1e-9) {
                x[items[ii]] = 1.0;
                cap -= w[ii];
            }
        }
    }

    return {val_free + dp_buf_[ni * stride + B], std::move(x)};
}
