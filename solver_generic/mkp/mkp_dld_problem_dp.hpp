#pragma once
/*
 * mkp_dld_problem_dp.hpp — DP variant of MKPDLDProblem.
 *
 * solve_zeta uses an O(n × W) DP with a pre-allocated buffer:
 * dp_buf_ is allocated once in the constructor (maximum size over
 * all (i,j)), then reused at each call.  Avoids the (ni+1)
 * heap allocations per call of a naive vector<vector<double>>.
 */

#include "mkp_dld_problem.hpp"

class MKPDLDProblemDP : public MKPDLDProblem {
public:
    MKPDLDProblemDP(Vec1d c, Vec1d p, Vec3d A, Vec2d b, double epsilon);

    std::pair<double, Vec1d> solve_zeta(int i, int j, const Vec1d& cost) const override;

private:
    // Flat buffer (n+1) × (W_max+1), shared between all calls.
    // mutable since solve_zeta is const but writes into the buffer.
    mutable std::vector<double> dp_buf_;
    int W_max_;   // max over all b_[i][j] (rounded)
};
