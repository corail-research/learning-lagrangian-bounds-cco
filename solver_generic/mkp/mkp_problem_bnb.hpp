#pragma once
/*
 * mkp_problem_bnb.hpp — B&B variant of MKPProblem for comparative benchmarks.
 *
 * Inherits from MKPProblem (identical θ), only overrides solve_zeta with
 * the original exact Branch-and-Bound (Dantzig, LP relaxation per column).
 * Used to compare convergence / bound quality vs CP-SAT.
 */

#include "mkp_problem.hpp"

class MKPProblemBnB : public MKPProblem {
public:
    using MKPProblem::MKPProblem;   // same constructor

    std::pair<double, Vec1d> solve_zeta(int i, const Vec1d& cost) const override;
};
