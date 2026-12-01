#pragma once
/*
 * mkp_problem_bnb_surrogate.hpp — B&B variant of MKPProblem: same skeleton
 * of recursive B&B as
 * MKPProblemBnB (mkp_problem_bnb.cpp), but the branching bound is a
 * SURROGATE relaxation (weighted aggregation of the m constraints into a single one)
 * instead of the minimum of m separate relaxations — see mkp_surrogate_bound.hpp
 * for the full mathematical justification.
 *
 * θ identical (inherited from MKPProblem, unchanged). ζ_i returns EXACTLY the
 * same optimal value as MKPProblemBnB — only the speed of the optimality
 * proof changes (fewer nodes explored thanks to a tighter bound).
 */

#include "mkp_problem.hpp"

class MKPProblemBnBSurrogate : public MKPProblem {
public:
    using MKPProblem::MKPProblem;   // same constructor

    std::pair<double, Vec1d> solve_zeta(int i, const Vec1d& cost) const override;
};
