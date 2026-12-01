#pragma once
#include "dld_base.hpp"

/*
 * Generic subgradient descent for DLD.
 *
 * DLD is the decomposed version of SLD: the multipliers λ_{i,j} ∈ R^d
 * are indexed by (scenario i, constraint j) rather than by scenario alone.
 * This allows decomposing each scenario subproblem into m independent
 * subproblems (one per constraint j).
 *
 * Parameters
 * ----------
 * problem       : instance of DLDProblem
 * T             : maximum number of iterations
 * log_interval  : recording frequency (0 = disabled)
 * verbose       : prints L1 every 50 steps
 * time_limit_s  : time limit (-1 = unlimited)
 * rel_tol       : relative tolerance for early stopping (-1 = disabled)
 * tol_window    : window (in iterations) for rel_tol
 * v_lower       : lower bound on v* for the Polyak step (-1e18 → 1/√t)
 * lambda_init   : initial λ (N × m × d); empty → zeros
 * target_bound  : early stop as soon as best_upper <= target_bound (relative
 *                scale L1, not fp) — see the symmetric doc of solve_sld
 *                (sld_solver.hpp). 1e18 (default) = disabled.
 */
DLDResult solve_dld(
    DLDProblem&    problem,
    int              T            = 500,
    int              log_interval = 1,
    bool             verbose      = false,
    double           time_limit_s = -1.0,
    double           rel_tol      = -1.0,
    int              tol_window   = 500,
    double           v_lower      = -1e18,
    const Vec3d&     lambda_init  = {},
    double           target_bound = 1e18
);
