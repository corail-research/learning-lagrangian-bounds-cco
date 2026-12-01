#pragma once
#include "sld_base.hpp"

/*
 * Generic body of the SLD algorithm by subgradient descent.
 *
 * Parameters
 * ----------
 * problem      : instance of SLDProblem (virtual dispatch)
 * T            : maximum number of iterations
 * log_interval : recording frequency (0 = disabled)
 * verbose      : prints L1 every 50 steps
 * time_limit_s : time limit (-1 = unlimited)
 * rel_tol      : relative tolerance for early stopping (-1 = disabled)
 * tol_window   : window for rel_tol (blocks)
 * v_lower      : lower bound for the Polyak step (-1e18 → 1/√t)
 * lambda_init  : initial λ (N × n_vars); empty → zeros
 * abs_tol      : stop if the absolute improvement of best_upper < abs_tol during
 *               abs_patience consecutive iterations  (-1 = disabled)
 * abs_patience : number of stagnating iterations before early stopping
 * target_bound : early stop AS SOON AS best_upper <= target_bound (relative
 *               scale L1, NOT fp — the caller must subtract its own
 *               offset before calling). 1e18 (default) = disabled, never
 *               reached in practice. Added to compare the subgradient with
 *               an already known GNN bound without paying the iterations
 *               after the crossing (see gecode_bab.hpp::MKPSharedData::gnn_compare_bound
 *               — at n=25/30, the
 *               SLD/exact ζ subgradient becomes ~500x more expensive per
 *               iteration than at n=15, so running until full convergence
 *               or up to T_root=3000 is impractical).
 */
SLDResult solve_sld(
    SLDProblem&    problem,
    int             T            = 500,
    int             log_interval = 1,
    bool            verbose      = false,
    double          time_limit_s = -1.0,
    double          rel_tol      = -1.0,
    int             tol_window   = 500,
    double          v_lower      = -1e18,
    const Vec2d&    lambda_init  = {},
    double          abs_tol      = -1.0,
    int             abs_patience = 50,
    double          target_bound = 1e18
);
