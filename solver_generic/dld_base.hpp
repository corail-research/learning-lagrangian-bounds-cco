#pragma once
/*
 * dld_base.hpp — Abstract interface DLDProblem + result struct.
 *
 * DLD is the decomposed version of SLD: instead of one multiplier λ_i
 * per scenario, a multiplier λ_{i,j} is introduced per pair
 * (scenario i, constraint j).
 *
 * Structural assumption: the feasible domain of scenario i is an
 * intersection of m constraints:
 *
 *   X^i = X^i_1 ∩ X^i_2 ∩ … ∩ X^i_m
 *
 * Examples:
 *   MKP  → X^i_j = { x ∈ {0,1}^n : A[i][j] x ≤ b[i][j] }
 *
 * The Lagrangian relaxes the consensus x_{i,j} = x̄:
 *
 *   L1(λ) = Σ_{i,j} p_{i,j} θ_{i,j}(λ)
 *          − min_y { Σ_i p_i Δ_i(λ) y_i | Σ_i p_i y_i ≥ 1−ε }
 *
 * with p_{i,j} = p_i / m (uniform split over the m constraints),
 *
 *   θ_{i,j}(λ) = max_{x in the base domain} cost_{i,j}^T x
 *   ζ_{i,j}(λ) = max_{x ∈ X^i_j}            cost_{i,j}^T x
 *   cost_{i,j}  = c + λ_{i,j}/p_{i,j} − Λ_sum
 *   Λ_sum        = Σ_{i,j} λ_{i,j}
 *   δ_{i,j}     = max(0, θ_{i,j} − ζ_{i,j})
 *   Δ_i          = (1/m) Σ_j δ_{i,j}
 *
 * Implementing solve_theta and solve_zeta is enough to plug in a problem.
 */

#include "types.hpp"
#include <utility>

// ── Result ────────────────────────────────────────────────────────────────────

struct DLDResult {
    double DLD_star;      // best upper bound found
    Vec3d  lambda_star;     // λ* optimal : (N, m, d)
    Vec1d  convergence;     // history of L1 at the logged steps
    Vec1d  times_s;         // time (s) at the logged steps
    Vec1d  gnorm_history;   // ||g|| at the logged steps
    Vec1d  z_changes;       // number of scenarios where y* changed
    double solve_time_s;
    int    iterations_run;
    // Cumulative time (s) spent computing θ_{i,j}/ζ_{i,j} (step B of the
    // loop, see the docstring of dld_solver.cpp) over all the iterations of this
    // call -- used to compare the cost breakdown with that
    // of the GNN mode (graph_build/forward/zeta_theta). The rest
    // (solve_time_s - t_zeta_theta_s) covers Λ_sum, knapsack, subgradient,
    // descent step, logging (steps A,C-H) -- the DLD equivalent of what
    // "forward" produces on the GNN side (update of λ).
    double t_zeta_theta_s = 0.0;
};

// ── Classe abstraite ──────────────────────────────────────────────────────────

class DLDProblem {
public:
    virtual ~DLDProblem() = default;

    virtual int           n_vars()        const = 0;  // dimension d de x aplati
    virtual int           N_scen()        const = 0;  // number of scenarios N
    virtual int           n_constraints() const = 0;  // nombre de contraintes m
    virtual double        epsilon()       const = 0;
    virtual const Vec1d&  p()             const = 0;  // probabilities (N,)
    virtual const Vec1d&  c()             const = 0;  // deterministic costs (d,)

    /*
     * solve_theta(j, cost)
     *   Max over the base domain WITHOUT constraint j.
     *   For MKP, this amounts to an unconstrained max over {0,1}^n.
     *   The parameter j is provided for problems where the base domain
     *   depends on the constraint index.
     *   Returns (optimal value, x*).
     */
    virtual std::pair<double, Vec1d>
    solve_theta(int j, const Vec1d& cost) const = 0;

    /*
     * solve_zeta(i, j, cost)
     *   Max over the base domain WITH constraint j of scenario i.
     *   Returns (optimal value, x*).
     */
    virtual std::pair<double, Vec1d>
    solve_zeta(int i, int j, const Vec1d& cost) const = 0;
};
