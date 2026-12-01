#pragma once
/*
 * sld_base.hpp — Abstract interface SLDProblem + result struct.
 *
 * Implementing solve_theta and solve_zeta is enough to plug a new
 * problem into the generic solver solve_sld.
 *
 * Convention:
 *   • x is represented as a flattened real vector of dimension n_vars()
 *   • the objective is linear: cost^T x
 *   • λ ∈ R^{N × n_vars}, one vector per scenario
 */

#include "types.hpp"
#include <utility>

// ── Result ────────────────────────────────────────────────────────────────────

struct SLDResult {
    double SLD_star;
    Vec2d  lambda_star;
    Vec1d  convergence;
    Vec1d  times_s;
    Vec1d  gnorm_history;
    Vec1d  z_changes;
    double solve_time_s;
    int    iterations_run;
};

// ── Classe abstraite ──────────────────────────────────────────────────────────

class SLDProblem {
public:
    virtual ~SLDProblem() = default;

    virtual int           n_vars()  const = 0;   // dimension de x aplati
    virtual int           N_scen()  const = 0;   // number of scenarios
    virtual double        epsilon() const = 0;
    virtual const Vec1d&  p()       const = 0;   // probabilities (N,)
    virtual const Vec1d&  c()       const = 0;   // deterministic costs (n_vars,)

    // θ : max_{x ∈ S} cost^T x  — ensemble faisable sans contrainte stochastique
    virtual std::pair<double, Vec1d> solve_theta(const Vec1d& cost) const = 0;

    // ζ: max_{x ∈ X^i} cost^T x  — constraints of scenario i
    virtual std::pair<double, Vec1d> solve_zeta(int i, const Vec1d& cost) const = 0;
};
