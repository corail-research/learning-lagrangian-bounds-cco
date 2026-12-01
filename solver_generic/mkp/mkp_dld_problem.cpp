#include "mkp_dld_problem.hpp"
#include "mkp_subproblems.hpp"

MKPDLDProblem::MKPDLDProblem(Vec1d c, Vec1d p, Vec3d A, Vec2d b, double epsilon)
    : c_(std::move(c)), p_(std::move(p)), A_(std::move(A)), b_(std::move(b)),
      epsilon_(epsilon)
{
    n_ = static_cast<int>(c_.size());
    N_ = static_cast<int>(p_.size());
    m_ = static_cast<int>(b_[0].size());
}

// θ_j: unconstrained max — identical to solve_theta_i_max (j ignored)
std::pair<double, Vec1d>
MKPDLDProblem::solve_theta(int /*j*/, const Vec1d& cost) const
{
    return solve_theta_i_max(cost);
}

// ζ_{i,j}: exact 0/1 knapsack with a single constraint A[i][j] x ≤ b[i][j]
std::pair<double, Vec1d>
MKPDLDProblem::solve_zeta(int i, int j, const Vec1d& cost) const
{
    return solve_zeta_i_exact_bb(cost, A_[i][j], b_[i][j]);
}
