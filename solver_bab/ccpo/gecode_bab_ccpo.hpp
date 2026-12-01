#pragma once
/*
 * gecode_bab_ccpo.hpp — Gecode B&B for CCPO, REF and SLD modes.
 *
 * Cloned from solver_bab/mkp/gecode_bab.hpp -- same general principle
 * (immutable SharedData shared between clones + Space + BoundBrancher + manual
 * DFS engine in gecode_bab_ccpo.cpp), names aligned with the original as far
 * as the difference in problems allows: CCPOSharedData ~ MKPSharedData,
 * CCPOSpaceSLD ~ MKPSpaceSLD, BoundBrancher ~ BoundBrancher, lambda_sld/
 * lambda_warmed/fp_running/fixed_mask ~ identical.
 *
 * ═══════════════════════════════════════════════════════════════════════════
 * MODEL DIFFERENCES WITH CCMKP (summary -- details throughout the file)
 * ═══════════════════════════════════════════════════════════════════════════
 *
 * 1. Decision: x∈{0,1}^n (selection) for MKP  vs  q∈{0}∪{L,...,U}^n
 *    (integer allocation) for CCPO. Cascading consequences:
 *      - domain of q: IntSet with holes, not a simple BoolVar;
 *      - structural constraint Σq=Q + cardinality (count) IN ADDITION to the
 *        risk constraint -- MKP only has "z_i=1 → A_i x≤b_i";
 *      - obj_max = Σmax(0,c_i)·U (not Σmax(0,c_i) -- bug found and fixed
 *        along the way: q_i can be U, not only 1).
 *
 * 2. Per-scenario constraint: multidimensional LINEAR for MKP
 *    (Σ_k A_i[j][k]x_k≤b_i[j], m constraints/scenario) vs ONE-DIMENSIONAL
 *    QUADRATIC for CCPO (q'Σ_j q≤B, a single one/scenario). Hence:
 *      - the CP encoding: shared product terms p_ik=q_i·q_k (see the docstring
 *        of CCPOSpaceSLD below), absent from MKP;
 *      - the ζ_j subproblem: for MKP, a LINEAR 0/1 knapsack -> B&B with
 *        an LP bound per dimension (Dantzig, MKPProblemBnB), fast. For CCPO,
 *        linear max under a QUADRATIC constraint -> no direct equivalent;
 *        solved exactly by a dedicated B&B (ccpo_sld.hpp::zeta_solve) with
 *        pruning by continuous relaxation (KKT + Cholesky on the DENSE
 *        submatrix, NO rank-1 reconstruction -- see the docstring of
 *        ccpo_sld.hpp for the full discussion of this choice, made after
 *        a first approach returning the continuous relaxation AS
 *        IS turned out to be invalid: nothing then guaranteed
 *        ζ_j≤θ_j, a necessary condition for the knapsack reformulation).
 *      - NO internal time/node budget for ζ_j (exactness is not
 *        negotiable, whatever the cost).
 *
 * 3. CCPO-specific presolve (ccpo_sld.hpp::presolve_infeasible_scenarios):
 *    the feasibility of ζ_j (∃q∈D : q'Σ_jq≤B) does NOT depend on λ -- computed
 *    ONCE when CCPOSharedData is built, independently of the mode
 *    (used by REF AND SLD). No equivalent for MKP (its linear constraint
 *    does not carry this risk of catastrophic cost on infeasible cases --
 *    proving the infeasibility of a quadratic constraint by B&B can
 *    cost millions of nodes, measured empirically: 26 s/17M nodes on
 *    a single scenario before the presolve was added).
 *
 * 4. No DLD/GNN/GNN_ROOT on the CCPO side -- only
 *    BoundMode::{REF, SLD} here. The min-cost knapsack over z and the
 *    subgradient loop (ccpo_sld.hpp::solve_ccpo_sld) are, on the other hand,
 *    PROBLEM-AGNOSTIC, taken almost as is from the MKP pattern
 *    (sld_solver.cpp): centering reparameterization cost_j=c+λ_j/p_j-Σλ,
 *    δ_j=max(0,θ_j-ζ_j), decreasing step 1/√(t+1), best iterate kept.
 *
 * ═══════════════════════════════════════════════════════════════════════════
 * CP FORMULATION OF CCPO
 * ═══════════════════════════════════════════════════════════════════════════
 *
 *   max  Σ_i c_i q_i
 *   s.t. Σ_i q_i = Q
 *        #{i : q_i != 0} ≤ k
 *        z_j = 1  →  q' Σ_j q ≤ B                    ∀ j ∈ {1..N}
 *        Σ_j z_j ≥ ⌈(1-ε) N⌉
 *        q_i ∈ {0} ∪ {L,...,U},  z_j ∈ {0,1}
 *
 * ── Encoding of the quadratic constraint ─────────────────────────────────
 * A product term p_ik = q_i·q_k does NOT DEPEND on the scenario — only the
 * coefficient Σ_j[i][k] that multiplies it does. The
 * n(n+1)/2 product terms are therefore built ONCE at the root (shared by all
 * scenarios, through sqr()/mult()), then for each scenario only a
 * LINEAR combination of these shared terms is posted, reified by z_j (RM_IMP, same
 * pattern as the CCMKP reification):
 *
 *   q' Σ_j q = Σ_i Σ_j[i][i]·q_i²  +  2·Σ_{i<k} Σ_j[i][k]·(q_i q_k)
 *
 * Cost: O(n²) auxiliary variables (shared), NOT O(n²·N).
 * ═══════════════════════════════════════════════════════════════════════════
 */

#include "ccpo_gnn_backend_batch.hpp"
#include "ccpo_sld.hpp"

#include <gecode/int.hh>
#include <gecode/minimodel.hh>
#include <gecode/search.hh>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

using namespace Gecode;

// (i, k, value) — upper triangle of Sigma_int[j], i <= k, 0-based.
using SigmaTriplet = std::array<int, 3>;

// FEAS_ONLY: methodological isolation variant -- adds ONLY the exact residual
// feasibility detection (zeta_solve, without any optimization of λ) on top of
// REF. Separates two effects otherwise mixed in the comparison REF vs
// SLD: (1) CP alone does not detect residual infeasibility (interval
// propagation too loose on the reified quadratic constraint) -- FEAS_ONLY fixes THIS point alone; (2) SLD/GNN
// ALSO tighten the objective bound through a good λ. The gap FEAS_ONLY -> SLD/GNN
// then measures the added value of the choice of λ in isolation, not mixed with
// effect (1).
// GNN_BATCHED: used ONLY by the batched driver
// (gecode_bab_ccpo_gnn_batched.cpp), which calls build_residual() itself --
// only used here to allocate d_full (guard `!= REF`); more() is a no-op there.
enum class BoundMode { REF, SLD, FEAS_ONLY, GNN_BATCHED };

// ═════════════════════════════════════════════════════════════════════════
// CCPOSharedData — immutable data, shared (raw pointer) between all
// space clones, as MKPSharedData with respect to MKPSpaceSLD.
// ═════════════════════════════════════════════════════════════════════════

struct CCPOSharedData {
    int n, N, k, Q, L, U;
    long long B;                                    // risk budget (already integer/scaled)
    int min_feas;                                    // ⌈(1-ε)N⌉

    std::vector<int> c_int;                          // (n,)
    std::vector<std::vector<SigmaTriplet>> sigma;     // (N,) de (i,k,val), i<=k
    std::vector<std::vector<std::vector<double>>> sigma_dense;  // (N,n,n) -- built once,
                                                                  // reused by more() at each node
                                                                  // (submatrix extraction) and
                                                                  // by solve_ccpo_sld/zeta_solve.

    // ── Presolve: scenarios proven infeasible (z_j fixed to 0) ────────────
    // see ccpo_sld.hpp::presolve_infeasible_scenarios -- independent of λ,
    // computed once at construction. Used by REF (reified constraint
    // never posted) AND by SLD (zeta_solve never called on these scenarios).
    std::vector<bool> infeasible_scenario;
    int n_infeasible = 0;

    int initial_lb_int = 0;                           // incumbent glouton (0 = aucun)

    // ── Bound computation mode (see the file docstring, point 4) ──────────
    BoundMode bound_mode = BoundMode::REF;
    int    T_root     = 100;   // subgradient iterations at the first more() call (cold start)
    int    T_node     = 20;    // iterations at the following nodes (warm start of lambda)
    int    omp_threads = 1;    // >1: OpenMP scenario loop in solve_ccpo_sld (SLD mode)
    double rel_tol    = 1e-3;
    int    tol_window = 15;

    // ── Branching order on q ──────────────────────────────────────────────
    // Return / mean risk ratio -- analogue of the ratio c_k/surrogate_weight
    // of CCMKP (see MKPSharedData::branch_order), "weight" = mean contribution
    // to the variance (diagonal of Sigma_j) instead of consumed
    // capacity. Computed once at construction.
    std::vector<int> branch_order;

    // ── Statistics (mutable: modified in more() through const*, same
    // convention as MKPSharedData) ────────────────────────────────────────
    mutable int64_t more_calls          = 0;
    mutable int64_t ub_tightened        = 0;   // more() reduced obj.max()
    mutable int64_t fails_from_bound    = 0;   // bound -> immediate contradiction
    mutable double  root_bound_time_s   = 0.0;
    mutable double  root_bound_value    = 0.0;
    mutable double  t_bound_total_s     = 0.0;

    CCPOSharedData(int n_, int N_, int k_, int Q_, int L_, int U_, long long B_,
                   int min_feas_,
                   std::vector<int> c_,
                   std::vector<std::vector<SigmaTriplet>> sigma_)
        : n(n_), N(N_), k(k_), Q(Q_), L(L_), U(U_), B(B_), min_feas(min_feas_),
          c_int(std::move(c_)), sigma(std::move(sigma_))
    {
        std::vector<double> avg_risk(n, 0.0);
        for (int j = 0; j < N; ++j)
            for (const auto& t : sigma[j])
                if (t[0] == t[1]) avg_risk[t[0]] += t[2];
        for (int i = 0; i < n; ++i) avg_risk[i] /= std::max(1, N);

        branch_order.resize(n);
        std::iota(branch_order.begin(), branch_order.end(), 0);
        std::sort(branch_order.begin(), branch_order.end(), [&](int a, int b) {
            double ra = (avg_risk[a] > 1e-9) ? c_int[a] / avg_risk[a] : c_int[a] * 1e12;
            double rb = (avg_risk[b] > 1e-9) ? c_int[b] / avg_risk[b] : c_int[b] * 1e12;
            return ra > rb;
        });

        sigma_dense.assign(N, std::vector<std::vector<double>>(n, std::vector<double>(n, 0.0)));
        for (int j = 0; j < N; ++j)
            for (const auto& t : sigma[j]) {
                sigma_dense[j][t[0]][t[1]] = t[2];
                sigma_dense[j][t[1]][t[0]] = t[2];
            }

        infeasible_scenario = presolve_infeasible_scenarios(
            n, Q, U, static_cast<double>(B), sigma);
        n_infeasible = static_cast<int>(
            std::count(infeasible_scenario.begin(), infeasible_scenario.end(), true));
    }
};

// ═════════════════════════════════════════════════════════════════════════
// CCPOResult — solve statistics returned to the caller
// ═════════════════════════════════════════════════════════════════════════

struct CCPOResult {
    // All fields have a default value: an early return path
    // (e.g. global infeasibility short-circuit) that forgets to set one
    // leaves a safe value (0/false), never uninitialized data.
    double      objective = std::numeric_limits<double>::quiet_NaN();
    bool        optimal = false;       // true if optimality proven (tree exhausted)
    bool        feasible = false;      // true if at least one feasible solution found
    double      greedy_value = std::numeric_limits<double>::quiet_NaN();
    double      solve_time_s = 0.0;    // total solve time
    int64_t     nodes = 0;             // total nodes explored
    int64_t     fails = 0;             // total failed nodes
    int64_t     fails_from_bound = 0;  // subset: immediate failure due to the bound (0 in REF)
    int64_t     fails_from_cp = 0;     // = fails - fails_from_bound
    int64_t     depth = 0;             // profondeur maximale atteinte
    int64_t     incumbent_improvements = 0;
    int64_t     more_calls        = 0;
    int64_t     ub_tightened      = 0;
    double      root_bound_time_s = 0.0;
    double      root_bound_value  = 0.0;
    double      t_bound_total_s   = 0.0;
    std::string status;        // "OPTIMAL" | "FEASIBLE" | "INFEASIBLE" | "TIMEOUT"
};

// ═════════════════════════════════════════════════════════════════════════
// CCPOSpaceSLD — Gecode search space for CCPO (REF/SLD modes)
// ═════════════════════════════════════════════════════════════════════════

class CCPOSpaceSLD : public IntMaximizeSpace {
public:
    IntVarArray  q;    // q[i] ∈ {0} ∪ {L,...,U}: lots allocated to asset i
    BoolVarArray z;    // z[j] ∈ {0,1}: scenario j satisfied or not
    IntVar       obj;  // objectif = Σ_i c_int[i] * q[i]

    const CCPOSharedData* data;

    // Lagrangian multipliers -- (N,n), empty (size 0) in REF mode so as
    // to pay no memory/cloning cost (same guard as MKPSpaceSLD::lambda_sld).
    std::vector<std::vector<double>> lambda_sld;
    bool lambda_warmed = false;

    // ── Incremental residual state (same names/roles as MKPSpaceSLD) ──────
    // b_res[j]     : residual risk budget of scenario j (B - risk already
    //                committed by the fixed active q_i), maintained incrementally.
    // fixed_mask[i]: 0 = not yet accounted for, 1 = already accounted for.
    // fp_running   : fixed profit (Σ c_int[i]*q_i for i already fixed), incremental.
    // fixed_sum/fixed_count_active : Σq_i and #{i fixed active} already accounted for
    //                (needed for Q_res/k_res of the residual subproblem --
    //                no equivalent in MKP, which has no Q/k).
    std::vector<double> b_res;
    std::vector<int8_t> fixed_mask;
    double fp_running = 0.0;
    int    fixed_sum_running = 0;
    int    fixed_count_active_running = 0;

    // d_full[j][i]: linear field induced by ALL the variables already
    // fixed ACTIVE (i'!=i) on index i (fixed or free), scenario j --
    // Σ_{i' fixed active, i'!=i} v_i'·Sigma_j[i'][i]. Maintained incrementally
    // in parallel with b_res (FIX, see the docstring of
    // ccpo_sld.hpp "fixed×free cross term"); restricted to free_vars at
    // the time of the call to solve_ccpo_sld -> R_ext. (N,n), empty in REF mode
    // (same guard as lambda_sld).
    std::vector<std::vector<double>> d_full;

    // ─────────────────────────────────────────────────────────────────────
    // BoundBrancher — custom brancher on q (name aligned with MKPSpaceSLD --
    // this brancher triggers more() after each fixing, as in MKP).
    // ─────────────────────────────────────────────────────────────────────
    // Variable order: branch_order (decreasing return/risk ratio).
    // Value order: largest value of the current domain first,
    // two-way branching (=v / ≠v) -- standard Gecode scheme.
    //
    // Unlike MKPSpaceSLD, NO defer_bound_to_driver here: commit()
    // never computes the bound itself; it is ALWAYS the DFS driver
    // (solve_gecode_bab_ccpo) that calls more() explicitly after a
    // first status() of pure CP propagation -- given the potentially high
    // cost of zeta_solve, we never want to pay it on a
    // node that CP alone would have killed for free anyway.
    class BoundBrancher : public Brancher {
    protected:
        ViewArray<Int::IntView> vars;

        struct PosVal : public Choice {
            int pos;
            int val;
            PosVal(const BoundBrancher& b, int p, int v) : Choice(b, 2), pos(p), val(v) {}
            void archive(Archive& e) const override {
                Choice::archive(e); e << pos << val;
            }
        };

    public:
        BoundBrancher(Home home, ViewArray<Int::IntView>& v) : Brancher(home), vars(v) {}

        static void post(Home home, ViewArray<Int::IntView>& v) {
            new (home) BoundBrancher(home, v);
        }

        size_t dispose(Space& home) override {
            Brancher::dispose(home); return sizeof(*this);
        }

        BoundBrancher(Space& home, BoundBrancher& b) : Brancher(home, b) {
            vars.update(home, b.vars);
        }

        Brancher* copy(Space& home) override {
            return new (home) BoundBrancher(home, *this);
        }

        bool status(const Space&) const override {
            for (int i = 0; i < vars.size(); ++i)
                if (!vars[i].assigned()) return true;
            return false;
        }

        Choice* choice(Space& home) override {
            const auto& order = static_cast<CCPOSpaceSLD&>(home).data->branch_order;
            for (int i : order)
                if (!vars[i].assigned())
                    return new PosVal(*this, i, vars[i].max());
            GECODE_NEVER;
            return nullptr;
        }

        Choice* choice(const Space&, Archive& e) override {
            int pos, val; e >> pos >> val;
            return new PosVal(*this, pos, val);
        }

        // a == 0: q[pos] = val   (main branch, high value first)
        // a == 1: q[pos] != val  (alternative branch)
        ExecStatus commit(Space& home, const Choice& c, unsigned int a) override {
            const PosVal& pv = static_cast<const PosVal&>(c);
            ExecStatus es = (a == 0)
                ? (me_failed(vars[pv.pos].eq(home, pv.val)) ? ES_FAILED : ES_OK)
                : (me_failed(vars[pv.pos].nq(home, pv.val)) ? ES_FAILED : ES_OK);
            return es;
        }

        void print(const Space&, const Choice& c, unsigned int a,
                   std::ostream& os) const override {
            const PosVal& pv = static_cast<const PosVal&>(c);
            os << "q[" << pv.pos << "] " << (a == 0 ? "= " : "!= ") << pv.val;
        }
    };

    // ─────────────────────────────────────────────────────────────────────
    // Constructeur racine
    // ─────────────────────────────────────────────────────────────────────
    explicit CCPOSpaceSLD(const CCPOSharedData* d)
        : q(*this, d->n,
            IntSet({std::pair<int, int>{0, 0}, std::pair<int, int>{d->L, d->U}})),
          z(*this, d->N, 0, 1),
          data(d),
          lambda_sld(d->bound_mode == BoundMode::SLD
                         ? std::vector<std::vector<double>>(d->N, std::vector<double>(d->n, 0.0))
                         : std::vector<std::vector<double>>{}),
          b_res(d->B > 0 ? std::vector<double>(d->N, static_cast<double>(d->B))
                         : std::vector<double>(d->N, 0.0)),
          fixed_mask(d->n, 0),
          d_full(d->bound_mode != BoundMode::REF
                     ? std::vector<std::vector<double>>(d->N, std::vector<double>(d->n, 0.0))
                     : std::vector<std::vector<double>>{})
    {
        const int n = d->n, N = d->N;

        // Σ q_i = Q
        linear(*this, q, IRT_EQ, d->Q);

        // Cardinality: at most k active assets <=> at least n-k zero values.
        count(*this, q, 0, IRT_GQ, n - d->k);

        // ── Shared product terms p[i][k] = q_i * q_k (i<=k), built
        // only once -- see the file docstring. ────────────────────────────
        const int max_prod = d->U * d->U;
        std::vector<std::vector<IntVar>> p(n, std::vector<IntVar>(n));
        for (int i = 0; i < n; ++i) {
            IntVar sq(*this, 0, max_prod);
            sqr(*this, q[i], sq);
            p[i][i] = sq;
        }
        for (int i = 0; i < n; ++i)
            for (int kk = i + 1; kk < n; ++kk) {
                IntVar pr(*this, 0, max_prod);
                mult(*this, q[i], q[kk], pr);
                p[i][kk] = pr;
                p[kk][i] = pr;
            }

        // ── Reified risk constraints, one per scenario ────────────────────
        // Presolve-infeasible scenarios: z_j fixed to 0 directly, NO
        // reified constraint posted.
        for (int j = 0; j < N; ++j) {
            if (d->infeasible_scenario[j]) {
                rel(*this, z[j] == 0);
                continue;
            }
            const auto& triplets = d->sigma[j];
            const int nt = static_cast<int>(triplets.size());
            IntArgs coefs(nt);
            IntVarArgs terms(nt);
            for (int t = 0; t < nt; ++t) {
                const int i = triplets[t][0], kk = triplets[t][1], val = triplets[t][2];
                coefs[t] = (i == kk) ? val : 2 * val;
                terms[t] = p[i][kk];
            }
            linear(*this, coefs, terms, IRT_LQ, static_cast<int>(d->B),
                   Reify(z[j], RM_IMP));
        }

        // Chance constraint: at least min_feas scenarios satisfied.
        linear(*this, z, IRT_GQ, d->min_feas);

        // Objective.
        // FIXED BUG: obj_max = Σ max(0,c_i) is the correct bound
        // for CCMKP (binary x_k, 0 or 1) but WRONG for CCPO -- q_i can
        // be up to U, not only 1.
        int obj_max = 0;
        for (int v : d->c_int) obj_max += std::max(0, v) * d->U;
        obj = IntVar(*this, 0, obj_max);
        linear(*this, d->c_int, q, IRT_EQ, obj);

        if (d->initial_lb_int > 0)
            rel(*this, obj >= d->initial_lb_int);

        // Branching: BoundBrancher on q, then standard brancher on z.
        IntVarArgs q_args(n);
        for (int i = 0; i < n; ++i) q_args[i] = q[i];
        ViewArray<Int::IntView> qv(*this, q_args);
        BoundBrancher::post(*this, qv);
        branch(*this, z, BOOL_VAR_NONE(), BOOL_VAL_MAX());
    }

    // ─────────────────────────────────────────────────────────────────────
    // Constructeur de clonage
    // ─────────────────────────────────────────────────────────────────────
    CCPOSpaceSLD(CCPOSpaceSLD& s)
        : IntMaximizeSpace(s), data(s.data), lambda_sld(s.lambda_sld),
          lambda_warmed(s.lambda_warmed), b_res(s.b_res), fixed_mask(s.fixed_mask),
          fp_running(s.fp_running), fixed_sum_running(s.fixed_sum_running),
          fixed_count_active_running(s.fixed_count_active_running),
          d_full(s.d_full)
    {
        q.update(*this, s.q);
        z.update(*this, s.z);
        obj.update(*this, s.obj);
    }

    Space* copy() override { return new CCPOSpaceSLD(*this); }

    IntVar cost() const override { return obj; }

    // ─────────────────────────────────────────────────────────────────────
    // more() — computation of the SLD bound and propagation (see MKPSpaceSLD::more())
    // ─────────────────────────────────────────────────────────────────────
    //
    // Called EXPLICITLY by the DFS driver (never from commit(), see the
    // docstring of BoundBrancher). Algorithm, transposed from MKPSpaceSLD:
    //   1. Scan of q: identifies the variables newly fixed since the
    //      parent node, updates fp_running/fixed_sum_running/
    //      fixed_count_active_running/b_res[j] (incremental, delta only).
    //   2. Builds the residual subproblem (indices still free):
    //      cost_free = restricted c_int, Sigma_free = restricted sigma_dense,
    //      Q_res = Q - fixed_sum_running, k_res = k - fixed_count_active_running.
    //   3. Warm start of lambda (projection of the parent onto the free indices) or
    //      cold start (T_root, lambda=0) if first time in this lineage.
    //   4. UB = fp_running + SLD*(residual subproblem).
    //   5. Posts obj ≤ ⌊UB + ε⌋ (NOT ceil: unlike MKP, c_int is
    //      never rescaled in this solver -- obj is an EXACT integer, so
    //      floor(UB) is the TIGHTEST valid integer bound, not a
    //      safety margin against a c/c_int rounding that does not exist here).
    //
    // Returns true if a constraint was actually posted (hence if a
    // repropagation through status() is worthwhile) -- same contract as MKP.
    // ── Residual subproblem (extracted from more() to be
    // reused as is by the batched GNN driver, gecode_bab_ccpo_gnn_batched.cpp
    // -- NO change of behavior for more()). ─────────────────────────────────
    using Residual = CCPOResidualData;

    // Updates the incremental state (fp_running, b_res, d_full, ...) for the
    // variables newly fixed since the previous call, then builds
    // the residual subproblem. Returns false if leaf (no free
    // variable -- objective already exact). Increments data->more_calls.
    bool build_residual(Residual& out) {
        const int n = data->n, N = data->N;

        std::vector<int> free_vars;
        free_vars.reserve(n);
        for (int i = 0; i < n; ++i) {
            if (!q[i].assigned()) { free_vars.push_back(i); continue; }
            if (fixed_mask[i] != 0) continue;  // already accounted for at a previous call
            fixed_mask[i] = 1;
            const int v = q[i].val();
            if (v > 0) {
                fp_running += data->c_int[i] * v;
                fixed_sum_running += v;
                fixed_count_active_running += 1;
                // Updates the residual risk of each ELIGIBLE scenario
                // (useless for the presolve-infeasible ones, z_j=0 forced):
                // interaction of i with itself AND with all the i' already
                // fixed active at a PREVIOUS call (fixed_mask[i']==1 before
                // this scan -- the fixings of the SAME scan are processed in
                // loop order, hence already accounted for as they come
                // through this same mechanism).
                for (int jx = 0; jx < N; ++jx) {
                    if (data->infeasible_scenario[jx]) continue;
                    const auto& Sig = data->sigma_dense[jx];
                    double delta_risk = Sig[i][i] * static_cast<double>(v) * v;
                    for (int ip = 0; ip < i; ++ip) {
                        if (fixed_mask[ip] && q[ip].val() > 0)
                            delta_risk += 2.0 * Sig[i][ip] * v * q[ip].val();
                    }
                    for (int ip = i + 1; ip < n; ++ip) {
                        if (fixed_mask[ip] && q[ip].assigned() && q[ip].val() > 0)
                            delta_risk += 2.0 * Sig[i][ip] * v * q[ip].val();
                    }
                    b_res[jx] -= delta_risk;

                    // FIX (fixed×free cross term, see ccpo_sld.hpp):
                    // q_i=v induces a linear field 2·v·Sig[i][l] on ANY
                    // other index l (fixed or free) -- accumulated in d_full,
                    // restricted to the free indices at the time of the call to
                    // solve_ccpo_sld (R_ext below).
                    for (int l = 0; l < n; ++l)
                        if (l != i) d_full[jx][l] += Sig[i][l] * v;
                }
            }
        }

        data->more_calls++;
        if (free_vars.empty()) return false;  // leaf: objective already exact

        const int n_free = static_cast<int>(free_vars.size());
        out.n_free = n_free;
        out.Q_res = data->Q - fixed_sum_running;
        out.k_res = data->k - fixed_count_active_running;

        out.cost_free.assign(n_free, 0.0);
        for (int a = 0; a < n_free; ++a) out.cost_free[a] = data->c_int[free_vars[a]];

        out.Sigma_free.assign(
            N, std::vector<std::vector<double>>(n_free, std::vector<double>(n_free)));
        out.R_ext.assign(N, std::vector<double>(n_free, 0.0));
        for (int jx = 0; jx < N; ++jx) {
            if (data->infeasible_scenario[jx]) continue;  // never used
            for (int a = 0; a < n_free; ++a) {
                for (int b = 0; b < n_free; ++b)
                    out.Sigma_free[jx][a][b] = data->sigma_dense[jx][free_vars[a]][free_vars[b]];
                out.R_ext[jx][a] = d_full[jx][free_vars[a]];
            }
        }
        out.free_vars = std::move(free_vars);
        return true;
    }

    bool more() {
        if (data->bound_mode == BoundMode::REF || data->bound_mode == BoundMode::GNN_BATCHED) {
            data->more_calls++;
            return false;
        }
        // FEAS_ONLY shares ALL the construction of the residual subproblem
        // with SLD (build_residual) -- only the processing AFTER this
        // construction diverges (see the bottom of the function).
        const int N = data->N;

        Residual res_;
        if (!build_residual(res_)) return false;  // feuille
        const std::vector<int>& free_vars = res_.free_vars;
        const int n_free = res_.n_free;
        const int Q_res = res_.Q_res, k_res = res_.k_res;
        const std::vector<double>& cost_free = res_.cost_free;
        const auto& Sigma_free = res_.Sigma_free;
        const auto& R_ext = res_.R_ext;

        // ── FEAS_ONLY: exact residual feasibility detection ALONE,
        // without any optimization of λ (see FEAS_ONLY above). zeta_solve with a zero
        // cost -- the feasibility it returns never depends
        // on the cost, see ccpo_sld.hpp -- just to count how many
        // ELIGIBLE scenarios have at least one feasible q. No tightened
        // objective bound, only an immediate failure if too few
        // scenarios remain feasible.
        if (data->bound_mode == BoundMode::FEAS_ONLY) {
            std::vector<int> order_dummy(n_free);
            std::iota(order_dummy.begin(), order_dummy.end(), 0);
            std::vector<double> zero_cost(n_free, 0.0);
            int n_feasible_eligible = 0;
            // Independent scenarios: same OpenMP loop as the evaluation of L(λ) in
            // solve_ccpo_sld (zeta_solve_cfg is already called in parallel there). The count, hence
            // the tree, does not depend on the order. Threads: OMP_NUM_THREADS.
            #pragma omp parallel for schedule(dynamic) reduction(+:n_feasible_eligible)
            for (int jx = 0; jx < N; ++jx) {
                if (data->infeasible_scenario[jx]) continue;
                ZetaResult zr = zeta_solve_cfg(n_free, Q_res, k_res, data->L, data->U,
                                                zero_cost, Sigma_free[jx], b_res[jx],
                                                order_dummy, R_ext[jx]);
                if (zr.feasible) ++n_feasible_eligible;
            }
            if (n_feasible_eligible < data->min_feas) {
                data->fails_from_bound++;
                rel(*this, obj <= -1);
                return true;
            }
            return false;  // feasible: no tightened bound, just the usual CP propagation
        }

        // Warm start: projection of lambda_sld (inherited from the parent by cloning)
        // onto the indices still free; cold start (0, T_root) if first
        // time in this lineage.
        std::vector<std::vector<double>> lambda_init(N, std::vector<double>(n_free, 0.0));
        if (lambda_warmed) {
            for (int jx = 0; jx < N; ++jx)
                for (int a = 0; a < n_free; ++a)
                    lambda_init[jx][a] = lambda_sld[jx][free_vars[a]];
        }
        const int T_iters = lambda_warmed ? data->T_node : data->T_root;
        const bool is_first_call = !lambda_warmed;

        using Clock = std::chrono::steady_clock;
        const auto t0 = Clock::now();
        if (data->omp_threads > 1) omp_set_num_threads(data->omp_threads);
        SLDResult res = solve_ccpo_sld(
            n_free, N, k_res, Q_res, data->L, data->U, cost_free, Sigma_free,
            b_res, data->min_feas, data->infeasible_scenario, T_iters, lambda_init,
            R_ext, data->rel_tol, data->tol_window, data->omp_threads > 1);
        const double elapsed = std::chrono::duration<double>(Clock::now() - t0).count();
        data->t_bound_total_s += elapsed;
        if (is_first_call) {
            data->root_bound_time_s = elapsed;
            data->root_bound_value = res.feasible ? res.L_star : 0.0;
        }
        lambda_warmed = true;

        // Residual subproblem proven infeasible (see SLDResult::feasible):
        // fewer than min_feas scenarios remain satisfiable once the
        // variables already fixed are taken into account -- independent of λ. Forces
        // an immediate failure (obj.min()=0 by construction, never reachable
        // by a bound < 0) instead of computing a bound from
        // L_star=NaN (this caused a Gecode::Int::OutOfLimits crash:
        // converting floor(-infinity) to int is undefined behavior).
        if (!res.feasible) {
            data->fails_from_bound++;
            rel(*this, obj <= -1);
            return true;
        }

        // Reprojection of lambda_star onto the full space (n) for inheritance
        // by the children -- same FIXED positions unchanged (irrelevant).
        for (int jx = 0; jx < N; ++jx)
            for (int a = 0; a < n_free; ++a)
                lambda_sld[jx][free_vars[a]] = res.lambda_star[jx][a];

        const double ub = fp_running + res.L_star;
        const int ub_int = static_cast<int>(std::floor(ub + 1e-6));

        const bool tightens = ub_int < obj.max();
        if (tightens) {
            data->ub_tightened++;
            if (ub_int < obj.min()) data->fails_from_bound++;
            rel(*this, obj <= ub_int);
        }
        return tightens;
    }
};

// ═════════════════════════════════════════════════════════════════════════
// solve_gecode_bab_ccpo — DFS manuelle (cf. gecode_bab_ccpo.cpp)
// ═════════════════════════════════════════════════════════════════════════

// Greedy incumbent (defined in gecode_bab_ccpo.cpp, exposed so that the
// batched GNN driver starts with the SAME initial incumbent as REF/SLD).
struct GreedyCCPOResult {
    double value;
    std::vector<int> q;
    bool feasible;
};
GreedyCCPOResult greedy_ccpo(
    int n, int N, int k, int Q, int L, int U,
    const std::vector<int>& c_int,
    const std::vector<std::vector<SigmaTriplet>>& sigma,
    long long B, int min_feas);

CCPOResult solve_gecode_bab_ccpo(
    int n, int N, int k, int Q, int L, int U, long long B, int min_feas,
    const std::vector<int>& c_int,
    const std::vector<std::vector<SigmaTriplet>>& sigma,
    double time_lim,
    BoundMode bound_mode = BoundMode::REF,
    int T_root = 100,
    int T_node = 20,
    int omp_threads = 1);
