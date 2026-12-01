#pragma once
/*
 * gecode_bab_sld.hpp — Gecode B&B for CCMKP with an SLD bound at each node.
 *
 * ═══════════════════════════════════════════════════════════════════════════════
 * GENERAL ARCHITECTURE
 * ═══════════════════════════════════════════════════════════════════════════════
 *
 * This file combines two mechanisms:
 *
 *  1. A Gecode CP model (MKPSpaceSLD, inherits from IntMaximizeSpace):
 *     - encodes CCMKP as a program over integer/Boolean variables
 *     - Gecode drives the B&B tree, handles propagation and the cloning of spaces
 *
 *  2. A Lagrangian bounding (method more()):
 *     - called after each branching decision
 *     - computes SLD on the residual subproblem (variables still free)
 *     - posts the constraint  obj ≤ ⌈UB⌉  in the current space
 *     - Gecode uses this bound to prune unpromising branches
 *
 * ═══════════════════════════════════════════════════════════════════════════════
 * CP FORMULATION OF CCMKP
 * ═══════════════════════════════════════════════════════════════════════════════
 *
 *   max  Σ_k c_k x_k
 *   s.t. z_i = 1  →  Σ_k A_i[j][k] x_k ≤ b_i[j]   ∀ i ∈ {1..N}, j ∈ {1..m}
 *        Σ_i z_i ≥ ⌈(1−ε) N⌉
 *        x ∈ {0,1}^n,  z ∈ {0,1}^N
 *
 * The chance constraint is reformulated through N Boolean variables z_i:
 *   z_i = 1  ↔  scenario i is "satisfied" (all its constraints hold)
 *   Σ z_i ≥ ⌈(1−ε)N⌉  requires that at least a (1−ε) fraction of the scenarios are satisfied.
 *
 * The reification  z_i = 1 → A_i x ≤ b_i  is encoded with RM_IMP (implication):
 * if z_i = 1 then the capacity constraints of scenario i must hold.
 * This avoids a Big-M constant and gives an exact CP propagation.
 *
 * ═══════════════════════════════════════════════════════════════════════════════
 * SLD BOUND AT THE NODES OF THE TREE
 * ═══════════════════════════════════════════════════════════════════════════════
 *
 * After each fixing of a variable x_k = v by the brancher, more() is called:
 *
 *   Let F₁ = {k : x_k fixed to 1},  F₀ = {k : x_k fixed to 0},  L = {k : x_k free}.
 *
 *   1. Fixed profit      : fp = Σ_{k ∈ F₁} c_k
 *   2. Reduced capacity  : b̃_i[j] = b_i[j] − Σ_{k ∈ F₁} A_i[j][k]
 *   3. Residual subproblem on L (with b̃_i, A restricted to the columns L)
 *   4. SLD* = solve_sld(subproblem, T_node iterations)
 *   5. UB = fp + SLD*
 *   6. We post  obj ≤ ⌈UB × SCALE⌉  (SCALE=1000: float→int conversion for Gecode)
 *
 * If UB ≤ best known solution (incumbent), Gecode detects the contradiction
 * on obj and prunes the branch automatically.
 *
 * ═══════════════════════════════════════════════════════════════════════════════
 * GECODE CLONING MECHANISM
 * ═══════════════════════════════════════════════════════════════════════════════
 *
 * Gecode clones the current space at each branching. To avoid duplicating
 * the problem data (A, b, c, p — potentially large), they
 * are stored in MKPSharedData, accessed through an unmanaged raw pointer.
 * This pointer is simply copied during cloning: all copies share
 * the same read-only MKPSharedData, which lives in the calling function.
 */

#include "../../solver_generic/sld_base.hpp"
#include "../../solver_generic/sld_solver.hpp"
#include "../../solver_generic/dld_base.hpp"
#include "../../solver_generic/dld_solver.hpp"
#include "../../solver_generic/mkp/mkp_problem_bnb.hpp"
#include "../../solver_generic/mkp/mkp_problem_bnb_surrogate.hpp"
#include "../../solver_generic/mkp/mkp_dld_problem.hpp"
#include "gnn_bound_backend.hpp"

#include <gecode/int.hh>
#include <gecode/minimodel.hh>
#include <gecode/search.hh>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

using namespace Gecode;

// ── Bound computation mode at the nodes ──────────────────────────────────────
// SLD  : ζᵢ solved exactly (multidimensional B&B) → tight bound, slow
// DLD : ζᵢⱼ 1D LP relaxation (min over j)         → loose bound, fast
// GNN   : one-shot bound predicted by a pre-trained GNN (gnn_bound_backend.hpp)
//         — no subgradient descent, one inference per more() call
//         — AT EACH node.
// GNN_ROOT : same one-shot GNN inference, but ONLY ONCE (at the first
//         more() call of each lineage, see lambda_warmed) — all following
//         calls behave as REF (no bound recomputed/posted).
//         Tests whether the root bound alone, without paying it again at each node,
//         is enough to prune the tree usefully (cost/quality trade-off opposite
//         to the full GNN mode).
// REF   : BARE SLD skeleton — same class, same branching heuristic
//         (RATIO order), same greedy incumbent initialization, same custom DFS
//         engine (solve_gecode_bab_mkp) — but more() rebuilds NO
//         subproblem and computes/posts NO bound. Serves as reference
//         to compare "Gecode base" (native Gecode BAB, declaration order,
//         no initial incumbent) with SLD/DLD for a FIXED heuristic/engine:
//         the gap base vs REF isolates the effect of branching+incumbent+engine;
//         the gap REF vs SLD/DLD isolates the effect of the bound alone.
// GNN_ROOT_DLD: symmetric of GNN_ROOT, but with the DLD checkpoint/backend
// (exact 1D DP for ζ) instead of SLD — see GNNDLDSdEditNative
// (gnn_dld_sd_edit_native.hpp), single-node adapter around
// GNNDLDSdEditNativeBatched (query_batch, batch size 1). Added to
// obtain a DLD "root-only GNN forward" bound comparable to GNN_ROOT on the
// SLD side (GNN / subgradient comparison at the root).
enum class BoundMode { SLD, DLD, GNN, GNN_ROOT, GNN_ROOT_DLD, REF };

// ═════════════════════════════════════════════════════════════════════════════
// MKPSharedData — data shared between all the Gecode spaces
// ═════════════════════════════════════════════════════════════════════════════
//
// Contains the problem data in two forms:
//   - floating-point (c, p, A, b): used by SLD (more())
//   - integer  (c_int, A_int, b_int, SCALE=1000): used by the Gecode CP
//     formulation, which only accepts integers in linear constraints.
//
// Lifetime: must remain valid during the whole B&B search.
// This struct is built in solve_gecode_sld_mkp and its address is passed
// to the root MKPSpaceSLD, then copied (as a pointer) at each clone.

struct MKPSharedData {
    int    n;         // number of decision variables (items)
    int    m;         // number of constraints per scenario
    int    N;         // number of scenarios
    double epsilon;   // niveau de risque ε

    Vec1d  c;   // deterministic profits (n,)
    Vec1d  p;   // scenario probabilities (N,)
    Vec3d  A;   // matrices de contraintes (N, m, n) — float
    Vec2d  b;   // capacities (N, m) — float

    // ── Integer representation for Gecode ─────────────────────────────────────
    // Gecode only accepts ints in linear() and in the domains of IntVar.
    // All coefficients are multiplied by SCALE to keep the decimals.
    // Beware: obj is scaled too, it must be divided by SCALE at the end of the solve.
    //
    // SCALE=10000 (4 decimals) and NOT 1000 (3 decimals): the
    // ccmk-song-pisinger-*.txt datasets have costs c[] AND coefficients A[] with 4
    // decimals (e.g. c=470.7849). With SCALE=1000, llround(c[k]*1000) loses the
    // 4th decimal: the EXACT floating-point sum `fp` (used by more()/the
    // GNN bound to decide obj<=ceil(ub*SCALE)) can then differ from the
    // sum of the c_int ACTUALLY seen by Gecode (obj.min()) — by up to a full
    // SCALE unit on a few items. On the instance n=20/N=20 rep=0
    // (ccmk-song-pisinger-n20-m5-a50-we-r42-S20.txt), this rounding gap
    // tipped a borderline node (ub computed EXACTLY equal to
    // the optimum, within 0.001) into an immediate CP contradiction in
    // batched GNN mode (bab_mkp_gecode_gnn_batched), silently eliminating the
    // optimal branch and producing a false OPTIMAL certificate at 5130.397
    // instead of the true 5166.381. Confirmed by a direct
    // test: SCALE=10000 fixes this case,
    // disabling TF32 in cuBLAS/cuDNN does NOT (ruled out). Also checked that
    // SCALE=10000 does not overflow int32 on all the available
    // datasets (headroom ≥ 5.9x on obj_max and on the sum of each
    // linear constraint).
    static constexpr int SCALE = 10000;
    std::vector<int>                           c_int;   // c × SCALE
    std::vector<std::vector<std::vector<int>>> A_int;   // A × SCALE (arrondi)
    std::vector<std::vector<int>>              b_int;   // b × SCALE (floor, conservatif)
    int obj_max;   // upper bound on obj (= Σ max(0, c_int[k])), for the domain of obj

    // ── SLD options for the calls in more() ──────────────────────────────────
    BoundMode bound_mode = BoundMode::SLD;  // SLD (exact) or DLD (LP relaxation)
    // SLD mode only (ignored in DLD): method used for ζ_i at
    // each node. false (default) = MKPProblemBnB (Dantzig + LP relaxation per
    // dimension, historical/production method). true = MKPProblemBnBSurrogate
    // (same exact ζ_i, surrogate branching bound — see
    // mkp_surrogate_bound.hpp): used to
    // assess whether a tighter branching bound reduces the ζ_i time
    // in the ACTUAL B&B (not only in the isolated benchmark bench_sld_subproblems).
    bool   use_surrogate_zeta = false;
    int    T_root     = 200;   // subgradient iterations at the first call (λ=0, cold start)
    int    T_node     = 30;    // subgradient iterations at the following nodes (warm start)
    double rel_tol    = 1e-4;  // early-stopping tolerance of the subgradient
    int    tol_window = 30;    // window used to check the tolerance

    // gnn_compare_bound: early stop of the subgradient AT THE ROOT
    // (is_first) as soon as the current bound reaches this ABSOLUTE value
    // (same scale as root_bound_value, i.e. fp + L1 — NOT just L1) —
    // typically the bound already obtained by a root-only GNN forward
    // (gnn_root/gnn_root_dld), passed through the environment variable
    // GNN_COMPARE_BOUND (read in solve_gecode_bab_mkp, gecode_bab.cpp).
    // 1e18 (default) = disabled (never reached, historical behavior
    // unchanged). Ignored at the following nodes (T_node) — the comparison with the GNN
    // only concerns the root. Added after observing that the SLD/exact ζ
    // subgradient becomes ~500x more expensive per iteration at n=25 than at n=15:
    // running until
    // full convergence or up to T_root=3000 is impractical, whereas
    // we only want to know at WHICH iteration the subgradient
    // catches up with the GNN.
    double gnn_compare_bound = 1e18;

    // ── Patience mode ─────────────────────────────────────────────────────────
    // If true, each more() call at the nodes (except the root) runs until
    // the bound converges within patience_tol (early stop through rel_tol),
    // with a cap of patience_max_iters iterations.
    bool   patience_mode      = false;
    double patience_tol       = 0.1;    // convergence tolerance (10^-1 by default)
    int    patience_max_iters = 500;    // iteration cap in patience mode

    // ── Statistics counters (mutable: modified in more() through const*) ──────
    //
    // ub_tightened: number of times the SLD bound is strictly smaller
    //   than the current domain of obj (ub_int < obj.max()). Measures the usefulness of
    //   computing the bound at the internal nodes vs only at the root.
    //
    // fails_from_bound: subset of ub_tightened where the bound is moreover
    //   strictly smaller than the current minimum of obj (ub_int < obj.min()).
    //   In that case, the contradiction is immediate and directly due to our
    //   bound — not to the native CP propagation of Gecode.
    //   The other fails (engine.statistics().fail − fails_from_bound) are
    //   due to CP propagation (reification, chance constraint, etc.).
    // ── Initial incumbent (optional) ──────────────────────────────────────────
    // If > 0, obj >= initial_lb_int is posted in the constructor of MKPSpaceSLD.
    // This avoids exploring branches whose objective cannot exceed an
    // already known solution (typically: the greedy solution).
    int initial_lb_int = 0;

    mutable int more_calls          = 0;    // total number of calls to more()
    mutable int ub_tightened        = 0;    // calls where the bound reduces obj.max()
    mutable int fails_from_bound    = 0;    // calls where the bound creates a direct contradiction
    mutable double best_open_ub     = 0.0;  // best UB seen on a non-pruned node
    mutable double root_bound_time_s = 0.0; // duration of the cold start (first more() call where the bound is COMPUTED, T_root iters)
    mutable double root_bound_value  = 0.0; // ub value computed at the first more() call where the bound is computed; 0.0 in REF mode (no bound).
                                             // = value at the root EXCEPT if gnn_min_depth_frac > 0 (GNN mode): in that case
                                             // it is the value at the first node reaching the depth threshold, not the root.
    mutable double t_bound_total_s   = 0.0; // total cumulative time in all more() calls

    // ── Diagnostic: cost of space cloning (Space::copy(), one per node) ───────
    // Isolates the time spent copying OUR state (lambda_sld/lambda_dld/b_res/
    // fixed_mask), distinct from the rest of t_bab_pure_s (native Gecode cloning of the
    // BoolVarArray/propagators + CP propagation + dispatch of the BoundBrancher).
    mutable int64_t clone_count      = 0;   // number of calls to MKPSpaceSLD::copy()
    mutable double  t_clone_state_s  = 0.0; // cumulative time copying lambda/b_res/fixed_mask
    mutable double  t_clone_total_s  = 0.0; // cumulative time of the FULL cloning (Gecode base + our state)

    // ── Per-depth statistics ──────────────────────────────────────────────────
    // Goal: detect a depth beyond which computing the bound
    // (SLD/DLD/GNN) no longer causes any fail, to assess whether one can
    // stop recomputing/posting it past this threshold (cost/quality trade-off).
    // Indexed by depth = number of x variables fixed at the time of the
    // more() call (0 = root, n = leaf) — same definition as /*depth=*/ in
    // the GNN block below. Size n+1, allocated at construction. Not
    // filled in REF mode nor for the GNN_ROOT calls short-circuited after
    // the first one (no bound computed at these calls — see more()).
    mutable std::vector<int64_t> nodes_by_depth;           // more() having reached step 1 (scan) at this depth
    mutable std::vector<int64_t> ub_tightened_by_depth;    // subset: bound tightens obj.max()
    mutable std::vector<int64_t> fails_from_bound_by_depth; // subset: immediate fail due to the bound
    // Cumulative time (s) spent computing+posting the bound at this depth — same
    // "elapsed_bound" as t_bound_total_s, but split by depth. Used to
    // judge the PROFITABILITY (cost/usefulness), not only the usefulness: a depth
    // without fails but where the bound is already almost free does not get the same
    // verdict as a depth without fails where it stays expensive (e.g. GNN: the
    // cost per node does not necessarily decrease with depth as
    // that of SLD/DLD does, whose residual subproblem shrinks).
    mutable std::vector<double>  t_bound_by_depth;

    // ── GNN mode (bound_mode == BoundMode::GNN) ───────────────────────────────
    // gnn_client is NOT owned here (lifetime managed by
    // solve_gecode_bab_mkp, which outlives all space clones — same
    // pattern as this struct itself with respect to the MKPSpaceSLD). Interface
    // common to both backends (IPC or native LibTorch) — see gnn_bound_backend.hpp.
    GNNBoundBackend* gnn_client = nullptr;
    // Relative depth threshold (depth/n) below which the GNN call is
    // skipped in GNN mode (local REF behavior for THIS node: no bound
    // computed/posted, more_calls and nodes_by_depth are still counted).
    // Empirical motivation: robustness sweep (8 instances,
    // n∈{10,20} × N∈{20,50,100,500}) — fails_from_bound_by_depth == 0 for
    // depth/n < ~0.5 in 6/8 configurations (the 2 exceptions, at N=500, deviate by
    // ±10 points on counts of 1-2 fails — probably sampling noise
    // on a single instance). Default 0.0 = historical GNN
    // behavior unchanged (bound computed at each node from the root).
    // Ignored in GNN_ROOT mode (already gated by lambda_warmed, see more()).
    double gnn_min_depth_frac = 0.0;
    // Threshold on a LOCAL proxy (per node, not per depth): gap_rel =
    // (obj.max() - obj.min()) / obj.max(), read AFTER the CP propagation inherited
    // from the ancestors but BEFORE any bound computation at this node (hence free,
    // no GNN call needed to evaluate it). The GNN call is skipped if
    // gap_rel > gnn_min_gap_frac (domain still too wide for a bound
    // with the typical gap of the GNN — ~20% at the root — to cause a fail).
    // Empirical motivation (GNN_TRACE_DEBUG trace, n=20/N=100,
    // offline analysis): median gap_rel ≈5.1% on the nodes where the bound causes
    // a fail versus ≈9.6% on the others, a stable separation at fixed
    // depth (not a depth artifact).
    // Default 0.0 = historical behavior (bound computed at each node).
    double gnn_min_gap_frac = 0.0;
    // Symmetric of gnn_min_depth_frac: relative depth threshold
    // ABOVE which the GNN call is skipped (stops computing/posting the
    // bound once "deep enough", instead of near the root). Motivation:
    // at n=20/N=100, most more() nodes AND fails
    // due to the bound are concentrated at deep levels
    // (depth/n ≈ 0.5-0.95), not near the root — gnn_min_depth_frac=0.5 therefore only
    // gained 3-8% there (the gated zone weighed little). Cutting the bottom
    // of the tree instead tests the opposite trade-off: save most of the bound
    // cost (where most nodes are) at the price of losing the pruning where
    // the bound most often turns out useful. Default 1.0 = never skipped
    // (historical behavior, depth <= n always).
    double gnn_max_depth_frac = 1.0;
    // If true, BoundBrancher::commit() NO LONGER computes the bound itself
    // (fixing of the variable only) — it is up to the driver (DFS loop of
    // solve_gecode_bab_mkp) to call more() explicitly AFTER a first
    // status() of pure CP propagation. Motivation: in the
    // historical behavior (false), more() — and hence the full GNN
    // cost (graph+forward+ζ) — is paid for EACH node BEFORE
    // the native CP propagation (reified capacity constraints, chance
    // constraint) has the slightest chance to make it fail for free;
    // fails_from_cp (= fails − fails_from_bound) measures how many of these
    // calls are wasted on nodes that CP alone would have
    // killed anyway. gecode_bab_gnn_batched.cpp already applied this decoupling
    // (SimpleBrancher::commit() computes no bound). Default false: NO change
    // of behavior for the other users of MKPSpaceSLD/BoundBrancher,
    // which keep the historical commit()→more()
    // fusion. Set to true only in solve_gecode_bab_mkp.
    bool defer_bound_to_driver = false;
    // Breakdown of the bound time in GNN mode, cumulated over all the
    // more() calls: graph construction, "pure" GNN forward pass, computation
    // of L1(λ) (includes the exact ζ solve), and
    // IPC overhead (= t_bound_total_s − the three previous ones), which isolates the
    // communication latency from the actual computation time.
    mutable double t_gnn_graph_build_s   = 0.0;
    mutable double t_gnn_graph_features_s = 0.0;  // subset of t_gnn_graph_build_s (native backend)
    mutable double t_gnn_graph_edges_s    = 0.0;  // subset of t_gnn_graph_build_s (native backend)
    mutable double t_gnn_forward_s       = 0.0;
    mutable double t_gnn_bound_compute_s = 0.0;
    mutable double t_gnn_ipc_overhead_s  = 0.0;

    // ── Branching order (RATIO, computed once at construction) ────────────────
    // Items sorted by decreasing c_k / (Σ_i Σ_j p_i * A_i[j][k] / b_i[j]).
    // Identical to the criterion of bab_mkp.cpp to make the two B&Bs comparable.
    std::vector<int> branch_order;

    MKPSharedData(int n_, int m_, int N_, double eps,
                  Vec1d c_, Vec1d p_, Vec3d A_, Vec2d b_,
                  int T_node_ = 30)
        : n(n_), m(m_), N(N_), epsilon(eps),
          c(std::move(c_)), p(std::move(p_)),
          A(std::move(A_)), b(std::move(b_)),
          T_node(T_node_)
    {
        // Statistiques par profondeur : depth ∈ [0, n]
        nodes_by_depth.assign(n + 1, 0);
        ub_tightened_by_depth.assign(n + 1, 0);
        fails_from_bound_by_depth.assign(n + 1, 0);
        t_bound_by_depth.assign(n + 1, 0.0);

        // float → int conversion for the CP formulation
        c_int.resize(n);
        for (int k = 0; k < n; ++k)
            c_int[k] = static_cast<int>(std::llround(c[k] * SCALE));

        A_int.assign(N, std::vector<std::vector<int>>(m, std::vector<int>(n)));
        b_int.assign(N, std::vector<int>(m));
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < m; ++j) {
                for (int k = 0; k < n; ++k)
                    A_int[i][j][k] = static_cast<int>(std::llround(A[i][j][k] * SCALE));
                // floor on b: slightly conservative, guarantees that the integer
                // solutions of Gecode respect the true floating-point capacities.
                b_int[i][j] = static_cast<int>(std::floor(b[i][j] * SCALE));
            }

        // Upper domain of obj: sum of the positive profits (scaled)
        obj_max = 0;
        for (int k = 0; k < n; ++k)
            obj_max += std::max(0, c_int[k]);

        // RATIO branching order: decreasing c_k / surrogate_weight
        branch_order.resize(n);
        std::iota(branch_order.begin(), branch_order.end(), 0);
        std::sort(branch_order.begin(), branch_order.end(), [&](int a, int bk) {
            double wa = 0.0, wb = 0.0;
            for (int i = 0; i < N; ++i)
                for (int j = 0; j < m; ++j)
                    if (b[i][j] > 1e-9) {
                        wa += p[i] * A[i][j][a]  / b[i][j];
                        wb += p[i] * A[i][j][bk] / b[i][j];
                    }
            double ra = (wa > 1e-12) ? c[a]  / wa  : c[a]  * 1e12;
            double rb = (wb > 1e-12) ? c[bk] / wb  : c[bk] * 1e12;
            return ra > rb;
        });
    }
};

// ═════════════════════════════════════════════════════════════════════════════
// GecodeSLDResult — solve statistics returned to the caller
// ═════════════════════════════════════════════════════════════════════════════

struct GecodeSLDResult {
    double      objective;     // objective value of the best solution (unscaled)
    bool        optimal;       // true if optimality proven (tree exhausted)
    bool        feasible;      // true if at least one feasible solution found
    double      greedy_value;  // value of the greedy solution used as initial incumbent
    double      best_open_ub;  // best SLD UB seen on a non-pruned node (≥ objective if optimal)
    double      solve_time_s;  // total solve time (construction + B&B)
    int64_t     nodes;              // total Gecode nodes (engine.statistics().node)
    int64_t     fails;              // failed nodes (propagation + bound, in total)
    int64_t     fails_from_bound;   // subset: fails caused directly by our SLD bound
    int64_t     fails_from_cp;      // estimated = fails − fails_from_bound (native CP propagation)
    int64_t     incumbent_improvements; // number of times a better solution was found
    int64_t     more_calls;           // total calls to more() (= branches explored with a successful commit)
    int64_t     ub_tightened;         // subset: the SLD bound actually reduced obj.max()
    int64_t     depth;                // maximum depth reached in the tree
    double      root_bound_time_s;    // time of the first call to more() (cold start, T_root iters)
    double      root_bound_value = 0.0; // value of the bound at the first more() call (root); 0.0 in REF mode
    double      t_bound_total_s;      // cumulative time in all more() calls
    double      t_bab_pure_s;         // temps B&B pur = t_total - t_bound_total
    int64_t     clone_count = 0;      // number of calls to MKPSpaceSLD::copy() (~1/node, sometimes more)
    double      t_clone_state_s = 0.0; // subset of t_bab_pure_s: copy of lambda/b_res/fixed_mask
    double      t_clone_total_s = 0.0; // subset of t_bab_pure_s: full cloning (base + state)
    std::string status;               // "OPTIMAL" | "FEASIBLE" | "INFEASIBLE" | "TIMEOUT"

    // ── GNN mode only (0 otherwise) — see MKPSharedData::t_gnn_*_s ────────────
    double      t_gnn_graph_build_s   = 0.0;
    double      t_gnn_graph_features_s = 0.0;
    double      t_gnn_graph_edges_s    = 0.0;
    double      t_gnn_forward_s       = 0.0;
    double      t_gnn_bound_compute_s = 0.0;
    double      t_gnn_ipc_overhead_s  = 0.0;
    // TorchScript warm-up (native backend only, 0 otherwise): time
    // spent compiling all the shapes n_g=1..n before starting the B&B
    // (see the comment in solve_gecode_bab_mkp). Included in solve_time_s
    // (the t0 timer starts before), but NOT in t_bab_pure_s nor
    // t_bound_total_s — otherwise it would be wrongly attributed to the
    // brancher/CP dispatch.
    double      t_gnn_warmup_s        = 0.0;

    // ── Per-depth statistics — see MKPSharedData::*_by_depth ─────────────────
    // Size n+1, index = depth (number of fixed x, 0 = root). Empty in
    // REF mode. Used to spot the depth beyond which the bound no longer
    // causes any fail (fails_from_bound_by_depth[d] == 0).
    std::vector<int64_t> nodes_by_depth;
    std::vector<int64_t> ub_tightened_by_depth;
    std::vector<int64_t> fails_from_bound_by_depth;
    std::vector<double>  t_bound_by_depth;  // cumulative seconds, same indices — see MKPSharedData::t_bound_by_depth
};

// ═════════════════════════════════════════════════════════════════════════════
// MKPSpaceSLD — Gecode search space for CCMKP + SLD bound
// ═════════════════════════════════════════════════════════════════════════════
//
// Inherits from IntMaximizeSpace: Gecode drives the maximization automatically
// (it maintains a lower bound = best solution, and prunes the
// branches whose objective cannot exceed this bound).

class MKPSpaceSLD : public IntMaximizeSpace {
public:
    BoolVarArray x;    // x[k] ∈ {0,1}: item k selected or not
    BoolVarArray z;    // z[i] ∈ {0,1}: scenario i satisfied or not
    IntVar       obj;  // scaled objective = Σ_k c_int[k] * x[k]  (÷ SCALE for the true value)

    // Pointer to the shared data (read-only, not cloned).
    const MKPSharedData* data;

    // Lagrangian multipliers — only one is used depending on bound_mode.
    // SLD  : lambda_sld  (N × n)      — inherited/updated by more() in SLD mode
    // DLD : lambda_dld (N × m × n)  — inherited/updated by more() in DLD mode
    // The other field stays empty (Vec2d{} or Vec3d{}) → no memory overhead.
    Vec2d lambda_sld;    // (N, n)      — mode SLD
    Vec3d lambda_dld;   // (N, m, n)   — mode DLD

    // false → first call: cold start (T_root iters); true → warm start (T_node iters)
    bool lambda_warmed = false;

    // ── Incremental residual state (avoids rebuilding b_adj from data->b
    // by summing ALL of fixed_one again at each node) ─
    //
    // b_res[i][j]   : residual capacity of scenario i, constraint j, after
    //                 deducting the items fixed to 1 (inherited/updated by more()).
    // fixed_mask[k] : 0 = not yet accounted for, 1 = already accounted for (fixed to
    //                 0 or 1) — used to detect, at each call, ONLY the
    //                 variables newly fixed since the parent node (delta,
    //                 usually 1, sometimes more if CP propagation fixed
    //                 variables in addition to the explicit branching).
    // fp_running    : fixed profit (Σ c[k] for k fixed to 1), updated at the same
    //                 pace as b_res instead of being summed again at each more().
    Vec2d                b_res;
    std::vector<int8_t>  fixed_mask;
    double               fp_running = 0.0;

    // ─────────────────────────────────────────────────────────────────────────
    // BoundBrancher — custom brancher that triggers the SLD bounding
    // ─────────────────────────────────────────────────────────────────────────
    //
    // Gecode uses "branchers" to choose which variable to instantiate and
    // with which value. This brancher only handles the variables x[k].
    //
    // Main role: after each commit (fixing x[k] = v), call
    // more() on the space to compute the SLD bound and post it as the
    // constraint obj ≤ ⌈UB⌉.
    //
    // If the constraint is contradictory (bound < best known solution),
    // Gecode detects the failure and prunes the branch without exploring the children.
    class BoundBrancher : public Brancher {
    protected:
        ViewArray<Int::BoolView> vars;  // internal Gecode views on the BoolVar x[k]

        // PosVal: branching decision = (variable index, chosen value).
        // Inherits from Choice (Gecode structure to serialize the decisions).
        struct PosVal : public Choice {
            int pos;  // index of the chosen variable
            int val;  // value: 1 (left branch) or 0 (right branch)
            PosVal(const BoundBrancher& b, int p, int v)
                : Choice(b, 2), pos(p), val(v) {}
            // archive(): serializes the decision for the search engine
            void archive(Archive& e) const override {
                Choice::archive(e); e << pos << val;
            }
        };

    public:
        // Initialization constructor: associates the brancher with the views x[k]
        BoundBrancher(Home home, ViewArray<Int::BoolView>& v)
            : Brancher(home), vars(v) {}

        // post(): static method to attach this brancher to the home space.
        // Gecode allocates the brancher in the space (custom memory management).
        static void post(Home home, ViewArray<Int::BoolView>& v) {
            new (home) BoundBrancher(home, v);
        }

        // dispose(): frees the resources of the brancher when the space is destroyed.
        size_t dispose(Space& home) override {
            Brancher::dispose(home); return sizeof(*this);
        }

        // Cloning constructor: called by Gecode when the space is cloned.
        // Copies the brancher into the new home space and updates the views.
        BoundBrancher(Space& home, BoundBrancher& b)
            : Brancher(home, b) { vars.update(home, b.vars); }

        // copy(): creates a copy of this brancher in the home space (required by Gecode).
        Brancher* copy(Space& home) override {
            return new (home) BoundBrancher(home, *this);
        }

        // status(): returns true if this brancher still has work to do.
        // Here: at least one variable x[k] is not fixed yet.
        // When all variables are fixed, Gecode moves to the next brancher
        // (the one on z) or concludes that the solution is complete.
        bool status(const Space& home) const override {
            for (int i = 0; i < vars.size(); ++i)
                if (!vars[i].assigned()) return true;
            return false;
        }

        // choice(): chooses the next variable to branch on (RATIO heuristic).
        // The items are scanned in branch_order (decreasing ratio c/weight)
        // and the first one not yet fixed is taken — identical to bab_mkp.cpp.
        // Value 1 tried first (favors selecting profitable items).
        Choice* choice(Space& home) override {
            const auto& order = static_cast<MKPSpaceSLD&>(home).data->branch_order;
            for (int k : order)
                if (!vars[k].assigned())
                    return new PosVal(*this, k, 1);
            GECODE_NEVER;
            return nullptr;
        }

        // choice(Archive): rebuilds a decision from an archive (distributed search).
        Choice* choice(const Space&, Archive& e) override {
            int pos, val; e >> pos >> val;
            return new PosVal(*this, pos, val);
        }

        // commit(): applies the decision (x[pos] = val) to the home space.
        //
        // a == 0: main branch        → x[pos] = 1
        // a == 1: alternative branch → x[pos] = 0
        //
        // After the fixing, if propagation has not failed, more() is called
        // to compute the SLD bound on the residual subproblem and post it
        // as a constraint on obj. If this constraint is infeasible (bound < LB),
        // Gecode detects ES_FAILED at the next propagation.
        //
        // EXCEPT if data->defer_bound_to_driver == true (see the comment on this
        // field, MKPSharedData): in that case, the variable is fixed and we
        // stop there — it is up to the driver (DFS loop) to call more()
        // itself, AFTER letting pure CP propagation (status())
        // have a first chance to make the node fail without paying the cost of
        // the bound. Default false: historical behavior unchanged for the
        // other users.
        ExecStatus commit(Space& home, const Choice& c, unsigned int a) override {
            const PosVal& pv = static_cast<const PosVal&>(c);
            int pos = pv.pos;
            int val = (a == 0) ? 1 : 0;

            // Tries to fix vars[pos] = val; returns ES_FAILED on contradiction
            ExecStatus es = me_failed(vars[pos].eq(home, val))
                            ? ES_FAILED : ES_OK;

            auto& sp = static_cast<MKPSpaceSLD&>(home);
            // Only computes the bound if the fixing is consistent with the constraints
            if (es == ES_OK && !sp.data->defer_bound_to_driver)
                sp.more();

            return es;
        }

        // print(): prints the decision for debugging (optional).
        void print(const Space&, const Choice& c, unsigned int a,
                   std::ostream& os) const override {
            const PosVal& pv = static_cast<const PosVal&>(c);
            os << "x[" << pv.pos << "] = " << (a == 0 ? 1 : 0);
        }
    };

    // ─────────────────────────────────────────────────────────────────────────
    // Root constructor
    // ─────────────────────────────────────────────────────────────────────────
    //
    // Builds the initial space (root of the B&B tree):
    //   - creates the CP variables x, z, obj
    //   - posts all the constraints (reification, chance constraint, objective)
    //   - attaches the BoundBrancher on x and a standard brancher on z
    //
    // The integer coefficients (c_int, A_int, b_int) come from MKPSharedData.

    explicit MKPSpaceSLD(const MKPSharedData* d)
        : x(*this, d->n, 0, 1),
          z(*this, d->N, 0, 1),
          obj(*this, 0, d->obj_max),
          data(d),
          lambda_sld (d->bound_mode == BoundMode::SLD
                       ? Vec2d(d->N, Vec1d(d->n, 0.0)) : Vec2d{}),
          lambda_dld(d->bound_mode == BoundMode::DLD
                       ? Vec3d(d->N, Vec2d(d->m, Vec1d(d->n, 0.0))) : Vec3d{}),
          b_res(d->b),                    // root: no item fixed, full capacity
          fixed_mask(d->n, 0)
    {
        int n = d->n, m = d->m, N = d->N;

        // Minimum number of scenarios to satisfy to respect the chance constraint:
        //   Σ_i z_i ≥ ⌈(1−ε) N⌉
        int min_feas = static_cast<int>(std::ceil((1.0 - d->epsilon) * N));

        // channel(): creates IntVars linked to the BoolVar x[k], needed to
        // pass BoolVars into linear() constraints, which expect IntVars.
        IntVarArgs x_int(n);
        for (int k = 0; k < n; ++k) x_int[k] = channel(*this, x[k]);

        // Reified constraints: z[i] = 1 → Σ_k A_i[j][k] x[k] ≤ b_i[j]
        // RM_IMP = implication (if z[i]=1 then the constraint must be satisfied).
        // If z[i]=0, the constraint is ignored.
        // Propagation: if Gecode proves that the constraint cannot be satisfied,
        // it forces z[i]=0 automatically (reverse propagation of the reification).
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < m; ++j) {
                IntArgs coefs(n);
                for (int k = 0; k < n; ++k) coefs[k] = d->A_int[i][j][k];
                linear(*this, coefs, x_int, IRT_LQ, d->b_int[i][j],
                       Reify(z[i], RM_IMP));
            }

        // Chance constraint: at least min_feas scenarios must be satisfied
        linear(*this, z, IRT_GQ, min_feas);

        // Definition of the objective: obj = Σ_k c_int[k] * x[k]
        // Gecode maximizes the variable returned by cost() (= obj).
        IntArgs c_args(n);
        for (int k = 0; k < n; ++k) c_args[k] = d->c_int[k];
        linear(*this, c_args, x_int, IRT_EQ, obj);

        // Initial incumbent: if a lower bound is given (greedy solution),
        // obj >= initial_lb_int is required. Gecode will then only explore the branches
        // that can exceed this value — equivalent to warming up the incumbent.
        if (d->initial_lb_int > 0)
            rel(*this, obj >= d->initial_lb_int);

        // Attaches the BoundBrancher on x.
        // Note: BoolVarArray is not directly convertible to ViewArray,
        // so we go through BoolVarArgs (VarArgArray), which is accepted.
        BoolVarArgs x_args(n);
        for (int k = 0; k < n; ++k) x_args[k] = x[k];
        ViewArray<Int::BoolView> xv(*this, x_args);
        BoundBrancher::post(*this, xv);

        // Standard brancher on z (after x is completely fixed).
        // BOOL_VAL_MAX(): tries z[i]=1 first (favors satisfied scenarios).
        branch(*this, z, BOOL_VAR_NONE(), BOOL_VAL_MAX());
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Cloning constructor (required by Gecode)
    // ─────────────────────────────────────────────────────────────────────────
    //
    // Gecode clones the current space at each branching to explore the two
    // branches independently. This constructor copies the CP variables into the
    // new home space (through update()) and copies the data pointer (not the data).

    MKPSpaceSLD(MKPSpaceSLD& s)
        : IntMaximizeSpace(s), data(s.data),
          lambda_warmed(s.lambda_warmed)
    {
        x.update(*this, s.x);
        z.update(*this, s.z);
        obj.update(*this, s.obj);

        // Diagnostic: isolate the copy time of OUR state (initialization
        // lists replaced by timed assignments in
        // the body — identical cost, just measured separately from the rest of the
        // native Gecode cloning).
        using Clock = std::chrono::steady_clock;
        auto t_clone_start = Clock::now();
        lambda_sld  = s.lambda_sld;
        lambda_dld = s.lambda_dld;
        b_res        = s.b_res;
        fixed_mask   = s.fixed_mask;
        fp_running   = s.fp_running;
        data->t_clone_state_s += std::chrono::duration<double>(
            Clock::now() - t_clone_start).count();
        data->clone_count++;
    }

    // copy(): called by Gecode to clone this space. Must return a new
    // space built with the cloning constructor.
    // Diagnostic: times the FULL cloning (IntMaximizeSpace base + our
    // members), to isolate by subtraction what is NOT our state
    // (t_clone_total_s - t_clone_state_s = native Gecode cloning of the
    // BoolVarArray/IntVar/propagators) from the rest of t_bab_pure_s (dispatch
    // BoundBrancher::choice()/commit() outside more(), CP propagation triggered
    // by the search engine).
    Space* copy() override {
        using Clock = std::chrono::steady_clock;
        auto t0 = Clock::now();
        Space* s = new MKPSpaceSLD(*this);
        data->t_clone_total_s += std::chrono::duration<double>(Clock::now() - t0).count();
        return s;
    }

    // cost(): returns the variable that Gecode must maximize.
    // IntMaximizeSpace uses this variable to maintain the lower bound
    // (incumbent) and prune the branches whose obj cannot exceed it.
    IntVar  cost()  const override { return obj; }

    // ─────────────────────────────────────────────────────────────────────────
    // more() — computation of the SLD bound and propagation in the current space
    // ─────────────────────────────────────────────────────────────────────────
    //
    // Called by BoundBrancher::commit() after each fixing of a variable x[k].
    //
    // Algorithm:
    //   1. Scan x[0..n-1] to identify the free variables (L) and those fixed to 1 (F₁).
    //   2. Compute the fixed profit fp = Σ_{k ∈ F₁} c[k].
    //   3. Build the reduced subproblem:
    //        c_free   = c restricted to L
    //        A_free   = A restricted to the columns L
    //        b_adj[i][j] = b[i][j] - Σ_{k ∈ F₁} A[i][j][k]   (residual capacity)
    //   4. Call solve_sld() on this subproblem to obtain SLD*.
    //   5. UB = fp + SLD*
    //   6. Post  obj ≤ ⌈UB × SCALE⌉  in the current space.
    //      If this constraint contradicts the current domain of obj,
    //      Gecode propagation will detect a failure → branch pruned.
    //
    // Note: no warm start here (lambda_init = {}). Each call restarts from λ=0.
    // Consequence: the bound is less precise than in bab_mkp.cpp (which warm-starts),
    // but the implementation is simpler.
    //
    // Returns true if a constraint obj ≤ ub_int was actually posted
    // (hence if a repropagation through status() is worthwhile), false otherwise —
    // REF, GNN_ROOT already warmed, leaf in x, gnn_min_depth_frac not
    // reached, or a bound computed but not improving obj.max(). Used
    // by the driver when data->defer_bound_to_driver == true (see
    // solve_gecode_bab_mkp) to only call status() again when needed; ignored
    // (value discarded) when more() is still called from
    // BoundBrancher::commit() (defer_bound_to_driver == false).

    bool more() {
        // REF mode: bare SLD skeleton — same branching heuristic, same
        // greedy incumbent, same DFS engine as SLD/DLD, but NO
        // subproblem reconstruction and NO bound computed/posted.
        // Short-circuit even before the scan of the variables (Step 1): this scan
        // and the incremental update of b_res/fp_running only exist
        // to serve the bound computation, so they have no place here.
        if (data->bound_mode == BoundMode::REF) {
            data->more_calls++;
            return false;
        }

        // GNN_ROOT / GNN_ROOT_DLD mode: the bound is computed only ONCE
        // per lineage (at the first more() call, see lambda_warmed inherited through
        // cloning — same notion of "first call" as is_first below /
        // T_root vs T_node). Once lambda_warmed==true, we behave
        // as REF: same short-circuit BEFORE the scan of the variables (Step 1),
        // which is only useful to feed a later bound computation.
        if ((data->bound_mode == BoundMode::GNN_ROOT ||
             data->bound_mode == BoundMode::GNN_ROOT_DLD) && lambda_warmed) {
            data->more_calls++;
            return false;
        }

        const int n = data->n;
        const int m = data->m;
        const int N = data->N;

        // Step 1: identify the current state of the variables x, AND update
        // the incremental residual state (b_res, fp_running) for the ONLY
        // variables newly fixed since the parent node (delta — usually
        // a single one, the explicit branching; sometimes more if the
        // CP propagation fixed additional variables). Replaces the
        // full reconstruction of b_adj/fp from data->b/data->c at each
        // node (cost O(N·m·n) previously, summed over ALL of fixed_one) by a
        // cost O(N·m·|delta|) — b_res/fixed_mask are cloned from one node to the next
        // like lambda_sld/lambda_dld, so they already carry the state of the parent.
        //
        // x_mask is only used by the GNN mode (0=fixed_0, 1=fixed_1, 2=free, on
        // the COMPLETE instance) — negligible O(n) cost, it is always built
        // so as not to complicate this loop with a branch per mode.
        std::vector<int> free_vars;   // indices of the x[k] not yet fixed
        std::vector<int8_t> x_mask(n, 2);
        free_vars.reserve(n);

        for (int k = 0; k < n; ++k) {
            if (!x[k].assigned()) {
                free_vars.push_back(k);
                continue;
            }
            int val = x[k].val();
            x_mask[k] = static_cast<int8_t>(val);

            if (fixed_mask[k] != 0) continue;  // already accounted for at a previous call
            fixed_mask[k] = 1;
            if (val == 1) {
                for (int i = 0; i < N; ++i)
                    for (int j = 0; j < m; ++j)
                        b_res[i][j] -= data->A[i][j][k];
                fp_running += data->c[k];
            }
        }

        // Counts this call (even the leaves where we exit early)
        data->more_calls++;

        // At a leaf (everything fixed), no bound to compute: the objective is exact.
        if (free_vars.empty()) return false;

        const int n_free = static_cast<int>(free_vars.size());

        // depth = number of x variables already fixed (0 = root). Used for
        // the GNN bound (query()) AND for the per-depth statistics
        // below — a single computation, a single definition.
        const int depth = n - n_free;
        data->nodes_by_depth[depth]++;

        // Step 2: profit of the items already selected — maintained incrementally
        // in fp_running (step 1); no need to sum fixed_one again here.
        double fp = fp_running;

        // ── GNN / GNN_ROOT mode: one-shot bound, BEFORE building the
        // reduced subproblem (Step 3) — the latter is only used by the
        // SLD/DLD modes; building it here anyway would waste
        // O(N·m·n_free) per node for nothing. A single inference
        // (data->gnn_client), no warm start nor
        // iterative refinement: the predicted bound is posted as
        // is. x_mask covers the complete instance — the backend
        // rebuilds the residual subproblem itself from this mask
        // (see build_graph, which accepts a mask rather than a
        // shrunk instance).
        // In GNN_ROOT, this block is only reached while lambda_warmed was
        // still false (guaranteed by the short-circuit above): it is therefore
        // always the first (and last) call of the lineage.
        // GNN mode only: below the relative depth threshold, the GNN call
        // is skipped for this node (see the doc of MKPSharedData::gnn_min_depth_frac
        // — the existing measurements show that the bound there almost
        // never causes an immediate fail). nodes_by_depth is already
        // counted above; no bound is computed/posted here, so
        // neither t_bound_by_depth nor ub_tightened_by_depth change for this depth.
        if (data->bound_mode == BoundMode::GNN &&
            depth < static_cast<int>(std::ceil(data->gnn_min_depth_frac * n))) {
            return false;
        }

        // Symmetric: in GNN mode, beyond the threshold gnn_max_depth_frac, we
        // stop computing/posting the bound (see the doc of
        // MKPSharedData::gnn_max_depth_frac above). Same accounting
        // as the min threshold (nodes_by_depth already incremented, no bound
        // computed here).
        if (data->bound_mode == BoundMode::GNN &&
            depth > static_cast<int>(std::floor(data->gnn_max_depth_frac * n))) {
            return false;
        }

        // GNN mode only: local proxy gap_rel = (obj.max()-obj.min())/obj.max(),
        // available at no cost (obj already propagated by the CP inherited from the ancestors,
        // before any bound computation at THIS node). If the domain is still too
        // wide, the GNN call is skipped — see the doc of MKPSharedData::gnn_min_gap_frac.
        if (data->bound_mode == BoundMode::GNN && data->gnn_min_gap_frac > 0.0) {
            const double gap_rel = static_cast<double>(obj.max() - obj.min()) /
                                    static_cast<double>(obj.max());
            if (gap_rel > data->gnn_min_gap_frac) {
                return false;
            }
        }

        if (data->bound_mode == BoundMode::GNN || data->bound_mode == BoundMode::GNN_ROOT ||
            data->bound_mode == BoundMode::GNN_ROOT_DLD) {
            using Clock = std::chrono::steady_clock;
            auto t_bound_start = Clock::now();
            const bool is_first = !lambda_warmed;

            GNNCallTiming timing;
            // b_res (this->b_res) is already up to date at this point (maintained
            // incrementally in Step 1 above) — pass it
            // directly to the backend instead of letting it recompute it from
            // x_mask (redundant O(N·m·|F1|) cost,
            // growing with depth, which explained why the cost
            // per node of the GNN mode did not decrease with depth,
            // unlike SLD/DLD).
            double ub_relative = data->gnn_client->query(x_mask, b_res, fp, /*depth=*/depth, timing);
            double ub = fp + ub_relative;

            // Debug: node-by-node trace (diagnosis of a false-optimal bug in batched mode)
            // — opt-in through
            // GNN_TRACE_DEBUG, no cost if missing. Parseable CSV format:
            // TRACE,<full x_mask>,<depth>,<fp>,<ub_relative>,<ub>,<obj_min>,<obj_max>
            // obj_min/obj_max: domain (SCALE units) right AFTER the GNN call
            // but BEFORE the rel(obj <= ub_int) below — hence reflects the state
            // obtained by the CP propagation inherited from the ancestors alone, used
            // to test a local proxy (gap = obj_max - obj_min) candidate for
            // deciding whether the GNN call is worth its cost.
            if (std::getenv("GNN_TRACE_DEBUG")) {
                std::string mstr; mstr.reserve(n);
                for (int k = 0; k < n; ++k) mstr += static_cast<char>('0' + x_mask[k]);
                std::fprintf(stderr, "TRACE,%s,%d,%.6f,%.6f,%.6f,%d,%d\n",
                             mstr.c_str(), depth, fp, ub_relative, ub, obj.min(), obj.max());
            }

            data->t_gnn_graph_build_s   += timing.t_graph_build_s;
            data->t_gnn_graph_features_s += timing.t_graph_features_s;
            data->t_gnn_graph_edges_s    += timing.t_graph_edges_s;
            data->t_gnn_forward_s       += timing.t_forward_s;
            data->t_gnn_bound_compute_s += timing.t_bound_compute_s;

            double elapsed_bound = std::chrono::duration<double>(
                Clock::now() - t_bound_start).count();
            data->t_gnn_ipc_overhead_s += elapsed_bound -
                (timing.t_graph_build_s + timing.t_forward_s + timing.t_bound_compute_s);

            data->t_bound_total_s += elapsed_bound;
            data->t_bound_by_depth[depth] += elapsed_bound;
            if (is_first) { data->root_bound_time_s = elapsed_bound; data->root_bound_value = ub; }
            lambda_warmed = true;

            if (ub > data->best_open_ub) data->best_open_ub = ub;
            int ub_int = static_cast<int>(std::ceil(ub * data->SCALE));
            const bool posted = ub_int < obj.max();
            if (posted) {
                data->ub_tightened++;
                data->ub_tightened_by_depth[depth]++;
                if (ub_int < obj.min()) {
                    data->fails_from_bound++;
                    data->fails_from_bound_by_depth[depth]++;
                }
                rel(*this, obj <= ub_int);
            }
            return posted;
        }

        // Step 3: build the reduced subproblem (floating point, for SLD/DLD).
        // Timer started HERE (before the O(N·m·n_free) reconstruction of A_free/b_adj),
        // not only around solve_sld/solve_dld: this reconstruction is a
        // cost of the bound computation (the equivalent exists on the GNN side, in build_graph,
        // and IS counted in t_gnn_graph_build_s) — the old
        // placement of the timer (right before step 4) wrongly counted it in
        // t_bab_pure_s, artificially inflating the "pure B&B" of SLD/DLD with
        // respect to the GNN mode.
        using Clock = std::chrono::steady_clock;
        auto t_bound_start = Clock::now();

        Vec1d c_free(n_free);
        for (int kf = 0; kf < n_free; ++kf)
            c_free[kf] = data->c[free_vars[kf]];

        // Submatrix A restricted to the free variables — still O(N·m·n_free):
        // not handled by the incremental update (would require passing an indexed
        // access to solve_sld/solve_dld rather than a pre-packed array;
        // left for a separate change if the gain below is not enough).
        Vec3d A_free(N, Vec2d(m, Vec1d(n_free, 0.0)));
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < m; ++j)
                for (int kf = 0; kf < n_free; ++kf)
                    A_free[i][j][kf] = data->A[i][j][free_vars[kf]];

        // b_adj == b_res: already up to date since step 1 (incremental update),
        // no more reconstruction from data->b + sum over fixed_one here.
        const Vec2d& b_adj = b_res;

        // Step 4: warm start — project the λ of the current node onto the free variables.
        // lambda_warmed == false → inherited λ is zero (cold start) → T_root iterations.
        // lambda_warmed == true  → inherited λ is nonzero (warm start) → T_node iterations.
        // Each space inherits lambda_warmed from its parent through the clone: the grandchildren
        // see lambda_warmed=true as soon as the parent has already called more().
        bool is_first = !lambda_warmed;

        // Number of iterations and tolerance depending on the mode
        int    T_iters;
        double node_tol;
        if (is_first) {
            T_iters   = data->T_root;
            node_tol  = data->rel_tol;
        } else if (data->patience_mode) {
            T_iters   = data->patience_max_iters;   // plafond
            node_tol  = data->patience_tol;         // early stop at 10^-1
        } else {
            T_iters   = data->T_node;
            node_tol  = data->rel_tol;
        }

        double ub;  // upper bound returned by the chosen Lagrangian solver

        if (data->bound_mode == BoundMode::SLD) {
            // ── Mode SLD : ζᵢ exact (B&B multi-dim), λ ∈ R^{N×n} ─────────────
            Vec2d lambda_init(N, Vec1d(n_free, 0.0));
            if (!is_first)
                for (int i = 0; i < N; ++i)
                    for (int kf = 0; kf < n_free; ++kf)
                        lambda_init[i][kf] = lambda_sld[i][free_vars[kf]];

            // Choice of the ζ_i method, see the doc of MKPSharedData::use_surrogate_zeta.
            // solve_sld() dispatches through SLDProblem& (virtual): polymorphism
            // required to choose the concrete type at run time without duplicating
            // the solve_sld call below.
            std::unique_ptr<MKPProblem> prob_ptr = data->use_surrogate_zeta
                ? std::unique_ptr<MKPProblem>(std::make_unique<MKPProblemBnBSurrogate>(
                      c_free, data->p, A_free, b_adj, data->epsilon))
                : std::unique_ptr<MKPProblem>(std::make_unique<MKPProblemBnB>(
                      c_free, data->p, A_free, b_adj, data->epsilon));
            // log_interval=1 ONLY at the root (is_first): res.convergence
            // then carries the full trace L1(t) for t=0..T_root-1, dumped
            // below under ROOT_SUBGRAD_TRACE (comparison with the root-only GNN
            // forward). At the
            // following nodes (warm start, T_node), log_interval stays at 0
            // (production behavior unchanged — no logging cost
            // repeated at each node of the tree).
            // target_relative: see the doc of MKPSharedData::gnn_compare_bound —
            // only at the root (is_first), converted from the absolute
            // scale (fp + L1) to the relative scale (L1 alone) expected
            // by solve_sld. Disabled (1e18) at the following nodes.
            double target_relative = is_first ? (data->gnn_compare_bound - fp) : 1e18;
            SLDResult res = solve_sld(*prob_ptr, T_iters, is_first ? 1 : 0, false, -1.0,
                                        node_tol, data->tol_window, -1e18,
                                        lambda_init, -1.0, 50, target_relative);

            for (int i = 0; i < N; ++i)
                for (int kf = 0; kf < n_free; ++kf)
                    lambda_sld[i][free_vars[kf]] = res.lambda_star[i][kf];
            ub = fp + res.SLD_star;

            // Opt-in trace (ROOT_SUBGRAD_TRACE=1): best_upper(t) = fp + min
            // of the L1 seen up to iteration t — same quantity as
            // root_bound_value, but at EACH iteration rather than only at
            // the end. Used to find t* = min{t : best_upper(t) <= GNN root
            // bound} in post-processing (no cost if the environment variable is
            // missing).
            if (is_first && std::getenv("ROOT_SUBGRAD_TRACE")) {
                double running_best = 1e18;
                for (size_t t = 0; t < res.convergence.size(); ++t) {
                    running_best = std::min(running_best, res.convergence[t]);
                    std::fprintf(stderr, "SUBGRAD_TRACE,sld,%zu,%.6f\n",
                                 t + 1, fp + running_best);
                }
            }

        } else {
            // ── Mode DLD : ζᵢⱼ LP-relax 1D, λ ∈ R^{N×m×n} ───────────────────
            Vec3d lambda_init(N, Vec2d(m, Vec1d(n_free, 0.0)));
            if (!is_first)
                for (int i = 0; i < N; ++i)
                    for (int j = 0; j < m; ++j)
                        for (int kf = 0; kf < n_free; ++kf)
                            lambda_init[i][j][kf] = lambda_dld[i][j][free_vars[kf]];

            MKPDLDProblem prob(c_free, data->p, A_free, b_adj, data->epsilon);
            // log_interval, target_relative: see the symmetric comments on the SLD side above.
            double target_relative = is_first ? (data->gnn_compare_bound - fp) : 1e18;
            DLDResult res = solve_dld(prob, T_iters, is_first ? 1 : 0, false, -1.0,
                                          node_tol, data->tol_window, -1e18,
                                          lambda_init, target_relative);

            for (int i = 0; i < N; ++i)
                for (int j = 0; j < m; ++j)
                    for (int kf = 0; kf < n_free; ++kf)
                        lambda_dld[i][j][free_vars[kf]] = res.lambda_star[i][j][kf];
            ub = fp + res.DLD_star;

            // Opt-in trace: see the symmetric comment on the SLD side above.
            if (is_first && std::getenv("ROOT_SUBGRAD_TRACE")) {
                double running_best = 1e18;
                for (size_t t = 0; t < res.convergence.size(); ++t) {
                    running_best = std::min(running_best, res.convergence[t]);
                    std::fprintf(stderr, "SUBGRAD_TRACE,dld,%zu,%.6f\n",
                                 t + 1, fp + running_best);
                }
            }
        }

        double elapsed_bound = std::chrono::duration<double>(
            Clock::now() - t_bound_start).count();
        data->t_bound_total_s += elapsed_bound;
        data->t_bound_by_depth[depth] += elapsed_bound;
        if (is_first) {
            data->root_bound_time_s = elapsed_bound;
            data->root_bound_value  = ub;
        }

        lambda_warmed = true;
        if (ub > data->best_open_ub) data->best_open_ub = ub;  // update of the best UB seen
        int    ub_int = static_cast<int>(std::ceil(ub * data->SCALE));

        // The bound is only useful if it reduces the current domain of obj.
        // obj.max() is the maximum value still reachable according to Gecode.
        const bool posted = ub_int < obj.max();
        if (posted) {
            data->ub_tightened++;
            data->ub_tightened_by_depth[depth]++;

            // If ub_int is already below the minimum of obj, the contradiction is
            // immediate: this fail comes directly from our bound, not from CP propagation.
            if (ub_int < obj.min()) {
                data->fails_from_bound++;
                data->fails_from_bound_by_depth[depth]++;
            }

            rel(*this, obj <= ub_int);
        }
        // If ub_int >= obj.max(), the bound changes nothing: it is not posted.
        return posted;
    }
};

// ═════════════════════════════════════════════════════════════════════════════
// greedy_mkp — feasible greedy solution for CCMKP
// ═════════════════════════════════════════════════════════════════════════════
//
// Sorts the items by decreasing ratio c_k / (surrogate weight), adds them
// one by one as long as the chance constraint is satisfied.
//
// Returns (greedy value, binary assignment x ∈ {0,1}^n).
// Used to initialize the incumbent of Gecode before the B&B search.

std::pair<double, std::vector<int8_t>> greedy_mkp(
    const Vec1d& c, const Vec1d& p,
    const Vec3d& A, const Vec2d& b,
    double epsilon);

// ═════════════════════════════════════════════════════════════════════════════
// solve_gecode_sld_mkp — public entry point
// ═════════════════════════════════════════════════════════════════════════════
//
// Builds MKPSharedData, creates the root space, runs the search engine
// and returns the solve statistics.
//
// Parameters:
//   n, m, N   : problem dimensions
//   epsilon   : risk level ε ∈ (0,1)
//   c, p, A, b : problem data (float)
//   time_lim  : time limit in seconds (-1 = unlimited)
//   T_node    : SLD subgradient iterations per node (default 30)

// gnn_checkpoint_path: required if bound_mode == BoundMode::GNN (path to the
//   .pt) — throws std::invalid_argument if empty in this mode.
// gnn_backend / gnn_variant: only the "native" backend (in-process LibTorch,
//   TorchScript) with the "sd_edit" graph is available (gnn_variant ignored in
//   GNN_ROOT_DLD). gnn_python_exe / gnn_server_script: kept for
//   signature compatibility, unused.
// gnn_min_depth_frac: GNN mode only (ignored elsewhere, including
//   GNN_ROOT) — skips the GNN call while depth/n < gnn_min_depth_frac (see
//   the doc of MKPSharedData::gnn_min_depth_frac in gecode_bab.hpp). Default
//   0.0 = bound computed at each node from the root (historical behavior).
// gnn_min_gap_frac: GNN mode only — skips the GNN call if the local proxy
//   gap_rel = (obj.max()-obj.min())/obj.max() exceeds this threshold (see the doc of
//   MKPSharedData::gnn_min_gap_frac). Default 0.0 = never skipped.
// gnn_max_depth_frac: symmetric of gnn_min_depth_frac — skips the GNN call
//   as soon as depth/n > gnn_max_depth_frac (see the doc of
//   MKPSharedData::gnn_max_depth_frac). Default 1.0 = never skipped.
// use_surrogate_zeta: SLD mode only — see the doc of
//   MKPSharedData::use_surrogate_zeta. Default false = historical behavior
//   (MKPProblemBnB).
GecodeSLDResult solve_gecode_bab_mkp(
    int n, int m, int N, double epsilon,
    const Vec1d& c, const Vec1d& p,
    const Vec3d& A, const Vec2d& b,
    double    time_lim      = 300.0,
    int       T_root        = 200,
    int       T_node        = 30,
    BoundMode bound_mode    = BoundMode::SLD,
    bool      patience_mode = false,
    double    patience_tol  = 0.1,
    std::string gnn_checkpoint_path = "",
    std::string gnn_python_exe      = "python3",
    std::string gnn_device          = "cpu",
    std::string gnn_server_script   = "gnn/gnn_inference_server.py",
    std::string gnn_backend         = "native",
    std::string gnn_variant         = "sd_edit",
    double gnn_min_depth_frac       = 0.0,
    double gnn_min_gap_frac         = 0.0,
    double gnn_max_depth_frac       = 1.0,
    bool   use_surrogate_zeta       = false);
