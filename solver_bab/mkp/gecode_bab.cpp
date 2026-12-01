/*
 * gecode_bab.cpp — Implementation of greedy_mkp and solve_gecode_bab_mkp.
 */

#include "gecode_bab.hpp"
#include "gnn_sd_edit_native.hpp"
#include "gnn_dld_sd_edit_native.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#include <tuple>

// ═════════════════════════════════════════════════════════════════════════════
// greedy_mkp
// ═════════════════════════════════════════════════════════════════════════════

std::pair<double, std::vector<int8_t>> greedy_mkp(
    const Vec1d& c, const Vec1d& p,
    const Vec3d& A, const Vec2d& b,
    double epsilon)
{
    const int n = static_cast<int>(c.size());
    const int N = static_cast<int>(p.size());
    const int m = static_cast<int>(b[0].size());

    // Sort of the items by decreasing ratio c_k / surrogate_weight.
    // surrogate_weight = Σ_i Σ_j p_i * A_i[j][k] / b_i[j]  (normalized contribution)
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int bk) {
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

    // Feasibility check: P(∃j : Σ A_i[j][k] x_k > b_i[j]) ≤ ε
    auto feasible = [&](const std::vector<int8_t>& x) {
        double pv = 0.0;
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < m; ++j) {
                double load = 0.0;
                for (int k = 0; k < n; ++k)
                    if (x[k] == 1) load += A[i][j][k];
                if (load > b[i][j] + 1e-9) { pv += p[i]; break; }
            }
            if (pv > epsilon + 1e-9) return false;
        }
        return true;
    };

    std::vector<int8_t> x(n, 0);
    double val = 0.0;
    for (int k : order) {
        if (c[k] <= 0.0) continue;
        x[k] = 1;
        if (!feasible(x)) x[k] = 0;
        else              val  += c[k];
    }
    return {val, x};
}

GecodeSLDResult solve_gecode_bab_mkp(
    int n, int m, int N, double epsilon,
    const Vec1d& c, const Vec1d& p,
    const Vec3d& A, const Vec2d& b,
    double    time_lim,
    int       T_root,
    int       T_node,
    BoundMode bound_mode,
    bool      patience_mode,
    double    patience_tol,
    std::string gnn_checkpoint_path,
    std::string gnn_python_exe,
    std::string gnn_device,
    std::string gnn_server_script,
    std::string gnn_backend,
    std::string gnn_variant,
    double gnn_min_depth_frac,
    double gnn_min_gap_frac,
    double gnn_max_depth_frac,
    bool   use_surrogate_zeta)
{
    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();

    // ── 1. Greedy solution — initial incumbent ────────────────────────────────
    // A feasible solution is computed before launching Gecode.
    // Its value is posted as the constraint obj >= greedy_int in the constructor
    // of MKPSpaceSLD, which eliminates suboptimal branches from the start.
    auto [greedy_val, greedy_x] = greedy_mkp(c, p, A, b, epsilon);
    int greedy_int = static_cast<int>(std::floor(greedy_val * MKPSharedData::SCALE));

    // ── 2. Shared data ────────────────────────────────────────────────────────
    MKPSharedData shared(n, m, N, epsilon, c, p, A, b, T_node);
    shared.T_root         = T_root;
    shared.bound_mode     = bound_mode;
    shared.patience_mode  = patience_mode;
    shared.patience_tol   = patience_tol;
    shared.initial_lb_int = greedy_int;   // provides the incumbent to the root space
    shared.gnn_min_depth_frac = gnn_min_depth_frac;
    shared.gnn_min_gap_frac   = gnn_min_gap_frac;
    shared.gnn_max_depth_frac = gnn_max_depth_frac;
    shared.use_surrogate_zeta = use_surrogate_zeta;
    // GNN_COMPARE_BOUND: opt-in (environment variable, same pattern as
    // ROOT_SUBGRAD_TRACE) — see the doc of MKPSharedData::gnn_compare_bound.
    // Missing/unparsable → 1e18 (disabled, historical behavior).
    if (const char* env_bound = std::getenv("GNN_COMPARE_BOUND")) {
        try {
            shared.gnn_compare_bound = std::stod(env_bound);
        } catch (const std::exception&) {
            shared.gnn_compare_bound = 1e18;
        }
    }
    // Decouples more() from BoundBrancher::commit():
    // the DFS loop below explicitly calls more() AFTER a first
    // status() of pure CP propagation, so that the cost of the bound
    // (SLD/DLD/GNN) is only paid on the nodes that CP alone has not already killed.
    shared.defer_bound_to_driver = true;

    // ── 2bis. GNN modes: native backend (in-process LibTorch, TorchScript) ─────
    // Owned locally (unique_ptr) — shared.gnn_client is only a non-owning
    // pointer, valid during the whole solve.
    std::unique_ptr<GNNBoundBackend> gnn_client;
    double t_gnn_warmup_s = 0.0;
    if (bound_mode == BoundMode::GNN || bound_mode == BoundMode::GNN_ROOT ||
        bound_mode == BoundMode::GNN_ROOT_DLD) {
        if (gnn_checkpoint_path.empty())
            throw std::invalid_argument(
                "solve_gecode_bab_mkp : bound_mode=GNN/GNN_ROOT/GNN_ROOT_DLD requiert "
                "gnn_checkpoint_path");
        if (gnn_backend != "native" ||
            (bound_mode != BoundMode::GNN_ROOT_DLD && gnn_variant != "sd_edit"))
            throw std::invalid_argument(
                "solve_gecode_bab_mkp : seuls gnn_backend=native et gnn_variant=sd_edit "
                "sont disponibles (reçu \"" + gnn_backend + "\" / \"" + gnn_variant + "\")");
        {
            // GNN_ROOT_DLD: single-node adapter around the batched DLD backend
            // (GNNDLDSdEditNativeBatched, batch of size 1). SLD: GNNSdEditNative
            // (sd_edit graph, star centered on scenario 0).
            if (bound_mode == BoundMode::GNN_ROOT_DLD)
                gnn_client = std::make_unique<GNNDLDSdEditNative>(
                    gnn_checkpoint_path, gnn_device, n, m, N, epsilon, c, p, A, b,
                    use_surrogate_zeta);
            else
                gnn_client = std::make_unique<GNNSdEditNative>(
                    gnn_checkpoint_path, gnn_device, n, m, N, epsilon, c, p, A, b);

            // TorchScript warm-up (identical for both variants —
            // same "profiling" JIT mechanism, independent of the topology of the
            // graph): the JIT executor ("profiling" mode)
            // recompiles once PER DISTINCT SHAPE of input tensor
            // (n_g = number of items still free, which decreases with the depth
            // of the B&B), then caches the compiled plan indefinitely — measured:
            // up to ~0.3 s for the
            // first encounter of n_g=20, almost free afterwards. Without this
            // warm-up, each new depth pays this tax once
            // during the timed search — here it is paid only
            // once per value of n_g, before starting, so that the
            // rest of the search only sees the steady regime.
            {
                auto t_warm0 = Clock::now();
                std::vector<int8_t> warm_mask(n, 0);
                for (int n_g = 1; n_g <= n; ++n_g) {
                    for (int k = 0; k < n_g; ++k) warm_mask[k] = 2;
                    for (int k = n_g; k < n; ++k) warm_mask[k] = 0;
                    GNNCallTiming warm_timing;
                    // warm_mask never fixes anything to 1 (only 0/free):
                    // b_res == b (full capacity) is therefore correct here, no
                    // need to recompute it for this simple shape
                    // warm-up.
                    for (int rep = 0; rep < 2; ++rep)
                        gnn_client->query(warm_mask, b, /*curr_cost=*/0.0,
                                          /*depth=*/n - n_g, warm_timing);
                }
                t_gnn_warmup_s = std::chrono::duration<double>(Clock::now() - t_warm0).count();
            }
        }
        shared.gnn_client = gnn_client.get();
    }

    // ── 2. DFS B&B with Gecode Spaces ────────────────────────────────────────
    // We manage the DFS stack (LIFO) ourselves using the public API of
    // Gecode: status() / choice() / commit() / clone().
    //
    // Sequence per node:
    //   1. pop(space) from the stack (last pushed = explored first)
    //   2. space->status(): propagates the constraints, returns SS_BRANCH/SS_SOLVED/SS_FAILED
    //   3. space->choice(): branching decision (RATIO variable, value 1 first)
    //   4. For a ∈ {0,1}:
    //      child = space->clone()
    //      child->commit(*c, a)   → BoundBrancher::commit() → more() → obj ≤ ub_int
    //      child->status()        → propagates, including obj ≤ ub_int
    //      push_back(child)       if child_ub > incumbent
    //   5. delete c; delete space

    auto time_ok = [&]() {
        if (time_lim <= 0.0) return true;
        return std::chrono::duration<double>(Clock::now() - t0).count() < time_lim;
    };

    using NodeTup = std::tuple<double, int, MKPSpaceSLD*>;  // (ub, depth, space)
    std::vector<NodeTup> open;  // pile DFS (LIFO)

    int64_t nodes          = 0;
    int64_t fails          = 0;
    int64_t max_depth      = 0;
    int64_t incumbent_impr = 0;
    double  best_val       = greedy_val;
    MKPSpaceSLD* best     = nullptr;

    // Initialize the root
    {
        MKPSpaceSLD* root = new MKPSpaceSLD(&shared);
        SpaceStatus rst = root->status();
        if (rst == SS_BRANCH) {
            double rub = root->obj.max() / (double)MKPSharedData::SCALE;
            open.push_back({rub, 0, root});
        } else if (rst == SS_SOLVED) {
            best_val = root->obj.val() / (double)MKPSharedData::SCALE;
            best = root; ++incumbent_impr;
        } else {
            delete root;  // infeasible from the root
        }
    }

    while (!open.empty() && time_ok()) {
        auto [ub, depth, space] = open.back(); open.pop_back();

        // Pruning by the incumbent
        if (ub <= best_val + 1e-6) { ++fails; delete space; continue; }

        SpaceStatus st = space->status();

        if (st == SS_FAILED) { ++fails; delete space; continue; }

        if (st == SS_SOLVED) {
            ++nodes;
            double val = space->obj.val() / (double)MKPSharedData::SCALE;
            if (val > best_val + 1e-9) {
                best_val = val; delete best; best = space; space = nullptr;
                ++incumbent_impr;
            } else { delete space; }
            continue;
        }

        // SS_BRANCH : branchement
        ++nodes;
        if (depth > max_depth) max_depth = depth;

        const Gecode::Choice* c = space->choice();

        for (int a = 0; a < 2; ++a) {
            MKPSpaceSLD* child = static_cast<MKPSpaceSLD*>(space->clone());
            child->commit(*c, a);                // fixation seule (defer_bound_to_driver=true,
                                                   // see BoundBrancher::commit()) — more() is
                                                   // NOT called here
            SpaceStatus cst = child->status();    // pure CP propagation: reified capacities,
                                                   // chance constraint — no bound yet

            if (cst == SS_FAILED) { ++fails; delete child; continue; }

            // Bound (SLD/DLD/GNN) computed only AFTER the
            // native CP propagation had its chance to kill the node
            // for free: in the old
            // order (bound posted from commit(), before any status()), the
            // full GNN cost was paid even on the nodes that fails_from_cp
            // shows already killed by CP alone, independently of the bound.
            // depth < n: still in the branching phase on x (more() does
            // nothing during the branching on z that follows, see more()) —
            // more() returns false if no constraint was posted
            // (REF, GNN_ROOT already warmed, gnn_min_depth_frac not reached,
            // or a bound that does not improve obj.max()), in which case the second
            // status() would be pure waste and is skipped.
            if (depth < n && child->more()) {
                cst = child->status();            // repropagates the freshly posted bound
                if (cst == SS_FAILED) { ++fails; delete child; continue; }
            }

            double cub = child->obj.max() / (double)MKPSharedData::SCALE;
            if (cub <= best_val + 1e-6) { ++fails; delete child; continue; }

            if (cst == SS_SOLVED) {
                double val = child->obj.val() / (double)MKPSharedData::SCALE;
                if (val > best_val + 1e-9) {
                    best_val = val; delete best; best = child; child = nullptr;
                    ++incumbent_impr;
                } else { delete child; }
                continue;
            }

            open.push_back({cub, depth + 1, child});
        }

        delete c;
        delete space;
    }

    bool timed_out = !open.empty();   // queue non vide → time limit atteinte

    // Free the nodes remaining in the queue
    while (!open.empty()) {
        auto [ub, d, sp] = open.back(); open.pop_back();
        delete sp;
    }

    double elapsed = std::chrono::duration<double>(Clock::now() - t0).count();

    // ── 7. Construction of the result ─────────────────────────────────────────
    GecodeSLDResult res;
    res.greedy_value     = greedy_val;
    res.best_open_ub     = shared.best_open_ub;
    res.solve_time_s     = elapsed;
    res.nodes            = nodes;
    res.fails            = fails;
    res.fails_from_bound = static_cast<int64_t>(shared.fails_from_bound);
    res.fails_from_cp    = fails - res.fails_from_bound;
    res.depth            = max_depth;
    res.incumbent_improvements = incumbent_impr;
    res.more_calls       = static_cast<int64_t>(shared.more_calls);
    res.ub_tightened       = static_cast<int64_t>(shared.ub_tightened);
    res.root_bound_time_s  = shared.root_bound_time_s;
    res.root_bound_value   = shared.root_bound_value;
    res.t_bound_total_s    = shared.t_bound_total_s;
    res.t_gnn_warmup_s     = t_gnn_warmup_s;
    res.t_bab_pure_s       = res.solve_time_s - shared.t_bound_total_s - t_gnn_warmup_s;
    res.clone_count        = shared.clone_count;
    res.t_clone_state_s    = shared.t_clone_state_s;
    res.t_clone_total_s    = shared.t_clone_total_s;
    res.t_gnn_graph_build_s   = shared.t_gnn_graph_build_s;
    res.t_gnn_graph_features_s = shared.t_gnn_graph_features_s;
    res.t_gnn_graph_edges_s    = shared.t_gnn_graph_edges_s;
    res.t_gnn_forward_s       = shared.t_gnn_forward_s;
    res.t_gnn_bound_compute_s = shared.t_gnn_bound_compute_s;
    res.t_gnn_ipc_overhead_s  = shared.t_gnn_ipc_overhead_s;
    res.nodes_by_depth             = shared.nodes_by_depth;
    res.ub_tightened_by_depth      = shared.ub_tightened_by_depth;
    res.fails_from_bound_by_depth  = shared.fails_from_bound_by_depth;
    res.t_bound_by_depth           = shared.t_bound_by_depth;

    if (best) {
        // Unscale the objective: best->obj.val() is in SCALE units
        res.objective = static_cast<double>(best->obj.val()) / shared.SCALE;
        res.feasible  = true;
        res.optimal   = !timed_out;
        res.status    = timed_out ? "FEASIBLE" : "OPTIMAL";
        delete best;
    } else {
        // No solution found: either infeasible, or time-out before the first solution
        res.objective = std::numeric_limits<double>::quiet_NaN();
        res.feasible  = false;
        res.optimal   = false;
        res.status    = timed_out ? "TIMEOUT" : "INFEASIBLE";
    }

    return res;
}
