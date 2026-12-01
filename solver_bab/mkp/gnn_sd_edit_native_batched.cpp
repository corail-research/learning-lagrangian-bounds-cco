/*
 * gnn_sd_edit_native_batched.cpp — Implementation (see
 * gnn_sd_edit_native_batched.hpp).
 *
 * Structural difference with gnn_sd_edit_native.cpp::build_graph_cpp():
 * the construction is split into two parts, precisely to allow
 * batching:
 *   - build_features_cpp(): everything that depends on the b_res/mask/cost of
 *     member b (node features X, 9-dim context, A_g/b_res_g/c_g for ζ)
 *     — called ONCE PER MEMBER of the batch (B times).
 *   - build_edges_sd_edit_cpp(): the edge topology (item_varies clique +
 *     scenario_varies star), which ONLY depends on (n_g, N_z) — hence
 *     IDENTICAL for all members of the same batch (same n_g guaranteed by
 *     the caller, see gnn_bound_backend_batch.hpp) — called ONLY ONCE
 *     per query_batch() call, then duplicated B times with an offset (block
 *     diagonal, see gnn_sd_edit_scriptable_batched.py).
 *
 * lagrangian_sld_cpp (computation of ζ/L1(λ)) is still called B times separately
 * (once per member, on its own A_g/b_res_g/c_g) — NOT easily
 * batchable (depends on data specific to each mask), and solve_zeta_batch
 * is already parallelized with OpenMP per scenario (not the bottleneck targeted by this
 * variant).
 */

#include "gnn_sd_edit_native_batched.hpp"
#include "gnn_sd_edit_scriptable_batched_export.hpp"

#include <torch/script.h>
#include <torch/cuda.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

extern "C" void solve_zeta_batch(int N_z, int m, int n_g, const double* cost,
                                  const double* A, const double* b_res, double* x_out);
extern "C" void solve_zeta_batch_surrogate(int N_z, int m, int n_g, const double* cost,
                                            const double* A, const double* b_res, double* x_out);

namespace {

// ── Quantities that ONLY depend on active_x (the set of items still
// free), never on b_res/fp — hence EXACTLY reusable between two
// nodes that share the same active_x, independently of which items were
// fixed to 1 to get there. Extracted from build_features_cpp to allow
// a cache per active_x in Impl (see
// Impl::active_x_cache) — motivated by the active_set_counts instrumentation
// (26 distinct sets over ~20000 calls).
//
// ⚠️ DO NOT cache by depth/n_g alone (unlike the edges,
// see edge_cache): choice() (gecode_bab.hpp) skips the variables
// already fixed by CP propagation, so active_x is not a pure function
// of the depth — two nodes at the same depth can have
// different active_x. The key MUST be the exact set (see active_key
// in query_batch), not n_g/depth.
struct ActiveXInvariant {
    std::vector<int> active_x;
    Vec1d c_g;
    Vec3d A_g;          // (N_z, m, n_g)
    double c_g_sum;
    Vec3d f_A;          // (N_z, n_g, m) = A_g / b (global, jamais b_res)
    Vec3d dantzig_rank;  // (N_z, m, n_g)
    Vec2d A_mean_scen, A_std_scen;  // (n_g, m)
};

ActiveXInvariant compute_active_x_invariant(
    int m, int N, const Vec1d& c, const Vec3d& A, const Vec2d& b,
    const std::vector<int8_t>& x_mask)
{
    const int n = static_cast<int>(x_mask.size());
    const int N_z = N;
    ActiveXInvariant inv;

    for (int k = 0; k < n; ++k) if (x_mask[k] == 2) inv.active_x.push_back(k);
    const int n_g = static_cast<int>(inv.active_x.size());

    inv.c_g.resize(n_g);
    for (int kf = 0; kf < n_g; ++kf) inv.c_g[kf] = c[inv.active_x[kf]];

    inv.A_g.assign(N_z, Vec2d(m, Vec1d(n_g)));
    for (int i = 0; i < N_z; ++i)
        for (int j = 0; j < m; ++j)
            for (int kf = 0; kf < n_g; ++kf)
                inv.A_g[i][j][kf] = A[i][j][inv.active_x[kf]];

    inv.c_g_sum = 0.0; for (double v : inv.c_g) inv.c_g_sum += v;

    inv.f_A.assign(N_z, Vec2d(n_g, Vec1d(m)));
    for (int i = 0; i < N_z; ++i)
        for (int kf = 0; kf < n_g; ++kf)
            for (int j = 0; j < m; ++j)
                inv.f_A[i][kf][j] = inv.A_g[i][j][kf] / std::max(b[i][j], 1e-9);

    inv.A_mean_scen.assign(n_g, Vec1d(m, 0.0));
    inv.A_std_scen.assign(n_g, Vec1d(m, 0.0));
    for (int kf = 0; kf < n_g; ++kf)
        for (int j = 0; j < m; ++j) {
            double sum = 0.0; for (int i = 0; i < N_z; ++i) sum += inv.f_A[i][kf][j];
            double mean = sum / N_z, var = 0.0;
            for (int i = 0; i < N_z; ++i) { double d = inv.f_A[i][kf][j] - mean; var += d * d; }
            inv.A_mean_scen[kf][j] = mean; inv.A_std_scen[kf][j] = std::sqrt(var / N_z);
        }

    inv.dantzig_rank.assign(N_z, Vec2d(m, Vec1d(n_g)));
    double rank_norm = std::max(n_g - 1, 1);
    for (int i = 0; i < N_z; ++i)
        for (int j = 0; j < m; ++j) {
            std::vector<int> order(n_g); std::iota(order.begin(), order.end(), 0);
            std::vector<double> eff(n_g);
            for (int kf = 0; kf < n_g; ++kf) eff[kf] = inv.c_g[kf] / std::max(inv.A_g[i][j][kf], 1e-9);
            std::sort(order.begin(), order.end(), [&](int a, int b2) { return eff[a] > eff[b2]; });
            for (int r = 0; r < n_g; ++r) inv.dantzig_rank[i][j][order[r]] = r / rank_norm;
        }

    return inv;
}

// ── Features only (without edges) — port of build_graph_cpp minus the
// edge construction of gnn_sd_edit_native.cpp ───────────────────────────────
struct BuiltFeatures {
    std::vector<float> X_flat;   // (N_z*n_g, node_dim), row-major
    std::vector<float> ctx;      // (9,)
    Vec3d A_g; Vec2d b_res_g; Vec1d c_g;
    int n_g, N_z, N, n_fixed_z1, node_dim;
    double c_scale;
};

// inv: active_x-invariant quantities already computed (cache hit, or miss
// just filled by the caller, see Impl::active_x_cache in
// query_batch) — build_features_cpp only recomputes what depends on
// b_res/curr_cost (cap_frac, scen_*, c_scale, and the columns of X that
// depend on them).
//
// ⚠️ A batched vectorization (torch::Tensor) of cap_frac/scen_* was
// tried and then ABANDONED: measured regression (graph
// construction 2.05 s→2.63 s, +28%) — the data volume (B×N×m ~ a few
// tens of thousands of doubles) is too small to amortize the cost of
// dispatch per ATen operation (tensor allocation + ~6 separate calls),
// unlike the GNN forward where this same logic pays off (large GPU computation).
// Scalar loops below: faster for this volume, kept as
// they are.
BuiltFeatures build_features_cpp(int n, int m, int N, const ActiveXInvariant& inv, const Vec2d& b,
                                  const Vec2d& b_res,
                                  double curr_cost, int depth, double epsilon)
{
    const int n_g = static_cast<int>(inv.active_x.size());
    int N_z = N, n_fixed_z1 = 0;

    const Vec2d& b_res_z = b_res;
    const Vec2d& b_z     = b;
    const Vec1d& c_g = inv.c_g;
    const Vec3d& A_g = inv.A_g;
    const Vec3d& f_A = inv.f_A;
    const Vec3d& dantzig_rank = inv.dantzig_rank;
    const Vec2d& A_mean_scen = inv.A_mean_scen;
    const Vec2d& A_std_scen = inv.A_std_scen;

    double c_scale = std::max(curr_cost + inv.c_g_sum, 1.0);

    Vec2d cap_frac(N_z, Vec1d(m));
    for (int i = 0; i < N_z; ++i)
        for (int j = 0; j < m; ++j) cap_frac[i][j] = b_res_z[i][j] / std::max(b_z[i][j], 1e-9);

    Vec1d scen_min(N_z), scen_mean(N_z), scen_std(N_z), scen_sat(N_z);
    for (int i = 0; i < N_z; ++i) {
        double mn = cap_frac[i][0], sum = 0.0;
        for (int j = 0; j < m; ++j) { mn = std::min(mn, cap_frac[i][j]); sum += cap_frac[i][j]; }
        double mean = sum / m, var = 0.0; int sat = 0;
        for (int j = 0; j < m; ++j) {
            double d = cap_frac[i][j] - mean; var += d * d;
            if (cap_frac[i][j] < 0.1) ++sat;
        }
        scen_min[i] = mn; scen_mean[i] = mean; scen_std[i] = std::sqrt(var / m);
        scen_sat[i] = static_cast<double>(sat) / m;
    }

    int node_dim = 7 * m + 5;
    std::vector<float> X(static_cast<size_t>(N_z) * n_g * node_dim);
    double tightest = 1e300;
    for (int i = 0; i < N_z; ++i) {
        for (int kf = 0; kf < n_g; ++kf) {
            size_t row = static_cast<size_t>(i) * n_g + kf;
            float* out = &X[row * node_dim];
            int off = 0;
            double f_c = c_g[kf] / c_scale;
            out[off++] = static_cast<float>(f_c);
            for (int j = 0; j < m; ++j) out[off++] = static_cast<float>(f_A[i][kf][j]);
            for (int j = 0; j < m; ++j)
                out[off++] = static_cast<float>(std::min(A_g[i][j][kf] / std::max(b_res_z[i][j], 1e-9), 10.0));
            for (int j = 0; j < m; ++j)
                out[off++] = static_cast<float>(std::log1p(f_c / std::max(f_A[i][kf][j], 1e-9)));
            for (int j = 0; j < m; ++j) out[off++] = static_cast<float>(dantzig_rank[i][j][kf]);
            for (int j = 0; j < m; ++j) out[off++] = static_cast<float>(cap_frac[i][j]);
            out[off++] = static_cast<float>(scen_min[i]);
            out[off++] = static_cast<float>(scen_mean[i]);
            for (int j = 0; j < m; ++j) out[off++] = static_cast<float>(A_mean_scen[kf][j]);
            for (int j = 0; j < m; ++j) out[off++] = static_cast<float>(A_std_scen[kf][j]);
            out[off++] = static_cast<float>(scen_std[i]);
            out[off++] = static_cast<float>(scen_sat[i]);
        }
        for (int j = 0; j < m; ++j) tightest = std::min(tightest, cap_frac[i][j]);
    }

    double depth_norm = static_cast<double>(depth) / std::max(n, 1);
    double frac_fixed = 1.0 - static_cast<double>(n_g) / n;
    std::vector<float> ctx = {
        static_cast<float>(depth_norm), static_cast<float>(frac_fixed), static_cast<float>(tightest),
        static_cast<float>(curr_cost / c_scale), static_cast<float>(epsilon),
        static_cast<float>(static_cast<double>(n_fixed_z1) / N),
        static_cast<float>(std::log(n_g)), static_cast<float>(std::log(N_z)),
        static_cast<float>(static_cast<double>(N_z) / n_g)
    };

    BuiltFeatures f;
    f.X_flat = std::move(X);
    f.ctx = std::move(ctx);
    f.A_g = A_g; f.b_res_g = b_res_z; f.c_g = c_g;
    f.n_g = n_g; f.N_z = N_z; f.N = N; f.n_fixed_z1 = n_fixed_z1; f.node_dim = node_dim;
    f.c_scale = c_scale;
    return f;
}

// ── sd_edit edges (item_varies clique + scenario_varies star) — port of
// gnn_sd_edit_native.cpp, only depends on (n_g, N_z). Called ONLY
// ONCE per query_batch() call (first gain, even without counting
// the GPU amortization of the forward). ──────────────────────────────────────
void build_edges_sd_edit_cpp(int n_g, int N_z, torch::Tensor& edge_index, torch::Tensor& edge_weight)
{
    std::vector<int64_t> src, dst; std::vector<float> ew;
    src.reserve(static_cast<size_t>(N_z) * n_g * (n_g - 1) + 2 * static_cast<size_t>(n_g) * std::max(N_z - 1, 0));
    dst.reserve(src.capacity()); ew.reserve(src.capacity());
    for (int i = 0; i < N_z; ++i)
        for (int k1 = 0; k1 < n_g; ++k1)
            for (int k2 = k1 + 1; k2 < n_g; ++k2) {
                int64_t a = static_cast<int64_t>(i) * n_g + k1, b2 = static_cast<int64_t>(i) * n_g + k2;
                src.push_back(a); dst.push_back(b2); ew.push_back(1.0f / n_g);
                src.push_back(b2); dst.push_back(a); ew.push_back(1.0f / n_g);
            }
    for (int kf = 0; kf < n_g; ++kf) {
        int64_t anchor = static_cast<int64_t>(0) * n_g + kf;
        for (int i2 = 1; i2 < N_z; ++i2) {
            int64_t spoke = static_cast<int64_t>(i2) * n_g + kf;
            src.push_back(anchor); dst.push_back(spoke); ew.push_back(1.0f);
            src.push_back(spoke); dst.push_back(anchor); ew.push_back(1.0f);
        }
    }
    edge_index = torch::stack({
        torch::from_blob(src.data(), {(int64_t)src.size()}, torch::kInt64).clone(),
        torch::from_blob(dst.data(), {(int64_t)dst.size()}, torch::kInt64).clone()});
    edge_weight = torch::from_blob(ew.data(), {(int64_t)ew.size()}, torch::kFloat32).clone();
}

// ── lagrangian_sld (WORD-FOR-WORD port of gnn_sd_edit_native.cpp) — topology
// agnostic, only reads A_g/b_res_g/c_g/lam. Duplicated (not shared) —
// same duplication choice as the other variants in this folder. ────────────
double lagrangian_sld_cpp(const torch::Tensor& lam, const Vec3d& A_g, const Vec2d& b_res_g,
                           const Vec1d& c_g, int N_z, int n_g, int N, int n_fixed_z1, double epsilon,
                           bool use_surrogate_zeta)
{
    int m = static_cast<int>(A_g[0].size());
    auto lam_2d = lam.view({N_z, n_g}).to(torch::kFloat64).contiguous();
    auto lam_acc = lam_2d.accessor<double, 2>();
    double p_unif = 1.0 / N;

    Vec1d Lambda_sum(n_g, 0.0);
    for (int i = 0; i < N_z; ++i) for (int k = 0; k < n_g; ++k) Lambda_sum[k] += lam_acc[i][k];

    Vec2d cost(N_z, Vec1d(n_g));
    for (int i = 0; i < N_z; ++i)
        for (int k = 0; k < n_g; ++k)
            cost[i][k] = c_g[k] + lam_acc[i][k] / p_unif - Lambda_sum[k];

    std::vector<double> cost_flat(static_cast<size_t>(N_z) * n_g);
    std::vector<double> A_flat(static_cast<size_t>(N_z) * m * n_g);
    std::vector<double> b_flat(static_cast<size_t>(N_z) * m);
    for (int i = 0; i < N_z; ++i) {
        for (int k = 0; k < n_g; ++k) cost_flat[i * n_g + k] = cost[i][k];
        for (int j = 0; j < m; ++j) {
            b_flat[i * m + j] = b_res_g[i][j];
            for (int k = 0; k < n_g; ++k) A_flat[(size_t)i * m * n_g + j * n_g + k] = A_g[i][j][k];
        }
    }
    std::vector<double> x_zeta(static_cast<size_t>(N_z) * n_g, 0.0);
    if (use_surrogate_zeta)
        solve_zeta_batch_surrogate(N_z, m, n_g, cost_flat.data(), A_flat.data(), b_flat.data(), x_zeta.data());
    else
        solve_zeta_batch(N_z, m, n_g, cost_flat.data(), A_flat.data(), b_flat.data(), x_zeta.data());

    Vec1d theta(N_z), zeta(N_z), Delta(N_z);
    for (int i = 0; i < N_z; ++i) {
        double th = 0.0, ze = 0.0;
        for (int k = 0; k < n_g; ++k) {
            if (cost[i][k] > 0) th += cost[i][k];
            ze += cost[i][k] * x_zeta[i * n_g + k];
        }
        theta[i] = th; zeta[i] = ze;
        Delta[i] = std::max(0.0, th - ze);
    }

    double required_prob = std::max(0.0, (1.0 - epsilon) - n_fixed_z1 * p_unif);
    std::vector<int> order(N_z); std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b2) { return Delta[a] < Delta[b2]; });

    Vec1d y_star(N_z, 0.0);
    double cumprob = 0.0;
    for (int idx : order) {
        if (required_prob <= 0.0) break;
        y_star[idx] = 1.0;
        cumprob += p_unif;
        if (cumprob >= required_prob - 1e-9) break;
    }

    double L1_theta = 0.0, val_lam = 0.0;
    for (int i = 0; i < N_z; ++i) {
        L1_theta += p_unif * theta[i];
        val_lam  += p_unif * y_star[i] * (theta[i] - zeta[i]);
    }
    return L1_theta - val_lam;
}

} // namespace

// ── Impl ──────────────────────────────────────────────────────────────────────
struct GNNSdEditNativeBatched::Impl {
    int n, m, N;
    double epsilon;
    Vec1d c; Vec3d A; Vec2d b;
    bool use_surrogate_zeta = false;
    // zero_lambda (GNN_ZERO_LAMBDA=1, read once in the constructor): ABLATION -- the GNN forward is skipped and L(λ) is
    // evaluated at λ = 0 by EXACTLY the same lagrangian_sld_cpp (same ζ, same OpenMP parallelism), in the SAME
    // batched engine (same DFS, same bucketing): only the value of λ differs from the gnn_batched campaign.
    bool zero_lambda = false;
    torch::Device device{torch::kCPU};
    torch::jit::script::Module module;

    // Edge cache per n_g: build_edges_sd_edit_cpp only depends on
    // (n_g, N_z) in local indices (never on the identity of the items), and N_z
    // == N is constant for the lifetime of the object (see build_features_cpp,
    // N_z = N always) — hence no correctness risk, unlike the
    // feature cache (see active_set_counts below).
    std::unordered_map<int, std::pair<torch::Tensor, torch::Tensor>> edge_cache;

    // Instrumentation (measures how many times the same set of free items
    // (active_x) recurs across the tree) — motivated the cache below.
    // Kept for continuous visibility.
    std::unordered_map<std::string, int64_t> active_set_counts;
    int64_t active_set_total_calls = 0;

    // ACTUAL cache of the active_x-invariant quantities (see ActiveXInvariant) —
    // key = same active_key as active_set_counts (the EXACT set of the
    // free items, not n_g/depth: see the doc of ActiveXInvariant, choice()
    // skipping variables already fixed by CP propagation,
    // gecode_bab.hpp — so active_x is not a pure function of the
    // depth, unlike the edges/edge_cache above).
    std::unordered_map<std::string, ActiveXInvariant> active_x_cache;
    int64_t active_x_cache_hits = 0, active_x_cache_misses = 0;
};

GNNSdEditNativeBatched::GNNSdEditNativeBatched(
    const std::string& checkpoint_path, const std::string& device,
    int n, int m, int N, double epsilon,
    const Vec1d& c, const Vec1d& p, const Vec3d& A, const Vec2d& b,
    bool use_surrogate_zeta)
    : impl_(std::make_unique<Impl>())
{
    const double p_unif = 1.0 / static_cast<double>(N);
    for (double pi : p)
        if (std::abs(pi - p_unif) > 1e-9)
            throw std::invalid_argument(
                "GNNSdEditNativeBatched : p non-uniforme — lagrangian_sld suppose des "
                "scénarios équiprobables (p_i = 1/N)");

    if (device == "cuda") {
        if (!torch::cuda::is_available())
            throw std::invalid_argument("GNNSdEditNativeBatched: device=cuda demandé mais CUDA indisponible");
        impl_->device = torch::Device(torch::kCUDA);
    } else if (device == "cpu") {
        impl_->device = torch::Device(torch::kCPU);
    } else {
        throw std::invalid_argument("GNNSdEditNativeBatched: device inconnu (\"" + device + "\"), attendu cpu|cuda");
    }

    impl_->n = n; impl_->m = m; impl_->N = N; impl_->epsilon = epsilon;
    impl_->c = c; impl_->A = A; impl_->b = b;
    impl_->use_surrogate_zeta = use_surrogate_zeta;
    if (const char* e = std::getenv("GNN_ZERO_LAMBDA")) impl_->zero_lambda = (std::atoi(e) == 1);
    if (impl_->zero_lambda) std::cerr << "# GNN_ZERO_LAMBDA=1 : ablation lambda=0 (forward GNN saute)\n";

    std::string scripted_path = ensure_scripted_batched_export(checkpoint_path, "python3");
    impl_->module = torch::jit::load(scripted_path, impl_->device);
    impl_->module.eval();

    // freeze + optimize_for_inference: internalizes the attributes (weights)
    // as constants and applies the standard TorchScript fusions/simplifications
    // (removes dead training work, fuses
    // some op chains) — no external export/compilation, hence none
    // of the pitfalls met with AOTInductor (GRUCell/CUDA, dynamic shapes).
    // Risk: purely an optimization of the already loaded graph, but it can
    // slightly reorder floating-point additions — to be validated (nodes/
    // objective) like the other changes in this file.
    impl_->module = torch::jit::freeze(impl_->module);
    impl_->module = torch::jit::optimize_for_inference(impl_->module);
}

GNNSdEditNativeBatched::~GNNSdEditNativeBatched()
{
    if (impl_ && impl_->active_set_total_calls > 0) {
        const int64_t total    = impl_->active_set_total_calls;
        const int64_t distinct = static_cast<int64_t>(impl_->active_set_counts.size());
        int64_t max_reuse = 0;
        for (const auto& kv : impl_->active_set_counts) max_reuse = std::max(max_reuse, kv.second);
        std::fprintf(stderr,
            "[gnn_sd_edit_native_batched] active_x recurrence : %lld appels, %lld ensembles "
            "distincts (%.1f%% seraient des hits si cache-par-active_x), max reuse=%lld\n",
            static_cast<long long>(total), static_cast<long long>(distinct),
            100.0 * (1.0 - static_cast<double>(distinct) / static_cast<double>(total)),
            static_cast<long long>(max_reuse));
        const int64_t cache_total = impl_->active_x_cache_hits + impl_->active_x_cache_misses;
        std::fprintf(stderr,
            "[gnn_sd_edit_native_batched] active_x_cache : %lld hits / %lld misses (%.1f%% hit rate)\n",
            static_cast<long long>(impl_->active_x_cache_hits),
            static_cast<long long>(impl_->active_x_cache_misses),
            cache_total > 0 ? 100.0 * impl_->active_x_cache_hits / cache_total : 0.0);
    }
}

void GNNSdEditNativeBatched::query_batch(
    const std::vector<std::vector<int8_t>>& x_masks, const std::vector<double>& curr_costs,
    const std::vector<Vec2d>& b_res_list, int depth, std::vector<double>& ub_relative_out,
    GNNBatchCallTiming& timing)
{
    using Clock = std::chrono::steady_clock;
    const int B = static_cast<int>(x_masks.size());
    if (B == 0) { ub_relative_out.clear(); return; }
    if (static_cast<int>(curr_costs.size()) != B)
        throw std::invalid_argument("GNNSdEditNativeBatched::query_batch : x_masks/curr_costs de tailles différentes");
    if (static_cast<int>(b_res_list.size()) != B)
        throw std::invalid_argument("GNNSdEditNativeBatched::query_batch : x_masks/b_res_list de tailles différentes");

    auto t0 = Clock::now();

    std::vector<BuiltFeatures> feats;
    feats.reserve(B);
    for (int bIdx = 0; bIdx < B; ++bIdx) {
        // b_res_list[bIdx] is already up to date (maintained incrementally by
        // the caller, see MKPSpaceGNNBatched::b_res / the doc of
        // GNNBoundBackendBatch::query_batch) — NO LONGER rebuilt here
        // from x_mask.
        const Vec2d& b_res = b_res_list[bIdx];

        // Key = EXACT set of the free items (mask==2), independent of
        // their fixed value — see the doc of Impl::active_x_cache (why NOT
        // n_g/depth alone). Same key for the instrumentation and the actual cache.
        std::string active_key;
        active_key.reserve(static_cast<size_t>(impl_->n) * 3);
        for (int k = 0; k < impl_->n; ++k)
            if (x_masks[bIdx][k] == 2) { active_key += std::to_string(k); active_key += ','; }
        ++impl_->active_set_counts[active_key];
        ++impl_->active_set_total_calls;

        auto inv_it = impl_->active_x_cache.find(active_key);
        if (inv_it == impl_->active_x_cache.end()) {
            ++impl_->active_x_cache_misses;
            inv_it = impl_->active_x_cache.emplace(
                active_key, compute_active_x_invariant(impl_->m, impl_->N, impl_->c, impl_->A, impl_->b,
                                                        x_masks[bIdx])).first;
        } else {
            ++impl_->active_x_cache_hits;
        }

        feats.push_back(build_features_cpp(impl_->n, impl_->m, impl_->N, inv_it->second, impl_->b,
                                            b_res, curr_costs[bIdx], depth, impl_->epsilon));
    }

    const int n_g = feats[0].n_g;
    const int N_z = feats[0].N_z;
    for (int bIdx = 1; bIdx < B; ++bIdx)
        if (feats[bIdx].n_g != n_g)
            throw std::invalid_argument(
                "GNNSdEditNativeBatched::query_batch : tous les masques du batch doivent "
                "partager le même n_g (violé au membre " + std::to_string(bIdx) +
                ") — contrat imposé par le bucketing par n_g (Étape 1)");

    const int node_dim = feats[0].node_dim;
    const int64_t V = static_cast<int64_t>(N_z) * n_g;

    if (impl_->zero_lambda) {   // λ = 0 ablation: no graph nor forward, same evaluation of L(λ)
        auto t1z = Clock::now();
        const torch::Tensor lam0 = torch::zeros({V}, torch::kFloat64);
        ub_relative_out.assign(B, 0.0);
        for (int bIdx = 0; bIdx < B; ++bIdx)
            ub_relative_out[bIdx] = lagrangian_sld_cpp(lam0, feats[bIdx].A_g, feats[bIdx].b_res_g, feats[bIdx].c_g, N_z, n_g,
                                                       feats[bIdx].N, feats[bIdx].n_fixed_z1, impl_->epsilon,
                                                       impl_->use_surrogate_zeta);
        auto t3z = Clock::now();
        timing.t_graph_build_s   = std::chrono::duration<double>(t1z - t0).count();   // construction of the subproblems
        timing.t_forward_s       = 0.0;
        timing.t_bound_compute_s = std::chrono::duration<double>(t3z - t1z).count();
        return;
    }

    // Edges built ONLY ONCE per distinct n_g (cached across
    // query_batch calls, not only within a single call) — no correctness
    // risk: build_edges_sd_edit_cpp only depends on (n_g, N_z) in
    // local indices, never on the identity of the items (see the doc of Impl::edge_cache).
    torch::Tensor edge_index_1, edge_weight_1;
    auto edge_it = impl_->edge_cache.find(n_g);
    if (edge_it != impl_->edge_cache.end()) {
        edge_index_1  = edge_it->second.first;
        edge_weight_1 = edge_it->second.second;
    } else {
        build_edges_sd_edit_cpp(n_g, N_z, edge_index_1, edge_weight_1);
        impl_->edge_cache.emplace(n_g, std::make_pair(edge_index_1, edge_weight_1));
    }
    const int64_t E = edge_index_1.size(1);

    torch::Tensor offsets = torch::arange(B, torch::kInt64) * V;
    torch::Tensor ei_rep = edge_index_1.unsqueeze(0).expand({B, 2, E}) + offsets.view({B, 1, 1});
    torch::Tensor edge_index_B = ei_rep.permute({1, 0, 2}).reshape({2, B * E}).contiguous();
    torch::Tensor edge_weight_B = edge_weight_1.unsqueeze(0).expand({B, E}).reshape({B * E}).contiguous();

    torch::Tensor X = torch::empty({static_cast<int64_t>(B) * V, node_dim}, torch::kFloat32);
    torch::Tensor ctx = torch::empty({B, 9}, torch::kFloat32);
    auto X_acc = X.accessor<float, 2>();
    auto ctx_acc = ctx.accessor<float, 2>();
    for (int bIdx = 0; bIdx < B; ++bIdx) {
        std::memcpy(X.data_ptr<float>() + static_cast<int64_t>(bIdx) * V * node_dim,
                    feats[bIdx].X_flat.data(), sizeof(float) * V * node_dim);
        for (int c9 = 0; c9 < 9; ++c9) ctx_acc[bIdx][c9] = feats[bIdx].ctx[c9];
    }
    (void)X_acc;

    auto t1 = Clock::now();

    torch::NoGradGuard no_grad;
    torch::Tensor X_dev = X, ei_dev = edge_index_B, ew_dev = edge_weight_B, ctx_dev = ctx;
    if (impl_->device.is_cuda()) {
        X_dev = X_dev.to(impl_->device);
        ei_dev = ei_dev.to(impl_->device);
        ew_dev = ew_dev.to(impl_->device);
        ctx_dev = ctx_dev.to(impl_->device);
    }

    std::vector<torch::jit::IValue> inputs = {X_dev, ei_dev, ew_dev, ctx_dev,
                                               static_cast<int64_t>(n_g), static_cast<int64_t>(B)};
    torch::Tensor h_out = impl_->module.forward(inputs).toTensor();
    if (impl_->device.is_cuda()) h_out = h_out.to(torch::kCPU);
    auto t2 = Clock::now();

    ub_relative_out.assign(B, 0.0);
    torch::Tensor h_out_2d = h_out.view({B, V});
    for (int bIdx = 0; bIdx < B; ++bIdx) {
        torch::Tensor lam_b = h_out_2d[bIdx] * feats[bIdx].c_scale / static_cast<double>(feats[bIdx].N);
        ub_relative_out[bIdx] = lagrangian_sld_cpp(lam_b, feats[bIdx].A_g, feats[bIdx].b_res_g,
                                                     feats[bIdx].c_g, N_z, n_g, feats[bIdx].N,
                                                     feats[bIdx].n_fixed_z1, impl_->epsilon,
                                                     impl_->use_surrogate_zeta);
    }
    auto t3 = Clock::now();

    timing.t_graph_build_s   = std::chrono::duration<double>(t1 - t0).count();
    timing.t_forward_s       = std::chrono::duration<double>(t2 - t1).count();
    timing.t_bound_compute_s = std::chrono::duration<double>(t3 - t2).count();
}
