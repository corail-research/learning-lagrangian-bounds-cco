/*
 * main_root_compare_ccpo.cpp — CCPO: one-shot GNN vs subgradient AT THE ROOT (t* protocol, mirror of
 * test_paper/mkp/gnn_vs_subgrad on the MKP side), in TWO phases so that a GPU is only reserved for the forward:
 *
 * On the residual subproblem of the root (after the CP propagation of the root, no variable branched on):
 *   "gnn" phase (GPU node): λ_GNN = backend.query_batch (C++ graph + TorchScript forward) -- EXACTLY the path of a
 *       node of the batched driver (gecode_bab_ccpo_gnn_batched.cpp::flush_bucket), batch of size 1 -- followed by L(λ_GNN) through
 *       evaluate_ccpo_lagrangian_omp. One warm-up call (TorchScript JIT, CUDA allocations) then `reps` timed
 *       calls -> medians. λ_GNN is written to <lambda_out> (text, %.17g) for the next phase.
 *   "subgrad" phase (CPU node): rereads λ_GNN, RE-EVALUATES L(λ_GNN) on this node (`reps` timed calls -> median: the
 *       evaluation cost of one GNN call measured on the SAME CPU as the subgradient; the bound must coincide with that of the
 *       gnn phase), then subgradient: replica of solve_ccpo_sld (ccpo_sld.hpp: cold start λ=0, step 1/sqrt(t+1),
 *       best iterate, theta_solve probing, inheritance of infeasibility according to CCPO_ZETA_INHERIT), timed per
 *       iteration and stopped as soon as best_L(t) <= L(λ_GNN). t* and its time are MEASURED (not extrapolated). The production
 *       stopping criterion rel_tol/tol_window is NOT applied (it would censor t* through slow convergence):
 *       the iteration at which it would have triggered is reported (conv_iter, -1 otherwise). Censoring: T_max or time_lim.
 * The bounds are reported on the scale of the objective (cost_fixed + L).
 *
 * Usage:
 *   bab_ccpo_rootcmp gnn     <episode> <scripted.pt> <cpu|cuda> <omp_threads> <torch_threads> <lambda_out> [reps=5]
 *     stdout: n,N,n_free,gnn_bound,gnn_time_s,gnn_graph_s,gnn_forward_s,gnn_eval_s
 *   bab_ccpo_rootcmp subgrad <episode> <lambda_in> <omp_threads> [T_max=1000] [time_lim_s=3600] [reps=5]
 *     stdout: n,N,n_free,gnn_bound,gnn_eval_cpu_s,subgrad_first,subgrad_best,t_star,t_star_time_s,iters_run,
 *              subgrad_time_s,stop_reason,conv_iter,last_impr_iter,last_impr_time_s
 *     (last_impr_iter: last iteration where the best bound strictly decreased -- if t* is censored, tells whether the
 *      subgradient had been stagnating for a long time or was still progressing at the cutoff)
 *     stderr: trace "SUBGRAD_TRACE,<t>,<best_bound>,<elapsed_s>"
 * Settings of zeta_solve (SCIP hybrid, inheritance): CCPO_ZETA_* variables, as for bab_ccpo.
 */

#include "gecode_bab_ccpo.hpp"
#include "gnn_ccpo_native_batched.hpp"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

#ifdef CCPO_WITH_SCIP
void ccpo_scip_install_hook();   // scip_zeta.cpp
#endif

namespace {

struct Inst {
    int n, N, k, Q, L, U, eps_num, eps_den;
    long long B;
    std::vector<int> c_int;
    std::vector<std::vector<SigmaTriplet>> sigma;
};

// Same reader as main_gecode_ccpo.cpp::load_ccpo_episode (generators/ccpo format).
Inst load_episode(const std::string& dir) {
    Inst in;
    std::ifstream f(dir + "/instance.txt");
    if (!f) throw std::runtime_error("impossible d'ouvrir " + dir + "/instance.txt");
    f >> in.n >> in.N >> in.k >> in.Q >> in.L >> in.U >> in.eps_num >> in.eps_den >> in.B;
    in.c_int.resize(in.n);
    for (int i = 0; i < in.n; ++i) f >> in.c_int[i];
    if (!f) throw std::runtime_error(dir + "/instance.txt : format invalide");
    std::ifstream g(dir + "/scenarios.txt");
    if (!g) throw std::runtime_error("impossible d'ouvrir " + dir + "/scenarios.txt");
    const int nt = in.n * (in.n + 1) / 2;
    in.sigma.assign(in.N, {});
    for (int j = 0; j < in.N; ++j) {
        int id; long long psi;
        g >> id;
        if (!g || id != j + 1) throw std::runtime_error(dir + "/scenarios.txt : bloc " + std::to_string(j + 1) + " attendu");
        for (int i = 0; i < in.n; ++i) g >> psi;
        in.sigma[j].reserve(nt);
        for (int t = 0; t < nt; ++t) { int r, c, v; g >> r >> c >> v; in.sigma[j].push_back({r - 1, c - 1, v}); }
    }
    if (!g) throw std::runtime_error(dir + "/scenarios.txt : format invalide");
    return in;
}

// Same scales as gecode_bab_ccpo_gnn_batched.cpp::compute_scales (= train_ccpo_gnn.py::instance_scales).
void compute_scales(const CCPOSharedData& d, double& c_scale, double& sigma_scale) {
    int cmax = 0;
    for (int v : d.c_int) cmax = std::max(cmax, std::abs(v));
    c_scale = std::max(static_cast<double>(cmax), 1.0);
    double acc = 0.0; int n_el = 0;
    for (int j = 0; j < d.N; ++j) {
        if (d.infeasible_scenario[j]) continue;
        double s = 0.0;
        for (int i = 0; i < d.n; ++i) s += d.sigma_dense[j][i][i];
        acc += s / d.n; ++n_el;
    }
    sigma_scale = (n_el == 0) ? 1.0 : std::max(acc / n_el, 1e-6);
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t m = v.size();
    return m % 2 ? v[m / 2] : 0.5 * (v[m / 2 - 1] + v[m / 2]);
}

using Clock = std::chrono::steady_clock;
double secs(Clock::time_point a) { return std::chrono::duration<double>(Clock::now() - a).count(); }

// Root: instance, shared data, residual subproblem after CP propagation, cost order.
struct Root {
    Inst in;
    int min_feas = 0;
    std::unique_ptr<CCPOSharedData> shared;
    CCPOSpaceSLD* space = nullptr;
    CCPOQuery qy;
    std::vector<int> order;
    ~Root() { delete space; }

    LagrangianEval eval(const std::vector<std::vector<double>>& lambda, const std::vector<bool>& infeas, int omp) const {
        omp_set_num_threads(omp);   // see the torch/libgomp pitfall documented in the batched driver
        return evaluate_ccpo_lagrangian_omp(qy.res.n_free, in.N, qy.res.k_res, qy.res.Q_res, in.L, in.U, qy.res.cost_free,
                                            qy.res.Sigma_free, qy.b_res, min_feas, infeas, lambda, order, qy.res.R_ext);
    }
};

// Returns 0 if the root is usable, otherwise an error code (message on stderr).
int build_root(const std::string& dir, Root& r) {
    r.in = load_episode(dir);
    const long long num = static_cast<long long>(r.in.eps_den - r.in.eps_num) * r.in.N;
    r.min_feas = static_cast<int>((num + r.in.eps_den - 1) / r.in.eps_den);   // ⌈(1-ε)N⌉, cf. saa_threshold
    r.shared = std::make_unique<CCPOSharedData>(r.in.n, r.in.N, r.in.k, r.in.Q, r.in.L, r.in.U, r.in.B, r.min_feas,
                                                r.in.c_int, r.in.sigma);
    r.shared->bound_mode = BoundMode::GNN_BATCHED;
    r.space = new CCPOSpaceSLD(r.shared.get());
    if (r.space->status() != SS_BRANCH) { std::cerr << "racine non branchante (résolue ou infaisable par CP)\n"; return 2; }
    if (!r.space->build_residual(r.qy.res)) { std::cerr << "racine sans variable libre\n"; return 2; }
    r.qy.b_res = r.space->b_res;
    r.qy.depth = 0;
    r.qy.frac_fixed_active = static_cast<double>(r.space->fixed_count_active_running) / r.in.n;
    r.qy.cost_fixed = r.space->fp_running;
    const int nf = r.qy.res.n_free;
    r.order.resize(nf);
    std::iota(r.order.begin(), r.order.end(), 0);
    std::sort(r.order.begin(), r.order.end(), [&](int a, int b) { return r.qy.res.cost_free[a] > r.qy.res.cost_free[b]; });
    return 0;
}

int phase_gnn(int argc, char** argv) {
    if (argc < 8) { std::cerr << "Usage: bab_ccpo_rootcmp gnn <épisode> <scripted.pt> <cpu|cuda> <omp> <torch_threads> <lambda_out> [reps=5]\n"; return 1; }
    const std::string dir = argv[2], scripted = argv[3], device = argv[4], lambda_out = argv[7];
    const int omp = std::atoi(argv[5]), torch_threads = std::atoi(argv[6]);
    const int reps = argc > 8 ? std::max(1, std::atoi(argv[8])) : 5;
    Root r;
    if (int rc = build_root(dir, r)) return rc;
    const int N = r.in.N, nf = r.qy.res.n_free;

    CCPOInstanceCtx ctx;
    ctx.n = r.in.n; ctx.N = N; ctx.L = r.in.L; ctx.U = r.in.U; ctx.k = r.in.k; ctx.Q = r.in.Q; ctx.min_feas = r.min_feas;
    compute_scales(*r.shared, ctx.c_scale, ctx.sigma_scale);
    ctx.epsilon = 1.0 - static_cast<double>(r.min_feas) / N;
    ctx.B = static_cast<double>(r.in.B);
    ctx.infeasible = &r.shared->infeasible_scenario;

    CCPOGNNNativeBatched backend(scripted, torch_threads, device);
    const std::vector<const CCPOQuery*> batch{&r.qy};
    std::vector<std::vector<double>> lambda_gnn;
    double gnn_bound = NAN;
    std::vector<double> t_tot, t_graph, t_fwd, t_eval;
    for (int k = 0; k <= reps; ++k) {
        const double g0 = backend.t_graph_s, f0 = backend.t_forward_s, p0 = backend.t_post_s;
        std::vector<std::vector<std::vector<double>>> lambdas;
        const auto a0 = Clock::now();
        backend.query_batch(ctx, batch, lambdas);
        const auto e0 = Clock::now();
        LagrangianEval ev = r.eval(lambdas[0], r.shared->infeasible_scenario, omp);
        const double te = secs(e0), tt = secs(a0);
        if (!ev.feasible) { std::cerr << "racine prouvée infaisable par L(λ)\n"; return 2; }
        gnn_bound = r.qy.cost_fixed + ev.L;
        lambda_gnn = std::move(lambdas[0]);
        if (k == 0) continue;   // warm-up excluded
        t_tot.push_back(tt); t_eval.push_back(te);
        t_graph.push_back(backend.t_graph_s - g0 + backend.t_post_s - p0); t_fwd.push_back(backend.t_forward_s - f0);
    }

    FILE* f = std::fopen(lambda_out.c_str(), "w");
    if (!f) { std::cerr << "impossible d'écrire " << lambda_out << "\n"; return 1; }
    std::fprintf(f, "%d %d %.17g\n", N, nf, gnn_bound);   // header: N n_free bound (checked in the subgrad phase)
    for (int j = 0; j < N; ++j) {
        for (int i = 0; i < nf; ++i) std::fprintf(f, i ? " %.17g" : "%.17g", lambda_gnn[j][i]);
        std::fputc('\n', f);
    }
    std::fclose(f);
    std::printf("%d,%d,%d,%.17g,%.6g,%.6g,%.6g,%.6g\n", r.in.n, N, nf, gnn_bound,
                median(t_tot), median(t_graph), median(t_fwd), median(t_eval));
    return 0;
}

int phase_subgrad(int argc, char** argv) {
    if (argc < 5) { std::cerr << "Usage: bab_ccpo_rootcmp subgrad <épisode> <lambda_in> <omp> [T_max=1000] [time_lim_s=3600] [reps=5]\n"; return 1; }
    const std::string dir = argv[2], lambda_in = argv[3];
    const int omp = std::atoi(argv[4]);
    const int T_max = argc > 5 ? std::atoi(argv[5]) : 1000;
    const double time_lim = argc > 6 ? std::atof(argv[6]) : 3600.0;
    const int reps = argc > 7 ? std::max(1, std::atoi(argv[7])) : 5;
    Root r;
    if (int rc = build_root(dir, r)) return rc;
    const int N = r.in.N, nf = r.qy.res.n_free;

    // λ_GNN of the gnn phase + consistency check (same root, same bound once re-evaluated here)
    std::ifstream f(lambda_in);
    int fN = -1, fnf = -1; double gnn_bound_file = NAN;
    f >> fN >> fnf >> gnn_bound_file;
    if (!f || fN != N || fnf != nf) { std::cerr << lambda_in << " : en-tête incohérent (N, n_free) attendu " << N << " " << nf << "\n"; return 1; }
    std::vector<std::vector<double>> lambda_gnn(N, std::vector<double>(nf));
    for (auto& row : lambda_gnn) for (double& v : row) f >> v;
    if (!f) { std::cerr << lambda_in << " : λ tronqué\n"; return 1; }

    double gnn_bound = NAN;
    std::vector<double> t_eval;
    for (int k = 0; k <= reps; ++k) {
        const auto e0 = Clock::now();
        LagrangianEval ev = r.eval(lambda_gnn, r.shared->infeasible_scenario, omp);
        const double te = secs(e0);
        if (!ev.feasible) { std::cerr << "racine prouvée infaisable par L(λ)\n"; return 2; }
        gnn_bound = r.qy.cost_fixed + ev.L;
        if (k > 0) t_eval.push_back(te);   // the 1st call (cold caches) is excluded, like the warm-up of the gnn phase
    }
    if (std::abs(gnn_bound - gnn_bound_file) > 1e-6 * std::max(1.0, std::abs(gnn_bound_file)))
        std::cerr << "# ATTENTION : L(λ_GNN) ré-évaluée = " << gnn_bound << " != phase gnn " << gnn_bound_file << "\n";

    std::string stop = "t_max";
    int t_star = -1, iters = 0, conv_iter = -1, last_impr = 0;
    double t_star_time = NAN, sub_first = NAN, best_L = INFINITY, last_impr_time = NAN;
    const auto s0 = Clock::now();
    {
        ThetaResult probe = theta_solve(nf, r.qy.res.Q_res, r.qy.res.k_res, r.in.L, r.in.U, r.qy.res.cost_free);
        if (!probe.feasible) { std::cerr << "racine structurellement infaisable\n"; return 2; }
    }
    std::vector<std::vector<double>> lambda(N, std::vector<double>(nf, 0.0));
    std::vector<bool> infeas_local = r.shared->infeasible_scenario;
    const bool inherit = ccpo_zeta_config().inherit_infeas != 0;
    std::vector<double> hist;
    for (int it = 0; it < T_max; ++it) {
        if (time_lim > 0 && secs(s0) >= time_lim) { stop = "time_limit"; break; }
        LagrangianEval ev = r.eval(lambda, infeas_local, omp);
        iters = it + 1;
        if (!ev.feasible) { stop = "infeasible"; break; }
        if (inherit)
            for (int j = 0; j < N && j < static_cast<int>(ev.infeasible_found.size()); ++j)
                if (ev.infeasible_found[j]) infeas_local[j] = true;
        const double el = secs(s0);
        if (ev.L < best_L) { best_L = ev.L; last_impr = iters; last_impr_time = el; }   // last STRICT improvement of the best bound
        const double best_bound = r.qy.cost_fixed + best_L;
        if (it == 0) sub_first = r.qy.cost_fixed + ev.L;
        std::fprintf(stderr, "SUBGRAD_TRACE,%d,%.6f,%.6f\n", iters, best_bound, el);
        if (best_bound <= gnn_bound + 1e-9) { t_star = iters; t_star_time = el; stop = "reached"; break; }
        // Production rel_tol criterion (sliding window on best_L): RECORDED but not applied (conv_iter).
        hist.push_back(best_L);
        if (conv_iter < 0 && static_cast<int>(hist.size()) > r.shared->tol_window) {
            const double old = hist[hist.size() - 1 - r.shared->tol_window];
            if (std::abs(old - best_L) / std::max(1.0, std::abs(old)) < r.shared->rel_tol) conv_iter = iters;
        }
        const double step = 1.0 / std::sqrt(static_cast<double>(it + 1));
        for (int j = 0; j < N; ++j)
            for (int i = 0; i < nf; ++i) lambda[j][i] -= step * ev.subgrad[j][i];
    }
    const double sub_time = secs(s0);
    std::printf("%d,%d,%d,%.17g,%.6g,%.6f,%.6f,%d,%.6g,%d,%.6g,%s,%d,%d,%.6g\n",
                r.in.n, N, nf, gnn_bound, median(t_eval), sub_first, r.qy.cost_fixed + best_L, t_star, t_star_time,
                iters, sub_time, stop.c_str(), conv_iter, last_impr, last_impr_time);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
#ifdef CCPO_WITH_SCIP
    ccpo_scip_install_hook();
#endif
    const std::string phase = argc > 1 ? argv[1] : "";
    if (phase != "gnn" && phase != "subgrad") {
        std::cerr << "Usage: bab_ccpo_rootcmp gnn|subgrad ... (cf. en-tête de main_root_compare_ccpo.cpp)\n";
        return 1;
    }
    std::cerr << "# phase=" << phase << " zeta_cfg warm=" << ccpo_zeta_config().warm_mode << " branch=" << ccpo_zeta_config().branching
              << " inherit=" << ccpo_zeta_config().inherit_infeas << " scip=" << ccpo_zeta_config().scip_mode
              << " scip_nodes=" << ccpo_zeta_config().scip_nodes << " scip_nf0=" << ccpo_zeta_config().scip_nf0
              << " scip_hook=" << (ccpo_scip_hook() ? 1 : 0) << "\n";
    try {
        return phase == "gnn" ? phase_gnn(argc, argv) : phase_subgrad(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "Erreur : " << e.what() << "\n";
        return 1;
    }
}
