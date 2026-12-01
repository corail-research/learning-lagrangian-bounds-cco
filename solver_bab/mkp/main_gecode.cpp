/*
 * main_gecode.cpp — CLI for the Gecode B&B + SLD bound.
 *
 * Usage:
 *   bab_mkp_gecode  <dataset.txt>  [epsilon]  [T_node]  [time_limit_s]  [replication]
 *
 * Example:
 *   bab_mkp_gecode  test_paper/mkp/instances/instance_n15_m5_N100_seed43.txt
 *   bab_mkp_gecode  test_paper/mkp/instances/instance_n15_m5_N100_seed43.txt 0.1 30 120 2
 */

#include "gecode_bab.hpp"
#include "gecode_bab_gnn_batched.hpp"
#include "gecode_bab_dld_gnn_batched.hpp"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

// ── Loader (local copy to avoid depending on bab_mkp.cpp) ────────────────────

struct MKPInst {
    Vec1d c; Vec1d p; Vec3d A; Vec2d b;
    int n, m, N;
};

static MKPInst load_song_local(const std::string& fp, int rep = 0)
{
    std::ifstream f(fp);
    if (!f) { std::cerr << "Erreur : " << fp << "\n"; std::exit(1); }

    std::vector<std::vector<double>> rows;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string tok;
        std::vector<double> vals;
        while (std::getline(iss, tok, ',')) vals.push_back(std::stod(tok));
        if (static_cast<int>(vals[4]) != rep) continue;
        rows.push_back(std::move(vals));
    }
    if (rows.empty()) { std::cerr << "Aucun scénario pour rep=" << rep << "\n"; std::exit(1); }

    int m = static_cast<int>(rows[0][2]);
    int n = static_cast<int>(rows[0][3]);
    int N = static_cast<int>(rows.size());

    Vec3d A(N, Vec2d(m, Vec1d(n, 0.0)));
    Vec2d b(N, Vec1d(m, 0.0));
    Vec1d c(n, 0.0);

    for (int i = 0; i < N; ++i) {
        const auto& v = rows[i];
        for (int j = 0; j < m; ++j)
            for (int k = 0; k < n; ++k)
                A[i][j][k] = v[5 + j * n + k];
        for (int j = 0; j < m; ++j)
            b[i][j] = v[5 + m * n + j];
        if (i == 0)
            for (int k = 0; k < n; ++k)
                c[k] = v[5 + m * n + m + k];
    }
    Vec1d p(N, 1.0 / N);
    return {c, p, A, b, n, m, N};
}

// ── main ──────────────────────────────────────────────────────────────────────

int main(int argc, char* argv[])
{
    if (argc < 2) {
        std::cerr << "Usage : bab_mkp_gecode <dataset.txt> "
                     "[epsilon=0.1] [T_node=30] [time_limit=120]\n";
        return 1;
    }

    std::string dataset     = argv[1];
    double      epsilon     = (argc > 2) ? std::stod(argv[2]) : 0.10;
    int         T_node      = (argc > 3) ? std::stoi(argv[3]) : 30;
    double      time_limit  = (argc > 4) ? std::stod(argv[4]) : 120.0;
    int         replication = (argc > 5) ? std::stoi(argv[5]) : 0;
    int         T_root      = (argc > 6) ? std::stoi(argv[6])  : 200;
    // mode: "sld" (default), "dld", "gnn" (pre-trained one-shot bound at
    // EACH node), "gnn_root" (same one-shot bound, but ONLY ONCE at the
    // root — REF afterwards), "gnn_batched" (one-shot sd_edit/native GNN bound,
    // but computed in BATCHES of K nodes in a single forward — see
    // gecode_bab_gnn_batched.hpp, validated on a robustness
    // sweep: same optima as REF/gnn over all n∈{10,20}×N∈{20,50,100,500})
    // "gnn_batched_dld" (DLD equivalent of gnn_batched — see
    // gecode_bab_dld_gnn_batched.hpp, native backend only) or "ref"
    // (bare SLD skeleton, without bound — reference to isolate the effect of the
    // branching/incumbent/DFS engine from the effect of the bound itself).
    std::string mode_str    = (argc > 7) ? argv[7] : "sld";
    BoundMode   bound_mode  = (mode_str == "dld")          ? BoundMode::DLD
                            : (mode_str == "gnn")            ? BoundMode::GNN
                            : (mode_str == "gnn_root")       ? BoundMode::GNN_ROOT
                            : (mode_str == "gnn_root_dld") ? BoundMode::GNN_ROOT_DLD
                            : (mode_str == "ref")            ? BoundMode::REF
                                                             : BoundMode::SLD;
    // patience: "patience" enables the convergence mode, otherwise fixed iterations
    // (ignored in gnn mode: no subgradient to converge)
    bool        patience    = (argc > 8) && std::string(argv[8]) == "patience";
    double      patience_tol = (argc > 9) ? std::stod(argv[9]) : 0.1;
    // Mode gnn uniquement : checkpoint requis, device/python_exe optionnels.
    std::string gnn_checkpoint = (argc > 10) ? argv[10] : "";
    std::string gnn_device     = (argc > 11) ? argv[11] : "cpu";
    std::string gnn_python_exe = (argc > 12) ? argv[12] : "python3";
    // gnn_backend / gnn_variant: only "native" (in-process LibTorch) and "sd_edit"
    // are available; arguments kept for compatibility with the scripts.
    std::string gnn_backend    = (argc > 13) ? argv[13] : "native";
    std::string gnn_variant    = (argc > 14) ? argv[14] : "sd_edit";
    // gnn_min_depth_frac: gnn mode only (ignored elsewhere, including
    // gnn_root) — skips the GNN call while depth/n < this threshold (see the doc of
    // MKPSharedData::gnn_min_depth_frac, gecode_bab.hpp). Default 0.0 =
    // historical behavior (bound computed at each node from the root).
    double      gnn_min_depth_frac = (argc > 15) ? std::stod(argv[15]) : 0.0;
    // gnn_min_gap_frac: gnn mode only — skips the GNN call if the local
    // proxy gap_rel = (obj.max()-obj.min())/obj.max() exceeds this threshold (see the
    // doc of MKPSharedData::gnn_min_gap_frac, gecode_bab.hpp). Default 0.0 =
    // never skipped (historical behavior).
    double      gnn_min_gap_frac   = (argc > 16) ? std::stod(argv[16]) : 0.0;
    // gnn_max_depth_frac: gnn mode only — symmetric of
    // gnn_min_depth_frac, skips the GNN call as soon as depth/n exceeds this threshold
    // (see the doc of MKPSharedData::gnn_max_depth_frac, gecode_bab.hpp). Default
    // 1.0 = never skipped (historical behavior).
    double      gnn_max_depth_frac = (argc > 17) ? std::stod(argv[17]) : 1.0;
    // K: gnn_batched mode only (ignored elsewhere) — bucket size
    // for the grouped GNN forward. Argument 18 (NOT 17: gnn_max_depth_frac
    // already takes this position for the gnn/gnn_root mode). Default 64:
    // intermediate value chosen between the two K actually measured on
    // a robustness sweep (n∈{10,20}×N∈{20,50,100,500}) —
    // K=32 (best at N=500: 131 s vs 137 s for K=128) and K=128 (slightly
    // better at N≤100). K=64 itself was NOT measured there — extrapolation,
    // not a validated value.
    int         gnn_batched_K      = (argc > 18) ? std::stoi(argv[18]) : 64;
    // gnn_batched_max_depth_frac: gnn_batched mode only — symmetric of
    // gnn_max_depth_frac (gnn mode), but applied bucket by bucket (each
    // pending[ng_depth] is already a bucket of homogeneous depth): beyond
    // this threshold, the child is processed immediately (post-CP obj.max(), no
    // GNN bound), see the doc in gecode_bab_gnn_batched.hpp. Argument 19 (not 18,
    // already taken by K). Default 1.0 = never bypassed (historical behavior).
    double      gnn_batched_max_depth_frac = (argc > 19) ? std::stod(argv[19]) : 1.0;
    // zeta_method: sld AND gnn_batched modes (ignored elsewhere — non-batched gnn/gnn_root
    // not wired yet) — method used to solve ζ_i.
    // "bnb" (default, historical/production) or "surrogate" (aggregated
    // branching bound instead of the min of m separate relaxations):
    //   - sld mode: MKPProblemBnB vs MKPProblemBnBSurrogate (gecode_bab.hpp
    //     / MKPSharedData::use_surrogate_zeta, solver_generic/mkp/).
    //   - gnn_batched mode: ζ_i solved AFTER the λ prediction of the GNN (computation
    //     of L1(λ)) through solve_zeta_batch vs solve_zeta_batch_surrogate
    //     (bnb_solver.cpp, see GNNSdEditNativeBatched::use_surrogate_zeta).
    // Same exact ζ_i value with both methods (only the internal optimality
    // proof differs) — validated ×2.25 faster in the sequential SLD
    // B&B (n=20/N=100). Argument 21 (20 already taken by
    // gnn_batched_max_depth_frac, gnn_batched mode).
    std::string zeta_method_str = (argc > 20) ? argv[20] : "bnb";
    bool        use_surrogate_zeta = (zeta_method_str == "surrogate");
    // gnn_node_stride: gnn_batched mode only (ignored elsewhere) — 1
    // GNN candidate out of gnn_node_stride actually gets its bound, the
    // others are bypassed as with gnn_max_depth_frac (see the doc of this
    // parameter, gecode_bab_gnn_batched.hpp). Default 1 = never bypassed
    // (historical behavior). Argument 22.
    int         gnn_node_stride = (argc > 21) ? std::stoi(argv[21]) : 1;
    // gnn_batched_backend: gnn_batched mode only; only "native" is available. Argument 23.
    std::string gnn_batched_backend = (argc > 22) ? argv[22] : "native";

    if ((mode_str == "gnn_batched" || mode_str == "gnn_batched_dld") && gnn_checkpoint.empty()) {
        std::cerr << "Erreur : mode=" << mode_str << " requiert un chemin de checkpoint "
                     "(argument 10) — usage :\n"
                     "  bab_mkp_gecode <dataset> [eps] [T_node] [time_lim] [rep] [T_root] "
                     "gnn_batched|gnn_batched_dld <ckpt.pt> [device=cpu] [-] [-] [-] [-] [-] [-] [K=64] "
                     "[gnn_max_depth_frac=1.0]\n"
                     "  (arguments 12-17 ignorés en mode gnn_batched/gnn_batched_dld : pas d'IPC, pas de "
                     "variante autre que sd_edit, pas de gating profondeur/gap min)\n";
        return 1;
    }

    if ((bound_mode == BoundMode::GNN || bound_mode == BoundMode::GNN_ROOT ||
         bound_mode == BoundMode::GNN_ROOT_DLD) && gnn_checkpoint.empty()) {
        std::cerr << "Erreur : mode=gnn/gnn_root/gnn_root_dld requiert un chemin de checkpoint "
                     "(argument 10) — usage :\n"
                     "  bab_mkp_gecode <dataset> [eps] [T_node] [time_lim] "
                     "[rep] [T_root] gnn|gnn_root|gnn_root_dld <ckpt.pt> [device=cpu] "
                     "[python_exe=python3] [backend=native] [variant=sd_edit] "
                     "[gnn_min_depth_frac=0.0] [gnn_min_gap_frac=0.0] [gnn_max_depth_frac=1.0]\n"
                     "  (mode gnn_root_dld : backend=native uniquement, variant/python_exe "
                     "ignorés — cf. GNNDLDSdEditNative, gnn_dld_sd_edit_native.hpp)\n";
        return 1;
    }

    MKPInst inst = load_song_local(dataset, replication);

    // ── mode=gnn_batched: DFS engine + GNN backend fully separate
    // (solve_gecode_bab_mkp_gnn_batched, gecode_bab_gnn_batched.hpp) — shares
    // neither BoundMode nor MKPSpaceSLD/solve_gecode_bab_mkp with the
    // other modes, hence handled separately here and returns before the SLD/
    // DLD/GNN/GNN_ROOT/REF path below.
    if (mode_str == "gnn_batched") {
        std::cout << "═══════════════════════════════════════════════════\n";
        std::cout << "  CCMKP — Gecode BAB + borne GNN BATCHÉE (K=" << gnn_batched_K
                  << ", sd_edit, " << gnn_batched_backend << ")\n";
        std::cout << "═══════════════════════════════════════════════════\n";
        std::cout << "  Fichier : " << dataset << "\n";
        std::cout << "  n="   << inst.n << "  m=" << inst.m
                  << "  N="   << inst.N << "  ε=" << epsilon
                  << "  rep=" << replication << "\n";
        std::cout << "  time_limit=" << time_limit << "s  device=" << gnn_device
                  << "  K=" << gnn_batched_K
                  << (gnn_batched_max_depth_frac < 1.0 ? ("  gnn_max_depth_frac=" + std::to_string(gnn_batched_max_depth_frac)) : "")
                  << (use_surrogate_zeta ? "  zeta_method=surrogate" : "")
                  << (gnn_node_stride > 1 ? ("  gnn_node_stride=" + std::to_string(gnn_node_stride)) : "")
                  << "\n";
        std::cout << "───────────────────────────────────────────────────\n";

        GNNBatchedBabResult res = solve_gecode_bab_mkp_gnn_batched(
            inst.n, inst.m, inst.N, epsilon, inst.c, inst.p, inst.A, inst.b,
            time_limit, gnn_batched_K, gnn_checkpoint, gnn_device, gnn_batched_max_depth_frac,
            use_surrogate_zeta, gnn_node_stride, gnn_batched_backend);

        std::cout << "\n═══════════════════════════════════════════════════\n";
        std::cout << "  RÉSULTATS\n";
        std::cout << "═══════════════════════════════════════════════════\n";
        std::cout << std::fixed << std::setprecision(4);
        std::cout << "  Statut                    : " << res.status    << "\n";
        std::cout << "  Valeur optimale           : " << res.objective << "\n";
        if (std::isnan(res.first_level_bound_value)) {
            std::cout << "  Borne GNN 1er niveau      : N/A (jamais flushée avant timeout)\n";
        } else {
            std::cout << "  Borne GNN 1er niveau      : " << res.first_level_bound_value
                       << "  (proxy \"gap racine\" : enfants directs de la racine, "
                       << res.first_level_bound_n_members << " membre(s) ; PAS la racine "
                       << "elle-même, cf. doc GNNBatchedBabResult::first_level_bound_value)"
                       << "  (gap vs optimal : " << std::setprecision(2)
                       << (res.objective > 0 ? 100.0 * (res.first_level_bound_value - res.objective) / res.objective : 0.0)
                       << "%)\n" << std::setprecision(4);
        }
        std::cout << "  Incumbent initial (greedy): " << res.greedy_value << "\n\n";

        std::cout << std::setprecision(0);
        std::cout << "  Nœuds                     : " << res.nodes << "\n";
        std::cout << "  Échecs totaux             : " << res.fails << "\n";
        std::cout << "  Améliorations incumbent   : " << res.incumbent_improvements << "\n\n";

        std::cout << "  Flushes de bucket         : " << res.n_bucket_flushes << "\n";
        std::cout << std::setprecision(2);
        std::cout << "  Remplissage moyen au flush: " << res.mean_bucket_fill_at_flush
                  << " / K=" << gnn_batched_K << "\n";
        std::cout << std::setprecision(0);
        std::cout << "  Pic de nœuds en attente   : " << res.max_pending_live << "\n";
        if (gnn_batched_max_depth_frac < 1.0)
            std::cout << "  Bypass (depth>seuil)      : " << res.nodes_bypassed_depth_cutoff << "\n";
        if (gnn_node_stride > 1)
            std::cout << "  Bypass (stride)           : " << res.nodes_bypassed_stride << "\n";
        std::cout << "\n";

        std::cout << std::setprecision(3);
        std::cout << "  Temps total               : " << res.solve_time_s << " s\n";
        std::cout << "  Temps borne (GNN batché)  : " << res.t_bound_total_s << " s"
                  << "  (" << std::setprecision(1) << std::fixed
                  << (res.solve_time_s > 0 ? 100.0 * res.t_bound_total_s / res.solve_time_s : 0.0)
                  << "% du total)\n" << std::setprecision(3);
        std::cout << "    dont construction graphe: " << res.t_gnn_graph_build_s << " s\n";
        std::cout << "    dont forward GNN        : " << res.t_gnn_forward_s << " s\n";
        std::cout << "    dont calcul borne (ζ)   : " << res.t_gnn_bound_compute_s << " s\n";
        std::cout << "  Temps BAB pur             : " << res.t_bab_pure_s << " s\n";
        if (res.nodes > 0)
            std::cout << "  Temps moyen par nœud      : "
                      << (res.solve_time_s / res.nodes * 1000.0) << " ms\n";
        std::cout << "═══════════════════════════════════════════════════\n";

        return 0;
    }

    // ── mode=gnn_batched_dld: DLD equivalent of gnn_batched above —
    // same DFS+bucketing engine (solve_gecode_bab_mkp_dld_gnn_batched,
    // gecode_bab_dld_gnn_batched.hpp), same CLI, only the GNN backend and the
    // bound change (ζ_{i,j} per (scenario,constraint) instead of ζ_i per
    // scenario). Only gnn_batched_backend="native" is available.
    if (mode_str == "gnn_batched_dld") {
        if (gnn_batched_backend != "native") {
            std::cerr << "Erreur : mode=gnn_batched_dld ne supporte que "
                         "gnn_batched_backend=native pour l'instant (reçu \""
                      << gnn_batched_backend << "\")\n";
            return 1;
        }

        std::cout << "═══════════════════════════════════════════════════\n";
        std::cout << "  CCMKP — Gecode BAB + borne DLD GNN BATCHÉE (K=" << gnn_batched_K
                  << ", sd_edit, " << gnn_batched_backend << ")\n";
        std::cout << "═══════════════════════════════════════════════════\n";
        std::cout << "  Fichier : " << dataset << "\n";
        std::cout << "  n="   << inst.n << "  m=" << inst.m
                  << "  N="   << inst.N << "  ε=" << epsilon
                  << "  rep=" << replication << "\n";
        std::cout << "  time_limit=" << time_limit << "s  device=" << gnn_device
                  << "  K=" << gnn_batched_K
                  << (gnn_batched_max_depth_frac < 1.0 ? ("  gnn_max_depth_frac=" + std::to_string(gnn_batched_max_depth_frac)) : "")
                  << (use_surrogate_zeta ? "  zeta_method=surrogate" : "")
                  << (gnn_node_stride > 1 ? ("  gnn_node_stride=" + std::to_string(gnn_node_stride)) : "")
                  << "\n";
        std::cout << "───────────────────────────────────────────────────\n";

        GNNBatchedBabResult res = solve_gecode_bab_mkp_dld_gnn_batched(
            inst.n, inst.m, inst.N, epsilon, inst.c, inst.p, inst.A, inst.b,
            time_limit, gnn_batched_K, gnn_checkpoint, gnn_device, gnn_batched_max_depth_frac,
            use_surrogate_zeta, gnn_node_stride, gnn_batched_backend);

        std::cout << "\n═══════════════════════════════════════════════════\n";
        std::cout << "  RÉSULTATS\n";
        std::cout << "═══════════════════════════════════════════════════\n";
        std::cout << std::fixed << std::setprecision(4);
        std::cout << "  Statut                    : " << res.status    << "\n";
        std::cout << "  Valeur optimale           : " << res.objective << "\n";
        if (std::isnan(res.first_level_bound_value)) {
            std::cout << "  Borne GNN 1er niveau      : N/A (jamais flushée avant timeout)\n";
        } else {
            std::cout << "  Borne GNN 1er niveau      : " << res.first_level_bound_value
                       << "  (proxy \"gap racine\" : enfants directs de la racine, "
                       << res.first_level_bound_n_members << " membre(s) ; PAS la racine "
                       << "elle-même, cf. doc GNNBatchedBabResult::first_level_bound_value)"
                       << "  (gap vs optimal : " << std::setprecision(2)
                       << (res.objective > 0 ? 100.0 * (res.first_level_bound_value - res.objective) / res.objective : 0.0)
                       << "%)\n" << std::setprecision(4);
        }
        std::cout << "  Incumbent initial (greedy): " << res.greedy_value << "\n\n";

        std::cout << std::setprecision(0);
        std::cout << "  Nœuds                     : " << res.nodes << "\n";
        std::cout << "  Échecs totaux             : " << res.fails << "\n";
        std::cout << "  Améliorations incumbent   : " << res.incumbent_improvements << "\n\n";

        std::cout << "  Flushes de bucket         : " << res.n_bucket_flushes << "\n";
        std::cout << std::setprecision(2);
        std::cout << "  Remplissage moyen au flush: " << res.mean_bucket_fill_at_flush
                  << " / K=" << gnn_batched_K << "\n";
        std::cout << std::setprecision(0);
        std::cout << "  Pic de nœuds en attente   : " << res.max_pending_live << "\n";
        if (gnn_batched_max_depth_frac < 1.0)
            std::cout << "  Bypass (depth>seuil)      : " << res.nodes_bypassed_depth_cutoff << "\n";
        if (gnn_node_stride > 1)
            std::cout << "  Bypass (stride)           : " << res.nodes_bypassed_stride << "\n";
        std::cout << "\n";

        std::cout << std::setprecision(3);
        std::cout << "  Temps total               : " << res.solve_time_s << " s\n";
        std::cout << "  Temps borne (GNN batché)  : " << res.t_bound_total_s << " s"
                  << "  (" << std::setprecision(1) << std::fixed
                  << (res.solve_time_s > 0 ? 100.0 * res.t_bound_total_s / res.solve_time_s : 0.0)
                  << "% du total)\n" << std::setprecision(3);
        std::cout << "    dont construction graphe: " << res.t_gnn_graph_build_s << " s\n";
        std::cout << "    dont forward GNN        : " << res.t_gnn_forward_s << " s\n";
        std::cout << "    dont calcul borne (ζ)   : " << res.t_gnn_bound_compute_s << " s\n";
        std::cout << "  Temps BAB pur             : " << res.t_bab_pure_s << " s\n";
        if (res.nodes > 0)
            std::cout << "  Temps moyen par nœud      : "
                      << (res.solve_time_s / res.nodes * 1000.0) << " ms\n";
        std::cout << "═══════════════════════════════════════════════════\n";

        return 0;
    }

    std::cout << "═══════════════════════════════════════════════════\n";
    std::cout << "  CCMKP — Gecode BAB + borne "
              << (bound_mode == BoundMode::SLD          ? "SLD (ζ exact B&B)"
                : bound_mode == BoundMode::DLD         ? "DLD (ζ DP 1D exact)"
                : bound_mode == BoundMode::REF           ? "REF (squelette nu, sans borne)"
                : bound_mode == BoundMode::GNN_ROOT      ? "GNN_ROOT (one-shot SLD, racine seulement, REF ensuite)"
                : bound_mode == BoundMode::GNN_ROOT_DLD ? "GNN_ROOT_DLD (one-shot DLD, racine seulement, REF ensuite)"
                                                          : "GNN (one-shot, pas de sous-gradient)")
              << "\n";
    std::cout << "═══════════════════════════════════════════════════\n";
    std::cout << "  Fichier : " << dataset << "\n";
    std::cout << "  n="   << inst.n << "  m=" << inst.m
              << "  N="   << inst.N << "  ε=" << epsilon
              << "  rep=" << replication << "\n";
    std::cout << "  T_root=" << T_root << "  T_node=" << T_node
              << "  time_limit=" << time_limit << "s"
              << "  mode=" << mode_str
              << (patience ? ("  patience=oui(tol=" + std::to_string(patience_tol) + ")") : "  patience=non")
              << ((bound_mode == BoundMode::SLD && use_surrogate_zeta) ? "  zeta_method=surrogate" : "")
              << ((bound_mode == BoundMode::GNN || bound_mode == BoundMode::GNN_ROOT ||
                   bound_mode == BoundMode::GNN_ROOT_DLD) ? ("  gnn_backend=" + gnn_backend + "  gnn_variant=" + gnn_variant) : "")
              << ((bound_mode == BoundMode::GNN && gnn_min_depth_frac > 0.0) ? ("  gnn_min_depth_frac=" + std::to_string(gnn_min_depth_frac)) : "")
              << ((bound_mode == BoundMode::GNN && gnn_min_gap_frac > 0.0) ? ("  gnn_min_gap_frac=" + std::to_string(gnn_min_gap_frac)) : "")
              << ((bound_mode == BoundMode::GNN && gnn_max_depth_frac < 1.0) ? ("  gnn_max_depth_frac=" + std::to_string(gnn_max_depth_frac)) : "")
              << "\n";
    std::cout << "───────────────────────────────────────────────────\n";

    GecodeSLDResult res = solve_gecode_bab_mkp(
        inst.n, inst.m, inst.N, epsilon,
        inst.c, inst.p, inst.A, inst.b,
        time_limit, T_root, T_node, bound_mode,
        patience, patience_tol,
        gnn_checkpoint, gnn_python_exe, gnn_device,
        "gnn/gnn_inference_server.py", gnn_backend, gnn_variant,
        gnn_min_depth_frac, gnn_min_gap_frac, gnn_max_depth_frac,
        use_surrogate_zeta);

    std::cout << "\n═══════════════════════════════════════════════════\n";
    std::cout << "  RÉSULTATS\n";
    std::cout << "═══════════════════════════════════════════════════\n";
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "  Statut                    : " << res.status        << "\n";
    std::cout << "  Valeur optimale           : " << res.objective     << "\n";
    std::cout << "  UB finale                 : " << res.best_open_ub   << "\n";
    if (bound_mode == BoundMode::REF) {
        std::cout << "  Borne UB à la racine      : N/A (mode ref, pas de borne)\n";
    } else {
        // With gnn_min_depth_frac > 0, the first call that actually computes
        // the bound is no longer at the root (depth 0) but at the first node
        // reaching the threshold — the label says so to avoid wrongly reading
        // "at the root".
        const bool gated_root = (bound_mode == BoundMode::GNN &&
                                  (gnn_min_depth_frac > 0.0 || gnn_min_gap_frac > 0.0));
        std::cout << "  Borne UB à la racine      : " << res.root_bound_value
                  << (gated_root ? "  (PAS la racine : 1er appel réel, seuil gnn_min_depth_frac/gnn_min_gap_frac atteint)" : "")
                  << "  (gap vs optimal : " << std::setprecision(2)
                  << (res.objective > 0 ? 100.0 * (res.root_bound_value - res.objective) / res.objective : 0.0)
                  << "%)\n" << std::setprecision(4);
    }
    std::cout << "  Incumbent initial (greedy): " << res.greedy_value  << "\n\n";

    // Number of nodes in the naive tree (full enumeration over x): 2^n
    long long naive_nodes = 1LL << inst.n;  // 2^n feuilles

    std::cout << std::setprecision(0);
    std::cout << "  Nœuds Gecode              : " << res.nodes
              << " / " << naive_nodes << " naïf"
              << "  (" << std::fixed << std::setprecision(2)
              << static_cast<double>(res.nodes) / naive_nodes * 100.0 << "%)\n";

    std::cout << std::setprecision(0);
    std::cout << "  Profondeur max            : " << res.depth
              << " / " << (inst.n + inst.N) << " max théorique\n\n";

    std::cout << "  Échecs totaux             : " << res.fails      << "\n";
    std::cout << "    dont borne SLD         : " << res.fails_from_bound
              << "  (" << std::fixed << std::setprecision(1)
              << (res.fails > 0 ? 100.0 * res.fails_from_bound / res.fails : 0.0)
              << "% des fails)\n";
    std::cout << "    dont propagation CP     : " << res.fails_from_cp
              << "  (" << std::fixed << std::setprecision(1)
              << (res.fails > 0 ? 100.0 * res.fails_from_cp / res.fails : 0.0)
              << "% des fails)\n\n";

    std::cout << "  Améliorations incumbent             : " << res.incumbent_improvements << "\n";
    std::cout << "  Appels more() (commits réussis)     : " << res.more_calls << "\n";
    std::cout << "  UB SLD utile (réduit obj.max)      : " << res.ub_tightened
              << " / " << res.more_calls
              << "  (" << std::fixed << std::setprecision(1)
              << (res.more_calls > 0 ? 100.0 * res.ub_tightened / res.more_calls : 0.0)
              << "% des appels)\n\n";

    std::cout << std::setprecision(3);
    std::cout << "  Temps total               : " << res.solve_time_s     << " s\n";
    if (res.t_gnn_warmup_s > 0.0) {
        std::cout << "    dont pré-chauffage GNN (formes n_g) : " << std::setprecision(3)
                  << res.t_gnn_warmup_s << " s"
                  << "  (" << std::fixed << std::setprecision(1)
                  << (res.solve_time_s > 0 ? 100.0 * res.t_gnn_warmup_s / res.solve_time_s : 0.0)
                  << "% du total — hors chrono B&B/borne ci-dessous)\n";
    }
    std::cout << "  Temps borne root          : " << res.root_bound_time_s << " s"
              << "  (T_root=" << T_root << " iters)\n";
    std::cout << "  Temps borne total         : " << res.t_bound_total_s   << " s"
              << "  (" << std::fixed << std::setprecision(1)
              << (res.solve_time_s > 0 ? 100.0 * res.t_bound_total_s / res.solve_time_s : 0.0)
              << "% du total)\n";
    std::cout << "  Temps BAB pur             : " << std::setprecision(3) << res.t_bab_pure_s << " s"
              << "  (" << std::fixed << std::setprecision(1)
              << (res.solve_time_s > 0 ? 100.0 * res.t_bab_pure_s / res.solve_time_s : 0.0)
              << "% du total)\n";
    std::cout << "    dont clonage complet    : " << std::setprecision(4) << res.t_clone_total_s << " s"
              << "  (" << std::fixed << std::setprecision(1)
              << (res.t_bab_pure_s > 0 ? 100.0 * res.t_clone_total_s / res.t_bab_pure_s : 0.0)
              << "% du BAB pur, sur " << res.clone_count << " clonages)\n";
    std::cout << "      dont copie état (λ/b_res) : " << std::setprecision(4) << res.t_clone_state_s << " s"
              << "  (" << std::fixed << std::setprecision(1)
              << (res.t_clone_total_s > 0 ? 100.0 * res.t_clone_state_s / res.t_clone_total_s : 0.0)
              << "% du clonage total)\n"
              << "      dont clonage natif Gecode : " << std::setprecision(4)
              << (res.t_clone_total_s - res.t_clone_state_s) << " s\n"
              << "    dont dispatch brancher/CP hors clone : " << std::setprecision(4)
              << (res.t_bab_pure_s - res.t_clone_total_s) << " s\n";
    if (bound_mode == BoundMode::GNN || bound_mode == BoundMode::GNN_ROOT ||
        bound_mode == BoundMode::GNN_ROOT_DLD) {
        std::cout << std::setprecision(4);
        std::cout << "  --- décomposition borne GNN (cumulée sur " << res.more_calls << " appels) ---\n";
        std::cout << "  Construction de graphe    : " << res.t_gnn_graph_build_s   << " s\n";
        std::cout << "    dont features (tenseur nœuds)   : " << res.t_gnn_graph_features_s << " s"
                  << "  (" << std::fixed << std::setprecision(1)
                  << (res.t_gnn_graph_build_s > 0 ? 100.0 * res.t_gnn_graph_features_s / res.t_gnn_graph_build_s : 0.0)
                  << "%)\n" << std::setprecision(4);
        std::cout << "    dont arêtes (index+poids)       : " << res.t_gnn_graph_edges_s << " s"
                  << "  (" << std::fixed << std::setprecision(1)
                  << (res.t_gnn_graph_build_s > 0 ? 100.0 * res.t_gnn_graph_edges_s / res.t_gnn_graph_build_s : 0.0)
                  << "%)\n" << std::setprecision(4);
        std::cout << "  Inférence pure (forward)  : " << res.t_gnn_forward_s       << " s\n";
        std::cout << "  Calcul borne L1(λ) (ζ)    : " << res.t_gnn_bound_compute_s << " s\n";
        std::cout << "  Overhead IPC (pipe)       : " << res.t_gnn_ipc_overhead_s  << " s\n";
    }
    if (res.nodes > 0)
        std::cout << "  Temps moyen par nœud     : "
                  << std::setprecision(3)
                  << (res.solve_time_s - res.t_gnn_warmup_s) / res.nodes * 1000.0
                  << " ms  (hors pré-chauffage GNN)\n";
    std::cout << "═══════════════════════════════════════════════════\n";

    // ── Per-depth statistics ──────────────────────────────────────────────────
    // Goal: spot the depth beyond which computing the bound no longer
    // causes any fail (fails_from_bound == 0), to assess whether one
    // can stop calling it past this threshold. Empty in REF mode (no bound
    // computed). depth = number of items x already fixed (0 = root, n = leaf).
    if (bound_mode != BoundMode::REF && !res.nodes_by_depth.empty()) {
        std::cout << "\n  --- utilité de la borne par profondeur ---\n";
        std::cout << "  depth   nodes  ub_tightened  fails_from_bound   %tightened   %fails   ms/nœud   %temps_borne\n";
        int last_fail_depth = -1;
        for (size_t d = 0; d < res.nodes_by_depth.size(); ++d) {
            if (res.nodes_by_depth[d] > 0 && res.fails_from_bound_by_depth[d] > 0)
                last_fail_depth = static_cast<int>(d);
        }
        double t_bound_by_depth_total = 0.0;
        for (double t : res.t_bound_by_depth) t_bound_by_depth_total += t;
        for (size_t d = 0; d < res.nodes_by_depth.size(); ++d) {
            int64_t nd = res.nodes_by_depth[d];
            if (nd == 0) continue;
            int64_t ut = res.ub_tightened_by_depth[d];
            int64_t fb = res.fails_from_bound_by_depth[d];
            double  tb = res.t_bound_by_depth[d];
            std::cout << "  " << std::setw(4) << d
                       << std::setw(9) << nd
                       << std::setw(15) << ut
                       << std::setw(19) << fb
                       << std::setw(12) << std::fixed << std::setprecision(1)
                       << (100.0 * ut / nd) << "%"
                       << std::setw(9) << std::fixed << std::setprecision(1)
                       << (100.0 * fb / nd) << "%"
                       << std::setw(10) << std::fixed << std::setprecision(3)
                       << (tb / nd * 1000.0)
                       << std::setw(13) << std::fixed << std::setprecision(1)
                       << (t_bound_by_depth_total > 0 ? 100.0 * tb / t_bound_by_depth_total : 0.0) << "%\n";
        }
        if (last_fail_depth >= 0) {
            // Cumulative cost of the bound for all depths STRICTLY
            // beyond last_fail_depth — what would be saved by cutting
            // the bound computation at this threshold (fails_from_bound == 0 everywhere
            // beyond, so no immediate pruning lost by this cut — the
            // non-fail tightenings (ub_tightened) beyond the threshold remain,
            // however, a potential loss not quantified here, see the comment).
            double t_beyond = 0.0;
            for (size_t d = last_fail_depth + 1; d < res.t_bound_by_depth.size(); ++d)
                t_beyond += res.t_bound_by_depth[d];
            std::cout << "  → dernière depth avec fails_from_bound > 0 : "
                      << last_fail_depth << " / " << inst.n
                      << " (borne inutile pour élaguer au-delà)\n"
                      << "  → coût de la borne au-delà de cette depth : "
                      << std::fixed << std::setprecision(3) << t_beyond << " s"
                      << " (" << std::setprecision(1)
                      << (t_bound_by_depth_total > 0 ? 100.0 * t_beyond / t_bound_by_depth_total : 0.0)
                      << "% du temps de borne total — potentiellement économisable ;"
                      << " NB : ub_tightened sans fail immédiat au-delà de ce seuil"
                      << " peut quand même contribuer à élaguer plus profond, non capturé ici)\n";
        } else {
            std::cout << "  → aucun fail directement dû à la borne à aucune profondeur\n";
        }
        std::cout << "═══════════════════════════════════════════════════\n";
    }

    return 0;
}
