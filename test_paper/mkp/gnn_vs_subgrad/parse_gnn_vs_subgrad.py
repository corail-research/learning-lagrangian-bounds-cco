#!/usr/bin/env python3
"""
parse_gnn_vs_subgrad.py — Post-processing of run_gnn_vs_subgrad_n15.sh.

For each instance (n=15, N in {100,500,1000}, seed in 43..52, SLD bound):
  - reads the root-only GNN bound (logs/gnn_root_<tag>.log, line "Borne UB à la
    racine").
  - reads the convergence trace of the subgradient (logs/subgrad_<tag>.stderr.log,
    lines SUBGRAD_TRACE,<mode>,<t>,<best_upper_at_t>) — TWO blocks are
    present (one per direct child of the literal root, see the comment
    in gecode_bab.hpp on lambda_warmed inherited through cloning); only
    the LAST block is kept, the one whose final value matches the
    root_bound_value printed by the solver (the second child processed overwrites
    the root_bound_value of the first).
  - computes t* = min{t : best_upper(t) <= GNN_root_bound} (bound = upper
    bound, smaller = tighter). If never reached in the trace,
    t* = None (right-censored) and >T_max is reported rather than extrapolating.

Standard library only.

Usage:
  python3 parse_gnn_vs_subgrad.py [scratch_dir] [n_items] [--csv PATH]
                                   [--detail-csv PATH] [--ref-dir DIR]
    (scratch_dir: OUT_DIR folder of run_gnn_vs_subgrad_*.sh, default
     $SCRATCH/test_paper_mkp/gnn_vs_subgrad_n15; n_items default: 15)
    --csv PATH: appends the aggregated summary (one line per
    formulation x N) to PATH, columns n,formulation,N,t_star_median,
    t_star_mean,n_resolved,n_total,gap_gnn_pct_mean,gap_subgrad_pct_mean —
    meant for the LaTeX/pgfplots diagram. The file is created with its header
    if it does not exist yet; otherwise the new lines are appended
    (allows running this script once per n and accumulating in the
    same CSV).
    --detail-csv PATH: appends the PER-INSTANCE detail (one line per
    seed), columns n,formulation,N,seed,optimal,gnn_bound,gap_gnn_pct,
    subgrad_bound,gap_subgrad_pct,t_star,t_max,censored.
    --ref-dir DIR: folder containing the REF results (default
    test_paper/mkp/sld/results) used as the source of the certified optimal
    value (ref_n<n>_N<N>_seed<seed>.csv, otherwise gnn_*.csv, column
    "objective", ONLY if status=="OPTIMAL" — otherwise no gap can be computed for this
    instance, reported as such rather than using an unproven incumbent).
"""
import csv as csv_module
import os
import re
import sys
import statistics
from pathlib import Path

N_VALUES = [100, 500, 1000]
SEEDS = list(range(43, 53))
FORMULATIONS = ["sld"]
OLD_NAMES = {"sld": "v1ld"}

ROOT_BOUND_RE = re.compile(r"Borne UB à la racine\s*:\s*([\-0-9.]+)")
OPTIMAL_RE = re.compile(r"Valeur optimale\s*:\s*([\-0-9.]+)")
TRACE_RE = re.compile(r"^SUBGRAD_TRACE,(\w+),(\d+),([\-0-9.]+)$")


def read_root_bound(log_path: Path):
    if not log_path.exists():
        return None, None
    text = log_path.read_text()
    m_bound = ROOT_BOUND_RE.search(text)
    m_opt = OPTIMAL_RE.search(text)
    bound = float(m_bound.group(1)) if m_bound else None
    opt = float(m_opt.group(1)) if m_opt else None
    return bound, opt


def read_last_trace_block(stderr_path: Path):
    """Returns the list [(t, value), ...] of the LAST block (t restarts at 1)."""
    if not stderr_path.exists():
        return []
    blocks = []
    current = []
    for line in stderr_path.read_text().splitlines():
        m = TRACE_RE.match(line)
        if not m:
            continue
        t = int(m.group(2))
        v = float(m.group(3))
        if t == 1 and current:
            blocks.append(current)
            current = []
        current.append((t, v))
    if current:
        blocks.append(current)
    return blocks[-1] if blocks else []


def find_t_star(trace, gnn_bound):
    """t* = min{t : trace_value(t) <= gnn_bound}. None if never reached."""
    for t, v in trace:
        if v <= gnn_bound:
            return t
    return None


def load_ref_optimals(ref_dir: Path):
    """{(n,N,seed): objective} of the instances solved to optimality (status == OPTIMAL):
    REF (ref_*.csv) first, otherwise LD SLD (gnn_*.csv, also an exact B&B) for the
    n = 30 instances that REF did not solve within the time limit.
    Never an unproven incumbent as a substitute."""
    optimals = {}
    if not ref_dir.exists():
        return optimals
    for prefix in ("gnn", "ref"):   # ref written last: takes priority
        for path in ref_dir.glob(f"{prefix}_n*_N*_seed*.csv"):
            m = re.match(rf"{prefix}_n(\d+)_N(\d+)_seed(\d+)\.csv", path.name)
            if not m:
                continue
            n, N, seed = int(m.group(1)), int(m.group(2)), int(m.group(3))
            fields = path.read_text().strip().split(",")
            status, objective = fields[5], fields[6]
            if status == "OPTIMAL":
                optimals[(n, N, seed)] = float(objective)
    return optimals


def gap_pct(bound, optimal):
    if bound is None or optimal is None or optimal == 0:
        return None
    return 100.0 * (bound - optimal) / optimal


def _opt_arg(name, default=None):
    if f"--{name}" in sys.argv:
        return sys.argv[sys.argv.index(f"--{name}") + 1]
    for a in sys.argv[1:]:
        if a.startswith(f"--{name}="):
            return a.split("=", 1)[1]
    return default


def main():
    positional = [a for a in sys.argv[1:] if not a.startswith("--")]
    csv_path = _opt_arg("csv")
    detail_csv_path = _opt_arg("detail-csv")
    default_ref_dir = Path(__file__).resolve().parents[1] / "sld" / "results"
    ref_dir = Path(_opt_arg("ref-dir", str(default_ref_dir)))

    default_out = Path(os.environ.get("SCRATCH", "runs")) / "test_paper_mkp" / "gnn_vs_subgrad_n15"
    scratch_dir = Path(positional[0] if len(positional) > 0 else default_out)
    n_items = int(positional[1]) if len(positional) > 1 else 15
    logs_dir = scratch_dir / "logs"
    ref_optimals = load_ref_optimals(ref_dir)

    rows = []
    for formulation in FORMULATIONS:
        for N in N_VALUES:
            for seed in SEEDS:
                tag = f"n{n_items}_N{N}_seed{seed}_{formulation}"
                # Logs of the campaign of the paper: old formulation name (v1ld = sld)
                tag_old = f"n{n_items}_N{N}_seed{seed}_{OLD_NAMES[formulation]}"
                if not (logs_dir / f"gnn_root_{tag}.log").exists():
                    tag = tag_old
                gnn_log = logs_dir / f"gnn_root_{tag}.log"
                subgrad_stdout = logs_dir / f"subgrad_{tag}.stdout.log"
                subgrad_stderr = logs_dir / f"subgrad_{tag}.stderr.log"

                gnn_bound, gnn_opt = read_root_bound(gnn_log)
                subgrad_root_bound, subgrad_opt = read_root_bound(subgrad_stdout)
                trace = read_last_trace_block(subgrad_stderr)

                optimal = ref_optimals.get((n_items, N, seed))

                if gnn_bound is None or not trace:
                    rows.append(dict(formulation=formulation, N=N, seed=seed,
                                      status="MISSING", gnn_bound=gnn_bound,
                                      subgrad_root_bound=subgrad_root_bound,
                                      t_star=None, t_max=len(trace),
                                      optimal=optimal))
                    continue

                # Sanity: the last value of the trace must match
                # the root_bound_value printed by the solver (same quantity).
                trace_final = trace[-1][1]
                consistent = (subgrad_root_bound is not None and
                              abs(trace_final - subgrad_root_bound) < 1e-2)

                t_star = find_t_star(trace, gnn_bound)
                rows.append(dict(
                    formulation=formulation, N=N, seed=seed, status="OK",
                    gnn_bound=gnn_bound, subgrad_root_bound=subgrad_root_bound,
                    trace_final=trace_final, consistent=consistent,
                    t_star=t_star, t_max=len(trace),
                    optimal=optimal,
                    gap_gnn_pct=gap_pct(gnn_bound, optimal),
                    gap_subgrad_pct=gap_pct(trace_final, optimal),
                ))

    # ── Per-instance detail ────────────────────────────────────────────────
    print(f"{'formulation':10} {'N':6} {'seed':5} {'optimal':>10} {'GNN_root':>10} "
          f"{'gap_GNN%':>9} {'subgrad_final':>13} {'gap_sg%':>8} "
          f"{'t_max':>6} {'t*':>8} {'cohérent':>9}")
    for r in rows:
        if r["status"] != "OK":
            print(f"{r['formulation']:10} {r['N']:<6} {r['seed']:<5} "
                  f"{'MANQUANT':>10}")
            continue
        t_star_str = str(r["t_star"]) if r["t_star"] is not None else f">{r['t_max']}"
        opt_str = f"{r['optimal']:.4f}" if r["optimal"] is not None else "N/A"
        gap_gnn_str = f"{r['gap_gnn_pct']:.2f}" if r["gap_gnn_pct"] is not None else "N/A"
        gap_sg_str = f"{r['gap_subgrad_pct']:.2f}" if r["gap_subgrad_pct"] is not None else "N/A"
        print(f"{r['formulation']:10} {r['N']:<6} {r['seed']:<5} {opt_str:>10} "
              f"{r['gnn_bound']:>10.4f} {gap_gnn_str:>9} "
              f"{r['trace_final']:>13.4f} {gap_sg_str:>8} "
              f"{r['t_max']:>6} {t_star_str:>8} {str(r['consistent']):>9}")

    # ── Aggregation per (formulation, N) ────────────────────────────────────
    print("\n=== Agrégation (médiane/moyenne de t*, sur les instances non censurées) ===")
    csv_rows = []
    for formulation in FORMULATIONS:
        for N in N_VALUES:
            subset = [r for r in rows if r["formulation"] == formulation and r["N"] == N
                      and r["status"] == "OK"]
            resolved = [r["t_star"] for r in subset if r["t_star"] is not None]
            censored = len(subset) - len(resolved)
            if resolved:
                med = statistics.median(resolved)
                mean = statistics.mean(resolved)
                print(f"  {formulation:6} N={N:<5} : t* médiane={med:.0f}  "
                      f"moyenne={mean:.1f}  (n={len(resolved)}/{len(subset)}, "
                      f"{censored} censurée(s) >T_max)")
            else:
                med = mean = None
                print(f"  {formulation:6} N={N:<5} : aucune instance résolue "
                      f"(0/{len(subset)}) — GNN bat le sous-gradient même au plafond T_max")
            gaps_gnn = [r["gap_gnn_pct"] for r in subset if r.get("gap_gnn_pct") is not None]
            gaps_sg = [r["gap_subgrad_pct"] for r in subset if r.get("gap_subgrad_pct") is not None]
            csv_rows.append(dict(
                n=n_items, formulation=formulation, N=N,
                t_star_median=med, t_star_mean=mean,
                n_resolved=len(resolved), n_total=len(subset),
                gap_gnn_pct_mean=statistics.mean(gaps_gnn) if gaps_gnn else None,
                gap_subgrad_pct_mean=statistics.mean(gaps_sg) if gaps_sg else None,
                n_with_optimal=len(gaps_gnn),
            ))

    incoherent = [r for r in rows if r["status"] == "OK" and not r["consistent"]]
    if incoherent:
        print(f"\n[ATTENTION] {len(incoherent)} instance(s) où la trace finale "
              f"ne correspond pas à root_bound_value affiché — vérifier "
              f"(cf. commentaire sur les 2 blocs par instance).")

    if csv_path:
        out_path = Path(csv_path)
        write_header = not out_path.exists()
        fieldnames = ["n", "formulation", "N", "t_star_median", "t_star_mean",
                      "n_resolved", "n_total", "gap_gnn_pct_mean",
                      "gap_subgrad_pct_mean", "n_with_optimal"]
        with out_path.open("a", newline="") as f:
            writer = csv_module.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerows(csv_rows)
        print(f"\n[CSV] {len(csv_rows)} ligne(s) ajoutée(s) à {out_path}"
              f"{' (créé)' if write_header else ' (append)'}")

    if detail_csv_path:
        out_path = Path(detail_csv_path)
        write_header = not out_path.exists()
        fieldnames = ["n", "formulation", "N", "seed", "optimal", "gnn_bound",
                      "gap_gnn_pct", "subgrad_bound", "gap_subgrad_pct",
                      "t_star", "t_max", "censored"]
        detail_rows = []
        for r in rows:
            if r["status"] != "OK":
                detail_rows.append(dict(
                    n=n_items, formulation=r["formulation"], N=r["N"], seed=r["seed"],
                    optimal=r.get("optimal"), gnn_bound=r.get("gnn_bound"),
                    gap_gnn_pct=None, subgrad_bound=None, gap_subgrad_pct=None,
                    t_star=None, t_max=r.get("t_max"), censored="MISSING",
                ))
                continue
            detail_rows.append(dict(
                n=n_items, formulation=r["formulation"], N=r["N"], seed=r["seed"],
                optimal=r["optimal"], gnn_bound=r["gnn_bound"],
                gap_gnn_pct=r["gap_gnn_pct"], subgrad_bound=r["trace_final"],
                gap_subgrad_pct=r["gap_subgrad_pct"],
                t_star=r["t_star"], t_max=r["t_max"],
                censored=(r["t_star"] is None),
            ))
        with out_path.open("a", newline="") as f:
            writer = csv_module.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerows(detail_rows)
        print(f"[CSV détail] {len(detail_rows)} ligne(s) ajoutée(s) à {out_path}"
              f"{' (créé)' if write_header else ' (append)'}")


if __name__ == "__main__":
    main()
