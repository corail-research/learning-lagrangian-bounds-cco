#!/usr/bin/env python3
"""
extract_time_vs_tstar.py — MKP, SLD bound: for each (n, N), number of subgradient iterations t* needed
to beat the root-only GNN bound, and comparison of the GNN inference time with the run time of these t* iterations.

Sources:
  - t*, censoring, t_max: results_gnn_vs_subgrad_detail.csv (parse_gnn_vs_subgrad.py).
  - GNN time: logs gnn_root_<tag>.log, depth-1 line of the table « utilité de la borne par profondeur » (ms/node) =
    duration of ONE GNN bound call at the root (graph construction + forward + evaluation of L(λ)), TorchScript warm-up
    excluded. (« Temps borne root » cannot be used in these logs: printed with std::fixed and 1 decimal -> « 0.0 s ».)
    The forward alone is also read (« Inférence pure (forward) », cumulated over the 2 calls at depth 1 -> /2).
  - subgradient time: logs subgrad_<tag>.stdout.log, « Temps borne root » = duration of the root cold start (last direct child,
    same block as the trace kept for t*):
      * n=20..30 (run_gnn_vs_subgrad_multi_n.sh, early stop GNN_COMPARE_BOUND): exactly t* iterations
        (t_max = t* if resolved; if censored, t_max = 300 iterations -> lower-bound time);
      * n=15 (run_gnn_vs_subgrad_n15.sh, full trace until convergence, t_max iterations): time(t*) = root time * t*/t_max
        (cost per iteration assumed constant).
  Log folders: $SCRATCH/test_paper_mkp/gnn_vs_subgrad_{n15,multin}/logs (OUT_DIR of the launch scripts),
  can be changed through LOGS_N15 / LOGS_MULTIN. The logs of the campaign of the paper carry the old formulation name
  (v1ld = sld): both are accepted.

Outputs: latex_data/time_vs_tstar_detail.csv (per instance) and latex_data/time_vs_tstar_sld.csv (medians per (n, N), pgfplots).
Medians with right censoring: a censored run counts as +inf; if the median falls on a censored run, it is reported as a lower bound
(column *_lb = 1). Usage: python3 extract_time_vs_tstar.py
"""
import csv
import math
import os
import re
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
DETAIL = HERE / "results_gnn_vs_subgrad_detail.csv"
_OUT = Path(os.environ.get("SCRATCH", "runs")) / "test_paper_mkp"
LOGDIRS = {15: Path(os.environ.get("LOGS_N15", _OUT / "gnn_vs_subgrad_n15" / "logs"))}
LOGDIRS.update({n: Path(os.environ.get("LOGS_MULTIN", _OUT / "gnn_vs_subgrad_multin" / "logs")) for n in (20, 25, 30)})
OLD = {"sld": "v1ld"}

DEPTH1_RE = re.compile(r"^\s+1\s+\d+\s+\d+\s+\d+\s+\S+%\s+\S+%\s+([0-9.]+)\s", re.M)
FORWARD_RE = re.compile(r"Inférence pure \(forward\)\s*:\s*([0-9.eE+-]+) s")
ROOT_T_RE = re.compile(r"Temps borne root\s*:\s*([0-9.eE+-]+) s")


def find(path_glob_dir, names):
    for nm in names:
        p = path_glob_dir / nm
        if p.exists():
            return p
    return None


def median_censored(vals):
    """vals: list of (value, censored). Returns (median, lower bound?)."""
    s = sorted(vals, key=lambda x: (x[1], x[0]))   # censored runs (+inf) at the end
    k = len(s)
    lo, hi = s[(k - 1) // 2], s[k // 2]
    if hi[1]:   # the median hits a censored run -> lower bound (finite value of the censored run = iterations/time already run)
        return (statistics.median([lo[0], hi[0]]) if not lo[1] else lo[0]), 1
    return statistics.median([lo[0], hi[0]]), 0


rows = []
with open(DETAIL) as fh:
    for r in csv.DictReader(fh):
        n, N, seed, form = int(r["n"]), int(r["N"]), int(r["seed"]), r["formulation"]
        d = LOGDIRS[n]
        tag_new, tag_old = f"n{n}_N{N}_seed{seed}_{form}", f"n{n}_N{N}_seed{seed}_{OLD[form]}"
        g = find(d, [f"gnn_root_{tag_new}.log", f"gnn_root_{tag_old}.log"])
        s = find(d, [f"subgrad_{tag_new}.stdout.log", f"subgrad_{tag_old}.stdout.log", f"subgrad_{tag_new}.log", f"subgrad_{tag_old}.log"])
        if g is None or s is None:
            print(f"[manquant] {tag_new} gnn={g} subgrad={s}")
            continue
        gt, st_ = g.read_text(errors="replace"), s.read_text(errors="replace")
        m1, mf, mr = DEPTH1_RE.search(gt), FORWARD_RE.search(gt), ROOT_T_RE.search(st_)
        if not (m1 and mf and mr):
            print(f"[illisible] {tag_new} depth1={bool(m1)} forward={bool(mf)} root={bool(mr)}")
            continue
        censored = r["censored"] == "True"
        t_max = int(r["t_max"])
        t_star = t_max if censored else int(r["t_star"])
        t_root = float(mr.group(1))
        t_sub = t_root if n != 15 else t_root * t_star / t_max
        rows.append(dict(n=n, formulation=form, N=N, seed=seed, t_star=t_star, censored=int(censored), t_max=t_max,
                         gnn_time_s=float(m1.group(1)) / 1e3, gnn_forward_s=float(mf.group(1)) / 2,
                         subgrad_root_time_s=t_root, subgrad_time_tstar_s=t_sub))

out = HERE / "latex_data"
with open(out / "time_vs_tstar_detail.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

for form in ("sld",):
    agg = []
    for n in (15, 20, 25, 30):
        for N in (100, 500, 1000):
            rs = [r for r in rows if r["formulation"] == form and r["n"] == n and r["N"] == N]
            if not rs:
                continue
            ts, ts_lb = median_censored([(r["t_star"], r["censored"]) for r in rs])
            tt, tt_lb = median_censored([(r["subgrad_time_tstar_s"], r["censored"]) for r in rs])
            gnn = statistics.median(r["gnn_time_s"] for r in rs)
            agg.append(dict(n=n, N=N, t_star_median=ts, t_star_lb=ts_lb, n_resolved=sum(1 - r["censored"] for r in rs), n_total=len(rs),
                            subgrad_time_median_s=tt, subgrad_time_lb=tt_lb, gnn_time_median_s=gnn,
                            gnn_forward_median_s=statistics.median(r["gnn_forward_s"] for r in rs), speedup=tt / gnn))
    with open(out / f"time_vs_tstar_{form}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(agg[0])); w.writeheader(); w.writerows(agg)
    print(f"\n== {form.upper()}")
    print(f"{'n':>3} {'N':>5} {'t*':>8} {'res':>6} {'t_sub(s)':>10} {'t_gnn(s)':>9} {'fwd(s)':>8} {'ratio':>7}")
    for a in agg:
        print(f"{a['n']:>3} {a['N']:>5} {('≥' if a['t_star_lb'] else '') + format(a['t_star_median'], 'g'):>8} "
              f"{a['n_resolved']:>2}/{a['n_total']:<3} {('≥' if a['subgrad_time_lb'] else '') + format(a['subgrad_time_median_s'], '.3g'):>10} "
              f"{a['gnn_time_median_s']:>9.3g} {a['gnn_forward_median_s']:>8.3g} {a['speedup']:>7.1f}")
print(f"\n{len(rows)} instances -> {out}/time_vs_tstar_*.csv")
