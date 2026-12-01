"""
recompute_presolve_flags.py — copy of a CCPO dataset with the scenario infeasibility flags recomputed
by the certified EXACT presolve.

The flags of collect_campaign_v2 come from the old presolve (presolve_min_variance_box), which wrongly discards
satisfiable scenarios. We write a NEW folder (never overwriting):
  - instances_n*_N*.txt: each line identical TO THE CHARACTER except the N flag tokens, recomputed by the
    production C++ code (ccpo_presolve_exact::box_min_certified via solver_bab/ccpo/presolve_exact.so, rule
    lower > B·(1+1e-9), identical to presolve_infeasible_scenarios);
  - nodes_n*_N*_feasible.txt: copied as is (curated nodes; they remain feasible, checked by verify_presolve_flags.py);
  - flag_stats.jsonl: per file, old / new flags / false positives / instances affected.
The `opt` field of the instances is kept as is (optimum of the legacy model; not used by training).
The full pools nodes_n*_N*.txt (1.2 GB) are not copied (useless for training, which reads *_feasible).
"""
from __future__ import annotations

import argparse
import ctypes
import json
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "gnn" / "ccpo"))
from ccpo_libs import lib_path  # noqa: E402

SO = lib_path("presolve_exact")
REL_TOL = 1e-9  # = ccpo_presolve_exact::kRelTol
_lib = None


def _cpp():
    global _lib
    if _lib is None:
        _lib = ctypes.CDLL(str(SO))
        P = ctypes.POINTER(ctypes.c_double)
        _lib.ccpo_box_min_certified_c.argtypes = [ctypes.c_int, ctypes.c_double, ctypes.c_double, P, P]
    return _lib


def process_line(line: str):
    """-> (new line, n_old, n_new, n_fp, n_new_not_old, instance_id)."""
    body = line.rstrip("\n")
    t = body.split(",")
    iid, n, N = int(t[0]), int(t[1]), int(t[2])
    Q, U, B = int(t[4]), int(t[6]), float(t[7])
    f0 = 10 + n
    old = np.array([int(x) for x in t[f0:f0 + N]], dtype=bool)
    p = f0 + N
    nt = n * (n + 1) // 2
    lib = _cpp(); P = ctypes.POINTER(ctypes.c_double)
    out = np.zeros(4)
    new = np.zeros(N, dtype=bool)
    for j in range(N):
        S = np.zeros((n, n))
        for _ in range(nt):
            a, b, v = int(t[p]), int(t[p + 1]), float(t[p + 2]); p += 3
            S[a, b] = S[b, a] = v
        S = np.ascontiguousarray(S)
        lib.ccpo_box_min_certified_c(n, float(Q), float(U), S.ctypes.data_as(P), out.ctypes.data_as(P))
        new[j] = out[0] > B * (1.0 + REL_TOL)
    assert p == len(t), (iid, p, len(t))
    t2 = t[:f0] + [str(int(x)) for x in new] + t[f0 + N:]
    # format check: with the old flags, the reconstruction gives back the original line
    assert ",".join(t[:f0] + [str(int(x)) for x in old] + t[f0 + N:]) == body, iid
    return (",".join(t2) + ("\n" if line.endswith("\n") else ""), int(old.sum()), int(new.sum()),
            int((old & ~new).sum()), int((new & ~old).sum()), iid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--procs", type=int, default=32)
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    dst.mkdir(parents=True, exist_ok=False)  # refuse if the folder exists: no overwriting possible
    with Pool(a.procs) as pool, open(dst / "flag_stats.jsonl", "w") as fs:
        for f in sorted(src.glob("instances_n*_N*.txt")):
            tot = dict(file=f.name, n_inst=0, old=0, new=0, fp=0, new_not_old=0, touched=0, touched_ids=[])
            with open(f) as fin, open(dst / f.name, "x") as fout:
                lines = (l for l in fin if l.strip())
                for nl, o, nw, fp, nno, iid in pool.imap(process_line, lines, chunksize=16):
                    fout.write(nl)
                    tot["n_inst"] += 1; tot["old"] += o; tot["new"] += nw; tot["fp"] += fp; tot["new_not_old"] += nno
                    if fp or nno:
                        tot["touched"] += 1; tot["touched_ids"].append(iid)
            fs.write(json.dumps(tot) + "\n"); fs.flush()
            print(f"{f.name}: {tot['n_inst']} inst | drapeaux ancien {tot['old']} -> exact {tot['new']} | "
                  f"faux positifs retirés {tot['fp']} | nouveaux {tot['new_not_old']} | instances touchées {tot['touched']}",
                  flush=True)
    for f in sorted(src.glob("nodes_n*_N*_feasible.txt")):
        shutil.copy2(f, dst / f.name)
    print("copiés :", len(list(dst.glob("nodes_*_feasible.txt"))), "fichiers de nœuds curatés")


if __name__ == "__main__":
    main()
