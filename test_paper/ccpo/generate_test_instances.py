#!/usr/bin/env python3
"""
Generates the 120 CCPO test instances of the paper (LD and LD0 campaigns).

Grid: n ∈ {8, 10, 12, 15} × N ∈ {100, 500, 1000}, 10 feasible instances per cell,
listed in instances_list.txt (n N idx seed certificate). Each instance is produced by
generators/ccpo/gen_test_episode.py (same generator as the training data, disjoint
seeds: seed = 7e9 + 100000 n + 1000 N + idx). The choice of the retained indices is
documented in selection/.

Generation is deterministic; the expected md5 of instance.txt and scenarios.txt (the two
files read by the solver) are in instances_md5.txt
(check: cd <output> && md5sum -c <repository>/test_paper/ccpo/instances_md5.txt).

Usage (from the repository root):
  python3 test_paper/ccpo/generate_test_instances.py [output_folder]
  (default: test_paper/ccpo/instances/; instance i -> n<n>_N<N>/i<idx>/ep_000000)
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
GEN = REPO / "generators" / "ccpo" / "gen_test_episode.py"


def main():
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "instances"
    n_written = 0
    for line in (HERE / "instances_list.txt").read_text().split("\n"):
        if not line.strip():
            continue
        n, N, idx, seed, _cert = line.split()
        dst = out_dir / f"n{n}_N{N}" / f"i{idx}"
        subprocess.run([sys.executable, str(GEN), n, N, idx, str(dst)], check=True, stdout=subprocess.DEVNULL)
        n_written += 1
    print(f"{n_written} instances écrites dans {out_dir}")


if __name__ == "__main__":
    main()
