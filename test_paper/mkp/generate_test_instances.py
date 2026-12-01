#!/usr/bin/env python3
"""
Generates the 120 CC-MKP test instances of the paper (shared by the REF, LD,
LD0 and GNN vs subgradient campaigns).

Grid: n ∈ {15, 20, 25, 30} × N ∈ {100, 500, 1000}, m = 5, seeds 43..52
(10 instances per cell). Same generator as the training collection
(generators/mkp/pisinger.py::generate_song_tempfile: Pisinger instance
weakly_correlated, R = 1000, alpha = 0.5, scenarios of Song et al.).
ε = 0.1 is not in the files: it is a solver parameter.

Generation is deterministic; the expected md5 are in instances_md5.txt
(check: cd <output> && md5sum -c <repository>/test_paper/mkp/instances_md5.txt).

Usage (from the repository root):
  python3 test_paper/mkp/generate_test_instances.py [output_folder]
  (default: test_paper/mkp/instances/)
"""
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from generators.mkp.pisinger import generate_song_tempfile  # noqa: E402

N_VALUES = [15, 20, 25, 30]
N_SCEN_VALUES = [100, 500, 1000]
M = 5
SEEDS = list(range(43, 53))
ALPHA = 0.5
R = 1000
CORRELATION = "weakly_correlated"


def main():
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "instances"
    out_dir.mkdir(parents=True, exist_ok=True)
    n_written = 0
    for n in N_VALUES:
        for N_scen in N_SCEN_VALUES:
            for seed in SEEDS:
                tmp_path = generate_song_tempfile(
                    n, M, N_scen, seed, alpha=ALPHA, R=R, correlation=CORRELATION,
                )
                shutil.move(tmp_path, out_dir / f"instance_n{n}_m{M}_N{N_scen}_seed{seed}.txt")
                n_written += 1
    print(f"{n_written} instances écrites dans {out_dir}")


if __name__ == "__main__":
    main()
