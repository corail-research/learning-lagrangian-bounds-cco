# Learning Lagrangian bounds for chance-constrained combinatorial problems

Code for learning Lagrangian dual bounds with graph neural networks (GNNs) and using them
inside an exact branch-and-bound (Gecode), on two chance-constrained problems:

- **CCMKP**: chance-constrained multidimensional knapsack (scenario-based, linear constraints);
- **CCPO**: chance-constrained portfolio optimisation with quadratic (variance) risk constraints per scenario.

For each problem, the bound is a scenario Lagrangian decomposition. At every node of the
B&B, the GNN predicts the multipliers λ, and the bound is evaluated once at these multipliers:
in the experiments of the paper, no subgradient iteration is run during search. Subgradient
optimization (solver mode `sld`) is only used offline, for the reference multipliers of the
supervised warm-up and for the root comparison of `test_paper/*/gnn_vs_subgrad/`.

The code and the campaign directories use the following names for the three compared methods:

| Code | Paper | Description |
|---|---|---|
| **REF** | `CP` | B&B without Lagrangian bound |
| **LD0** | `CP+LD` | same B&B with the decomposition bound evaluated at λ = 0 |
| **LD** | `CP+LD+Learning` | same B&B with the bound evaluated at the multipliers predicted by the GNN |

In the source code, classes and functions of the decomposition bound carry the prefix `LD` / `ld`
(`MKPSpaceLD`, `ld_solver.cpp`, `ccpo_ld.hpp`, …). The solver mode that runs the subgradient method is still
called `sld`, and the CCMKP campaign and model folders keep the name `sld/`, so that the commands and the
versioned results of the paper are unchanged.

## Repository layout

```
.
├── env/                  # environment: module list, GPU runtime paths (Trillium / Alliance clusters)
├── solver_generic/       # LD subgradient solver (C++), MKP subproblems,
│                         #   CCPO Lagrangian bound (θ / ζ subproblems, exact presolve, SCIP for ζ)
├── solver_bab/           # Gecode branch-and-bound with Lagrangian bounds
│   ├── mkp/              #   CCMKP: LD bound, GNN inference (LibTorch), node collector
│   ├── ccpo/             #   CCPO: REF / subgradient / FEAS B&B, batched LD / LD0, GNN inference, node collector
│   └── nvshmem_stub/     #   stub library needed by LibTorch 2.13 CUDA on clusters without NVSHMEM
├── generators/           # instance generators
│   ├── mkp/              #   CCMKP: Pisinger instances + Song et al. scenarios
│   └── ccpo/             #   CCPO: mother instance, scenarios, discretisation, writers + tests
├── collect/              # B&B nodes used as GNN training data (C++ collectors in solver_bab/)
│   ├── mkp/              #   CCMKP: collection with 10 % node sampling
│   └── ccpo/             #   CCPO: collection, curation, exact presolve flags, extra feasible nodes
├── gnn/                  # GNNs predicting λ: training and TorchScript export
│   ├── mkp/              #   CCMKP. B&B binaries must run from the repository root:
│   │                     #   they call gnn/mkp/*_scriptable*.py to export a checkpoint the first time
│   └── ccpo/             #   CCPO, with export validation and tests
├── models/               # trained models used in the paper (mkp/sld, ccpo)
└── test_paper/           # experimental campaigns of the paper (scripts + aggregated results)
    ├── mkp/
    └── ccpo/
```

## Dependencies

| Component | Version used | Used by |
|---|---|---|
| GCC | 12.3 | all C++ |
| CMake | ≥ 3.27 | build |
| Gecode | 6.2.0 | B&B solvers |
| OR-Tools | 9.6.2534 | `solver_generic` |
| SCIP | 9.0.0 (shared library, module `scipoptsuite/9.0.0`) | CCPO ζ subproblems |
| LibTorch | 2.13.0 (CPU, or CUDA 12.6) | GNN inference inside the B&B (C++) |
| CUDA / cuDNN | 12.6 / 9.10 | GPU inference |
| Python | 3.11 | training, data collection, analysis |
| PyTorch | 2.14.0 | training and TorchScript export (Python) |

Python packages are listed in `requirements.txt`. PyTorch and LibTorch are used separately:
the Python package trains the GNNs and exports them to TorchScript, and the B&B binaries link
the standalone LibTorch distribution (not the pip package) to load these exports. The two
versions do not have to match: the sanity checks (`test_paper/*/sanity_check.sh`) export with
torch 2.14.0 and run the B&B with LibTorch 2.13.0.

Gecode, OR-Tools and LibTorch are expected under `external/` (not versioned):

```
external/gecode/           # Gecode 6.2.0 install prefix
external/ortools/          # OR-Tools 9.6.2534 install prefix
external/libtorch/         # LibTorch 2.13.0 CPU
external/libtorch-cuda/    # LibTorch 2.13.0 + CUDA 12.6
```

## Building

```bash
source env/modules_trillium.sh
module load cuda/12.6 cudnn/9.10.0.56      # only for a CUDA build
cmake -S . -B build -DGNN_DEVICE=cuda      # or cpu (default)
cmake --build build -j
```

## Environment (Trillium)

```bash
source env/modules_trillium.sh            # compilers, SCIP, Python
python -m venv ~/venvs/cccp && source ~/venvs/cccp/bin/activate
pip install --no-index -r requirements.txt
source env/setup_gpu_env.sh               # before running a CUDA-linked B&B binary
```

## Reproducing the experiments

The campaign scripts under `test_paper/` and the CCPO scripts target Trillium. The CCMKP
collection and training scripts (`collect/mkp/run_collect_mkp.sh`, `gnn/mkp/run_train_*.sh`) use
per-core SLURM requests (`--cpus-per-task`, `--mem`, `--gres=gpu:h100:1`) and were written for
Rorqual, where the CCMKP model of the paper was trained; on Trillium, request whole CPU nodes
or `--gpus-per-node=1` instead.

Each campaign directory under `test_paper/` has its own README describing the instance grid,
the SLURM scripts, the exact settings and how results are aggregated into the paper tables.

## License

MIT, see [LICENSE](LICENSE). Gecode, OR-Tools, SCIP and LibTorch keep their own licenses.
