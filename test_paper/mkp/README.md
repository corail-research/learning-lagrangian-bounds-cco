# CCMKP experiments

All CCMKP experiments of the paper share one set of 120 test instances and one result
format. Scripts are SLURM job scripts written for Trillium (Alliance); adapt `--account`
and the GPU request to another cluster.

```
test_paper/mkp/
├── generate_test_instances.py   # the 120 test instances (deterministic)
├── instances_list.txt           # one line per instance: n N m seed file (array task i = line i)
├── instances_md5.txt            # md5 of the instances used in the paper
├── parse_result.py              # solver log -> one CSV line (all campaigns)
├── aggregate_results.sh         # per-instance CSVs -> one CSV with header
├── sanity_check.sh              # 4 modes on one instance, compared with the paper results
├── sld/                         # REF and LD (campaign folder name kept from the code history)
├── lambda0/                     # LD0: decomposition bound evaluated at λ = 0
└── gnn_vs_subgrad/              # root bound: one GNN forward vs t subgradient iterations
```

## Test instances

n ∈ {15, 20, 25, 30} items × N ∈ {100, 500, 1000} scenarios, m = 5 constraints,
seeds 43–52 (10 instances per cell). Same generator as the training data
(`generators/mkp/pisinger.py`: Pisinger weakly correlated, R = 1000,
α = 0.5, Song et al. scenarios). ε = 0.1 is a solver parameter.

```bash
python3 test_paper/mkp/generate_test_instances.py          # -> test_paper/mkp/instances/ (not versioned)
(cd test_paper/mkp/instances && md5sum -c --quiet ../instances_md5.txt)
```

## Before running

1. Build with CUDA (see the top-level README) and generate the instances.
2. From the repository root, on a login node, with the Python venv:
   ```bash
   bash test_paper/mkp/sanity_check.sh
   ```
   This solves n = 15, N = 100, seed 43 with REF, LD and LD0 (about 20 s on CPU) and checks
   status, optimum and node count against the paper results. The first GNN call also exports
   the model to TorchScript next to its checkpoint (`models/mkp/sld/*scripted*.pt`): this needs
   torch and write access to the repository, which compute nodes on Trillium do not have
   (`/project` is read-only there).
3. Submit from the repository root (`SLURM_SUBMIT_DIR` locates the repository; binaries must
   run from there). Outputs go to `$OUT_DIR`, by default `$SCRATCH/test_paper_mkp/<campaign>/`
   (`logs/` with full solver output, `results/` with one CSV per instance). Copy `results/`
   into the matching folder below to update the versioned results.

## Campaigns

Common B&B settings: ε = 0.1, depth-first search, no solver time limit (the 24 h SLURM wall
is the only limit, except LD0: 23 h 50 in the solver), 4 OpenMP threads. LD runs (`gnn_batched`)
evaluate nodes in buckets of K = 64 on one GPU and run no subgradient iteration (the
T_root / T_node arguments of the scripts are ignored in this mode). ζ is solved exactly by a B&B
whose pruning bound is the fractional bound of a surrogate constraint.

| Folder | Script | Method | Hardware (paper) | Results |
|---|---|---|---|---|
| `sld/` | `run_ref_array.sh` | REF: Gecode B&B without Lagrangian bound | 1/4 GPU node (4 cores) | `ref_*.csv`: 111/120 optimal (105 on Trillium, 6 on Rorqual, see notes); the other 9 runs (n = 30, N = 1000) reached the 24 h wall |
| `sld/` | `run_gnn_array.sh` | LD: decomposition bound at the multipliers predicted by the GNN | 4 cores + H100 | `gnn_*.csv`: 120/120 optimal |
| `lambda0/` | `run_lambda0_nodepack.sh` | LD0: same as LD, λ = 0 at every node (`GNN_ZERO_LAMBDA=1`, no GNN call) | full CPU nodes, 48 instances × 4 cores | 116 optimal, 4 feasible at the time limit (n = 30, N = 1000) |
| `gnn_vs_subgrad/` | `run_gnn_vs_subgrad_n15.sh`, `run_gnn_vs_subgrad_multi_n.sh` | root bound from one GNN forward vs cold-start subgradient (t*) | 4 cores + H100 | `results_gnn_vs_subgrad_*.csv`, `latex_data/` |

Notes:
- REF: the Trillium array covered the first 105 instances. The six other solved REF runs (n = 30:
  N = 500 seeds 48–52, N = 1000 seed 52) come from an earlier REF campaign on the same instances on
  the Rorqual cluster (24 h wall), where the 9 remaining n = 30, N = 1000 runs reached the wall. On the 105 instances run on both clusters, REF explores identical trees, and the
  Rorqual / Trillium time ratio has a median of 1.005 (0.994 to 1.114 over the runs longer than 60 s).
- LD0 runs on CPU only. Node counts and gaps compare directly with LD; times compare up to the
  CPU generation (EPYC 9655 vs EPYC 9654 on GPU nodes).

### Result format

One CSV line per instance (`parse_result.py --header` for the column names): instance
(n, N, m, seed), mode, status, objective, greedy value, nodes, fails, incumbent improvements,
total and B&B times, bound-time breakdown (graph build, GNN forward, ζ), first-level bound and root
gap, bucket statistics, GPU model and K. Aggregate a folder with:

```bash
bash test_paper/mkp/aggregate_results.sh test_paper/mkp/sld/results gnn_ > ld_sld.csv
```

The versioned CSVs were re-parsed from the original logs with the current `parse_result.py`
(identical values; `gpu_model` and `K` filled in everywhere).

### GNN vs subgradient (t*)

- n = 15: the subgradient runs to convergence (T_root = 3000) and logs its trace;
  `parse_gnn_vs_subgrad.py` computes t* = min{t : bound(t) ≤ GNN bound}.
- n = 20, 25, 30: the subgradient stops as soon as it beats the GNN bound
  (`GNN_COMPARE_BOUND`, cap 300 iterations), so t* is the number of iterations run.
- Post-processing, from the repository root:
  ```bash
  P=test_paper/mkp/gnn_vs_subgrad
  python3 $P/parse_gnn_vs_subgrad.py $SCRATCH/test_paper_mkp/gnn_vs_subgrad_n15 15 \
      --csv=$P/results_gnn_vs_subgrad_summary.csv --detail-csv=$P/results_gnn_vs_subgrad_detail.csv
  for n in 20 25 30; do
    python3 $P/parse_gnn_vs_subgrad.py $SCRATCH/test_paper_mkp/gnn_vs_subgrad_multin $n \
        --csv=$P/results_gnn_vs_subgrad_summary.csv --detail-csv=$P/results_gnn_vs_subgrad_detail.csv
  done
  python3 $P/extract_time_vs_tstar.py      # -> latex_data/time_vs_tstar_*.csv
  ```
  `parse_gnn_vs_subgrad.py` appends to its CSVs: remove them first to rebuild from scratch.
  Gaps use the optimum proven by REF, or by LD for the instances REF did not solve.
- `latex_data/time_vs_tstar_sld.csv` holds the medians per (n, N) used for the t* figure of the paper.
