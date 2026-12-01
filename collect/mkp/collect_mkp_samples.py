"""
collect_mkp_samples.py — CC-MKP collection with pure CP pruning + 10 % sampling.

At the end of each B&B (i.e., for each binary call / each epsilon),
only 10 % of the nodes
collected for this instance are kept (+ the root, always kept),
drawn uniformly at random.

Goal: increase inter-instance diversity for the same data budget.
The output format is strictly identical to the C format:
  inst_id, depth, curr_cost, x_mask[n], z_mask[N]  (3 + n + N fields)

Results accumulate in:
  <outdir>_base_s10/instances_n{n}_m{m}_N{N}.txt
  <outdir>_base_s10/nodes_n{n}_m{m}_N{N}.txt
  <outdir>_base_s10/seeds_done_n{n}_m{m}_N{N}.txt

Usage:
  python collect/mkp/collect_mkp_samples.py \\
      --n 10 --m 5 --N 100 --n_instances 200 \\
      --epsilon 0.1 --max_depth 10 \\
      --binary build/solver_bab/bab_mkp_gecode_base_collect \\
      --outdir data/train

Resume an interrupted collection:
  python collect/mkp/collect_mkp_samples.py ... --seed_start 400
"""

import argparse
import os
import random
import subprocess
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from generators.mkp.pisinger import generate_song_tempfile  # noqa: E402


SAMPLE_RATE = 0.10   # fraction of nodes kept per B&B
FAIL_FAST_THRESHOLD = 10  # consecutive failures (binary) before giving up


# ─────────────────────────────────────────────────────────────────────────────
# Helpers fichiers
# ─────────────────────────────────────────────────────────────────────────────

def _count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with open(path) as f:
        return sum(1 for _ in f)


def _append_new_lines(src: Path, dst: Path, lines_before: int) -> int:
    """Copies to dst the lines appended to src since lines_before."""
    if not src.exists():
        return 0
    with open(src) as f:
        all_lines = f.readlines()
    new_lines = all_lines[lines_before:]
    if not new_lines:
        return 0
    with open(dst, "a") as f:
        f.writelines(new_lines)
    return len(new_lines)


def _sample_lines(lines: list[str], rate: float, rng: random.Random) -> list[str]:
    """
    From a list of lines (one complete B&B):
      - Always keeps the root nodes (depth == 0, field index 1).
      - Draws uniformly a fraction `rate` of the non-root nodes (min 0).
    Returns the list of kept lines.
    """
    roots     = [l for l in lines if int(l.split(",", 3)[1]) == 0]
    non_roots = [l for l in lines if int(l.split(",", 3)[1]) != 0]
    k = max(0, round(len(non_roots) * rate))
    sampled_non_roots = rng.sample(non_roots, min(k, len(non_roots))) if k > 0 else []
    return roots + sampled_non_roots


# ─────────────────────────────────────────────────────────────────────────────
# Collection of one instance for all epsilons
# ─────────────────────────────────────────────────────────────────────────────

def collect_instance(tmpfile, epsilons, args):
    solved  = 0
    skipped = 0
    for eps in epsilons:
        cmd = [
            args.binary,
            tmpfile,
            str(eps),
            str(args.time_limit),
            args.outdir_staging,
            str(args.max_depth),
        ]
        result = subprocess.run(cmd, capture_output=not args.verbose, text=True)
        if result.returncode != 0:
            print(f"    ERREUR eps={eps} (code {result.returncode})")
            if not args.verbose and result.stderr:
                print(f"    stderr: {result.stderr.strip()}")
            skipped += 1
        else:
            solved += 1
            if args.verbose:
                for line in (result.stdout or "").splitlines():
                    if "OPTIMAL" in line or "INFEASIBLE" in line or "FEASIBLE" in line:
                        print(f"    eps={eps:.1f}  {line.strip()}")
    return solved, skipped


# ─────────────────────────────────────────────────────────────────────────────
# main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Collecte GNN CC-MKP (CP pur) avec sampling 10 % par B&B.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--n",           type=int,   default=10)
    parser.add_argument("--m",           type=int,   default=5)
    parser.add_argument("--N",           type=int,   default=100)
    parser.add_argument("--alpha",       type=float, default=0.5)
    parser.add_argument("--R",           type=int,   default=1000)
    parser.add_argument("--correlation", type=str,   default="weakly_correlated",
                        choices=["uncorrelated", "weakly_correlated",
                                 "strongly_correlated"])
    parser.add_argument("--epsilon",     nargs="+",  type=float,
                        default=[0.1, 0.2, 0.3])
    parser.add_argument("--n_instances", type=int,   default=100)
    parser.add_argument("--max_depth",   type=int,   default=10)
    parser.add_argument("--seed_start",  type=int,   default=0)
    parser.add_argument("--sample_rate", type=float, default=SAMPLE_RATE,
                        help=f"Fraction de nœuds à conserver par B&B (défaut {SAMPLE_RATE})")
    parser.add_argument("--rng_seed",    type=int,   default=0,
                        help="Graine pour le sampling (défaut 0)")
    parser.add_argument("--time_limit",   type=float, default=-1.0,
                        help="Limite en secondes par B&B (-1 = illimité)")
    parser.add_argument("--binary",      type=str,
                        default="build/solver_bab/bab_mkp_gecode_base_collect")
    parser.add_argument("--outdir",      type=str,   default="data/train")
    parser.add_argument("--verbose",     action="store_true")

    args = parser.parse_args()

    if not os.path.isfile(args.binary):
        print(f"Erreur : binaire introuvable : {args.binary}", file=sys.stderr)
        sys.exit(1)

    rng = random.Random(args.rng_seed)

    # Staging folder (generic files written by the C++ binary)
    # The C++ binary appends _base itself → we pass args.outdir, not staging_dir.
    staging_dir = Path(f"{args.outdir}_base")
    staging_dir.mkdir(parents=True, exist_ok=True)
    args.outdir_staging = args.outdir # the binary writes to {outdir}_base/

    # Final output folder (with sampling)
    outdir = Path(f"{args.outdir}_base_s10")
    outdir.mkdir(parents=True, exist_ok=True)

    # Generic files (staging) — names imposed by the C++ binary, indexed
    # by n ONLY (not by N): see solver_bab/mkp/main_collect_gecode_base.cpp.
    inst_generic  = staging_dir / f"instances_n{args.n}.txt"
    nodes_generic = staging_dir / f"nodes_n{args.n}.txt"

    # Target files _m{m} in the sampled folder
    inst_m    = outdir / f"instances_n{args.n}_m{args.m}_N{args.N}.txt"
    nodes_m   = outdir / f"nodes_n{args.n}_m{args.m}_N{args.N}.txt"
    prog_file = outdir / f"seeds_done_n{args.n}_m{args.m}_N{args.N}.txt"

    done_seeds: set[int] = set()
    if prog_file.exists():
        done_seeds = {int(l.strip()) for l in prog_file.read_text().splitlines() if l.strip()}
        if done_seeds:
            print(f"[reprise] {len(done_seeds)} seeds déjà traitées")

    # --n_instances is a target TOTAL (not "how many to add"): on restart,
    # we only complete what is missing to reach it.
    remaining = max(0, args.n_instances - len(done_seeds))
    todo: list[int] = []
    seed = args.seed_start
    while len(todo) < remaining:
        if seed not in done_seeds:
            todo.append(seed)
        seed += 1

    print("=" * 60)
    print(f"Collecte CC-MKP (CP pur, sampling {args.sample_rate*100:.0f}%) :"
          f" n={args.n}  m={args.m}  N={args.N}")
    print(f"  cible     : {args.n_instances} instances au total"
          + (f"  (seeds {todo[0]}..{todo[-1]})" if todo else ""))
    print(f"  à traiter : {len(todo)}  ({len(done_seeds)} déjà faites)")
    print(f"  epsilon   : {args.epsilon}")
    print(f"  max_depth : {args.max_depth}")
    print(f"  sortie    : {nodes_m.name}  (dans {outdir})")
    print("=" * 60)

    if not todo:
        print("Rien à faire : cible déjà atteinte.")
        return

    solved_total  = 0
    skipped_total = 0
    nodes_seen    = 0
    nodes_kept    = 0
    consecutive_total_failures = 0

    for i, seed in enumerate(todo):
        print(f"\n[{i+1}/{len(todo)}] seed={seed}", flush=True)

        inst_before  = _count_lines(inst_generic)
        nodes_before = _count_lines(nodes_generic)

        tmpfile = generate_song_tempfile(
            args.n, args.m, args.N, seed,
            alpha=args.alpha, R=args.R, correlation=args.correlation,
        )
        try:
            s, k = collect_instance(tmpfile, args.epsilon, args)
            solved_total  += s
            skipped_total += k

            status = f"OK ({s}/{len(args.epsilon)} eps)" if k == 0 else f"{s} OK, {k} ignorés"
            print(f"  -> {status}")

            # Instances: copy as is (all new lines)
            n_inst = _append_new_lines(inst_generic, inst_m, inst_before)

            # Nodes: sampling per epsilon (each slice = one B&B).
            # The root (depth=0) is always kept; 10 % of the rest.
            new_node_lines = []
            if nodes_generic.exists():
                with open(nodes_generic) as f:
                    all_node_lines = f.readlines()
                new_node_lines = all_node_lines[nodes_before:]

            n_eps_solved = s
            if new_node_lines and n_eps_solved > 0:
                # Split into slices by epsilon (the binary writes sequentially)
                chunk_size, rem = divmod(len(new_node_lines), n_eps_solved)
                kept_lines = []
                start = 0
                for eps_idx in range(n_eps_solved):
                    end = start + chunk_size + (1 if eps_idx < rem else 0)
                    chunk = new_node_lines[start:end]
                    kept_lines.extend(_sample_lines(chunk, args.sample_rate, rng))
                    start = end

                with open(nodes_m, "a") as f:
                    f.writelines(kept_lines)

                n_seen = len(new_node_lines)
                n_kept_this = len(kept_lines)
            else:
                n_seen = 0
                n_kept_this = 0

            nodes_seen += n_seen
            nodes_kept += n_kept_this

            print(f"     +{n_inst} instances  |  nœuds: {n_seen} vus → {n_kept_this} conservés")

            # A seed is marked "done" only if ALL epsilons succeeded:
            # a nonzero return code always signals a failure of the binary
            # itself (missing library, crash — never a legitimate CP
            # result, optimal/infeasible both return 0). Marking it done
            # despite the failure would burn the seed without ever collecting its data.
            if k == 0:
                with open(prog_file, "a") as pf:
                    pf.write(f"{seed}\n")
                consecutive_total_failures = 0
            elif s == 0:
                consecutive_total_failures += 1
                if consecutive_total_failures >= FAIL_FAST_THRESHOLD:
                    print(f"\nERREUR : {consecutive_total_failures} échecs consécutifs "
                          f"— binaire probablement cassé, arrêt.", file=sys.stderr)
                    sys.exit(1)
        finally:
            os.unlink(tmpfile)

    print("\n" + "=" * 60)
    print(f"Terminé : {solved_total} collectes réussies, {skipped_total} ignorées")
    print(f"Nœuds   : {nodes_seen} vus → {nodes_kept} conservés"
          f" ({nodes_kept/max(nodes_seen,1)*100:.1f} %)")


if __name__ == "__main__":
    main()
