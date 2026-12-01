"""
ccpo_bruteforce.py — Exhaustive enumeration of the assignments of the free variables of a CCPO node.

Used to prove that a subtree is (in)feasible (find_infeasible_nodes.py,
collect/ccpo/build_extra_feasible_nodes.py) on small nodes.
"""
from __future__ import annotations

import numpy as np


def gen_free(nf, Q_res, k_res, Lo, Up, cap):
    """All assignments of the free variables (Σ = Q_res, ≤ k_res active, values {0}∪[Lo,Up])."""
    out = []

    def rec(i, rem, act, cur):
        if len(out) > cap:
            return
        if i == nf:
            if rem == 0:
                out.append(tuple(cur))
            return
        # pruning: the remainder must be reachable
        left = nf - i
        if rem > min(left, k_res - act) * Up:
            return
        rec(i + 1, rem, act, cur + [0])
        if act < k_res:
            for v in range(Lo, min(Up, rem) + 1):
                rec(i + 1, rem - v, act + 1, cur + [v])
    rec(0, Q_res, 0, [])
    if len(out) > cap:
        return None
    return np.array(out, dtype=np.float64).reshape(-1, nf)
