"""
presolve_box_exact.py — prototype of an EXACT and CERTIFIED replacement of
presolve_min_variance_box (solver_bab/ccpo/ccpo_sld.hpp).

Problem («box» relaxation of one scenario):
    v* = min q'Σq   s.t.  Σ_i q_i = Q,  0 <= q_i <= U          (Σ symmetric positive definite)

Flaw of the existing code: active set without release (a variable fixed at 0/U never comes back),
several fixings per iteration; the final point may even violate Σq = Q. The returned value can
therefore OVERESTIMATE v* -> satisfiable scenarios wrongly discarded (see diag_val_nodes/MANIFEST.md).

Method:
 1. Standard PRIMAL active set (Nocedal & Wright, alg. 16.3): start from a feasible point,
    add ONE blocking constraint at a time, release the constraint with the most
    negative multiplier when the step is full. Converges in a finite number of iterations to the exact optimum
    (strictly convex problem).
 2. DUAL certificate: for all μ ∈ R and α, β >= 0, the dual function
        d(μ,α,β) = μQ - β'U·1 - ¼ w'Σ⁻¹w,   w = μ1 + α - β
    is <= v* (weak duality). It is evaluated with the KKT multipliers of the final point (α, β truncated
    to >= 0). This is the returned value: it CANNOT overestimate v*, even if the active set
    stopped too early or if floating-point arithmetic loses digits; at the optimum it equals v*.
    w'Σ⁻¹w through a Cholesky factorization of Σ (a single factorization per scenario).

API: box_min_certified(Sigma, Q, U) -> (lower, primal, q, info)
   lower  : certified lower bound (to be used for the presolve: discard iff lower > B)
   primal : q'Σq at the final feasible point (upper bound on v*), gap = primal - lower >= 0
"""
from __future__ import annotations

import numpy as np


def _eq_qp_free(S, free, fixed_val, fixed_idx, R):
    """min q_F'S_FF q_F + 2 q_F'S_FX q_X  s.t. 1'q_F = R  ->  (q_F, μ); ∇ = 2Sq = μ on F."""
    M = S[np.ix_(free, free)]
    r = S[np.ix_(free, fixed_idx)] @ fixed_val if len(fixed_idx) else np.zeros(len(free))
    Lc = np.linalg.cholesky(M)
    e = np.linalg.solve(Lc.T, np.linalg.solve(Lc, np.ones(len(free))))
    b = np.linalg.solve(Lc.T, np.linalg.solve(Lc, r))
    mu = 2.0 * (R + b.sum()) / e.sum()
    return mu / 2.0 * e - b


def box_min_certified(S, Q, U, max_iter=None):
    S = np.asarray(S, dtype=np.float64)
    S = 0.5 * (S + S.T)
    n = S.shape[0]
    if Q > n * U + 1e-12 or Q < -1e-12:
        return np.inf, np.inf, None, {"status": "box_infeasible"}
    max_iter = max_iter or 50 * (n + 1)
    # feasible starting point
    q = np.full(n, Q / n)
    # state: 0 = free, 1 = at 0, 2 = at U
    state = np.zeros(n, dtype=np.int8)
    if Q / n > U:  # impossible (exclu ci-dessus) -- garde-fou
        state[:] = 2
    it = 0
    status = "max_iter"
    for it in range(max_iter):
        free = np.where(state == 0)[0]
        fx = np.where(state != 0)[0]
        if len(free) == 0:
            target = q.copy()
        else:
            qF = _eq_qp_free(S, free, q[fx], fx, Q - q[fx].sum())
            target = q.copy()
            target[free] = qF
        p = target - q
        if np.max(np.abs(p)) <= 1e-12 * max(1.0, U):
            # zero step: check the multipliers of the active constraints
            g = 2.0 * S @ q
            mu = g[free].mean() if len(free) else _mu_all_fixed(g, state)
            mult = np.where(state == 1, g - mu, np.where(state == 2, mu - g, 0.0))
            j = int(np.argmin(mult))
            if len(fx) == 0 or mult[j] >= -1e-10 * max(1.0, np.abs(g).max()):
                status = "optimal"
                break
            state[j] = 0  # release ONE constraint (the most violated one)
            continue
        # step towards target: largest t in (0,1] staying within [0,U]
        t, block = 1.0, -1
        for i in np.where(state == 0)[0]:
            if p[i] < 0 and q[i] + p[i] < 0:
                ti = -q[i] / p[i]
                if ti < t:
                    t, block = ti, i
            elif p[i] > 0 and q[i] + p[i] > U:
                ti = (U - q[i]) / p[i]
                if ti < t:
                    t, block = ti, i
        q = q + t * p
        if block >= 0:
            if p[block] < 0:
                q[block] = 0.0; state[block] = 1
            else:
                q[block] = U; state[block] = 2
        q = np.clip(q, 0.0, U)
    primal = float(q @ S @ q)
    lower = dual_value(S, Q, U, q, state)
    return lower, primal, q, {"status": status, "iter": it + 1}


def _mu_all_fixed(g, state):
    # all fixed: μ in the interval [max g_i (at U), min g_i (at 0)]; midpoint
    lo = g[state == 2].max() if (state == 2).any() else -np.inf
    hi = g[state == 1].min() if (state == 1).any() else np.inf
    if np.isfinite(lo) and np.isfinite(hi):
        return 0.5 * (lo + hi)
    return lo if np.isfinite(lo) else hi


def dual_value(S, Q, U, q, state=None):
    """Certified lower bound: maximizes d(μ,α,β) in μ (closed form) with α, β derived from the
    gradient at point q (α_i = (g_i - μ)_+ outside U, β_i = (μ - g_i)_+ at U). Weak duality:
    value <= v* for all μ and α,β >= 0, whatever the quality of q."""
    n = S.shape[0]
    g = 2.0 * S @ q
    Lc = np.linalg.cholesky(S)

    def sinv(v):
        return np.linalg.solve(Lc.T, np.linalg.solve(Lc, v))

    def d(mu):
        # α, β >= 0 chosen at point q (sign of the reduced gradient), then exact dual value
        atU = st == 2
        at0 = st == 1
        alpha = np.where(at0, np.maximum(g - mu, 0.0), 0.0)
        beta = np.where(atU, np.maximum(mu - g, 0.0), 0.0)
        w = mu * np.ones(n) + alpha - beta
        return mu * Q - U * beta.sum() - 0.25 * w @ sinv(w)

    st = state if state is not None else np.where(q <= 1e-12, 1, np.where(q >= U - 1e-12, 2, 0)).astype(np.int8)
    free = st == 0
    # KKT μ: g_i = μ on the free ones; with no free one, any μ in [max_{at U} g, min_{at 0} g] gives α,β >= 0
    # and w = g exactly, so d = q'Σq (certificate without gap).
    mu0 = float(g[free].mean()) if free.any() else float(_mu_all_fixed(g, st))
    best = d(mu0)
    # small 1-D search over μ (d concave in μ for α,β fixed by the rule) -- can only improve the bound
    for scale in (1e-6, 1e-4, 1e-2):
        for s in (-1, 1):
            best = max(best, d(mu0 * (1 + s * scale)))
    return float(best)


def presolve_infeasible_exact(Sigma_dense, Q, U, B, rel_tol=1e-9):
    """Replacement of presolve_infeasible_scenarios: scenario discarded iff certified bound > B."""
    out = np.zeros(len(Sigma_dense), dtype=bool)
    for j, S in enumerate(Sigma_dense):
        lower, *_ = box_min_certified(S, Q, U)
        out[j] = lower > B * (1.0 + rel_tol)
    return out


def presolve_old(S, Q, U):
    """EXACT port of presolve_min_variance_box (C++) -- for comparison."""
    n = S.shape[0]
    fixed = np.zeros(n, int); q = np.zeros(n)
    for _ in range(n + 2):
        fr = np.where(fixed == 0)[0]; fx = np.where(fixed != 0)[0]
        if len(fr) == 0:
            break
        R = Q - q[fx].sum()
        M = S[np.ix_(fr, fr)]
        r = S[np.ix_(fr, fx)] @ q[fx] if len(fx) else np.zeros(len(fr))
        e = np.linalg.solve(M, np.ones(len(fr))); b = np.linalg.solve(M, r)
        mu = 2 * (R + b.sum()) / e.sum()
        viol = False
        for a, i in enumerate(fr):
            qa = mu / 2 * e[a] - b[a]
            if qa < -1e-9:
                fixed[i] = 1; q[i] = 0; viol = True
            elif qa > U + 1e-9:
                fixed[i] = 2; q[i] = U; viol = True
            else:
                q[i] = qa
        if not viol:
            break
    return float(q @ S @ q)
