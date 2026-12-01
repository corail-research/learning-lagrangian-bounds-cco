"""
ccpo_lagrangian_autograd.py — custom torch.autograd.Function for the CCPO L(λ).

Wraps evaluate_ccpo_lagrangian_c (solver_generic/ccpo/ccpo_lagrangian_bind.cpp,
compiled to a .so, called through ctypes -- same pattern as solver_bab/mkp/bnb_solver.cpp on the
MKP side) through the envelope theorem: forward = C++ call (computes L(λ) AND the
exact subgradient in a single pass -- see evaluate_ccpo_lagrangian in
ccpo_ld.hpp); backward = returns this subgradient directly (no
automatic differentiation through theta_solve/zeta_solve, both
non-differentiable combinatorial code).

Soundness: L(λ) is a VALID upper bound on the optimal value for
ANY real λ (weak duality) -- a GNN proposing anything can never produce an
invalid bound, only its TIGHTNESS depends on the quality of λ. This is exactly what
allows training a network to MINIMIZE L(λ) directly as a loss, without
external labels (see train_ccpo_gnn.py).
"""

from __future__ import annotations

import ctypes
import os

import numpy as np
import torch

import sys  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ccpo_libs import lib_path  # noqa: E402

_LIB_PATH = os.environ.get("CCPO_LAGRANGIAN_SO") or str(lib_path("ccpo_lagrangian"))
_LIB = ctypes.CDLL(os.path.abspath(_LIB_PATH))
_LIB.evaluate_ccpo_lagrangian_c.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_double),  # cost_base
    ctypes.POINTER(ctypes.c_double),  # Sigma
    ctypes.POINTER(ctypes.c_double),  # B_vec
    ctypes.POINTER(ctypes.c_uint8),   # infeasible_scenario
    ctypes.POINTER(ctypes.c_double),  # lambda
    ctypes.POINTER(ctypes.c_int),     # order
    ctypes.POINTER(ctypes.c_double),  # R_ext -- fixed×free cross-term correction
    ctypes.POINTER(ctypes.c_double),  # subgrad_out
    ctypes.POINTER(ctypes.c_double),  # L_out
    ctypes.POINTER(ctypes.c_uint8),   # feasible_out
]
_LIB.evaluate_ccpo_lagrangian_c.restype = None

_LIB.evaluate_ccpo_lagrangian_omp_c.argtypes = _LIB.evaluate_ccpo_lagrangian_c.argtypes
_LIB.evaluate_ccpo_lagrangian_omp_c.restype = None

_LIB.ccpo_omp_set_num_threads.argtypes = [ctypes.c_int]
_LIB.ccpo_omp_set_num_threads.restype = None

_LIB.ccpo_omp_diag.argtypes = []
_LIB.ccpo_omp_diag.restype = None


def ccpo_omp_diag() -> None:
    _LIB.ccpo_omp_diag()


_LIB.ccpo_zeta_timing_diag_c.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_double),  # cost_base
    ctypes.POINTER(ctypes.c_double),  # Sigma
    ctypes.POINTER(ctypes.c_double),  # B_vec
    ctypes.POINTER(ctypes.c_uint8),   # infeasible_scenario
    ctypes.POINTER(ctypes.c_double),  # lambda
    ctypes.POINTER(ctypes.c_int),     # order
    ctypes.POINTER(ctypes.c_double),  # R_ext
    ctypes.POINTER(ctypes.c_double),  # t_ms_out
]
_LIB.ccpo_zeta_timing_diag_c.restype = None


def ccpo_zeta_timing_diag(
    n: int, N: int, k: int, Q: int, L: int, U: int,
    cost_base: np.ndarray, Sigma: np.ndarray, B_vec: np.ndarray,
    infeasible_scenario: np.ndarray, lam: np.ndarray, order: np.ndarray,
    R_ext: np.ndarray | None = None,
) -> np.ndarray:
    """DIAGNOSTIC: individual time (ms) of each zeta_solve(j), j=0..N-1
    (sequential). Tests the distribution of the cost across scenarios (stragglers?)."""
    cost_base = np.ascontiguousarray(cost_base, dtype=np.float64)
    Sigma = np.ascontiguousarray(Sigma, dtype=np.float64)
    B_vec = np.ascontiguousarray(B_vec, dtype=np.float64)
    infeasible_u8 = np.ascontiguousarray(infeasible_scenario, dtype=np.uint8)
    lam = np.ascontiguousarray(lam, dtype=np.float64)
    order_i32 = np.ascontiguousarray(order, dtype=np.int32)
    if R_ext is None:
        R_ext = np.zeros((N, n), dtype=np.float64)
    R_ext = np.ascontiguousarray(R_ext, dtype=np.float64)
    t_ms_out = np.zeros(N, dtype=np.float64)
    _LIB.ccpo_zeta_timing_diag_c(
        n, N, k, Q, L, U,
        _dptr(cost_base), _dptr(Sigma), _dptr(B_vec),
        infeasible_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        _dptr(lam),
        order_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        _dptr(R_ext),
        _dptr(t_ms_out),
    )
    return t_ms_out


_LIB.ccpo_zeta_omp_timeline_diag_c.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_double),  # cost_base
    ctypes.POINTER(ctypes.c_double),  # Sigma
    ctypes.POINTER(ctypes.c_double),  # B_vec
    ctypes.POINTER(ctypes.c_uint8),   # infeasible_scenario
    ctypes.POINTER(ctypes.c_double),  # lambda
    ctypes.POINTER(ctypes.c_int),     # order
    ctypes.POINTER(ctypes.c_double),  # R_ext
]
_LIB.ccpo_zeta_omp_timeline_diag_c.restype = None


def ccpo_zeta_omp_timeline_diag(
    n: int, N: int, k: int, Q: int, L: int, U: int,
    cost_base: np.ndarray, Sigma: np.ndarray, B_vec: np.ndarray,
    infeasible_scenario: np.ndarray, lam: np.ndarray, order: np.ndarray,
    R_ext: np.ndarray | None = None,
) -> None:
    """DIAGNOSTIC: prints on stderr the timeline (thread id, t0, t1) of
    each zeta_solve(j) INSIDE the actual OpenMP loop -- reveals whether the
    threads overlap (true parallelism) or run serially."""
    cost_base = np.ascontiguousarray(cost_base, dtype=np.float64)
    Sigma = np.ascontiguousarray(Sigma, dtype=np.float64)
    B_vec = np.ascontiguousarray(B_vec, dtype=np.float64)
    infeasible_u8 = np.ascontiguousarray(infeasible_scenario, dtype=np.uint8)
    lam = np.ascontiguousarray(lam, dtype=np.float64)
    order_i32 = np.ascontiguousarray(order, dtype=np.int32)
    if R_ext is None:
        R_ext = np.zeros((N, n), dtype=np.float64)
    R_ext = np.ascontiguousarray(R_ext, dtype=np.float64)
    _LIB.ccpo_zeta_omp_timeline_diag_c(
        n, N, k, Q, L, U,
        _dptr(cost_base), _dptr(Sigma), _dptr(B_vec),
        infeasible_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        _dptr(lam),
        order_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        _dptr(R_ext),
    )


def ccpo_omp_set_num_threads(n: int) -> None:
    """To be called AFTER import torch if torch.set_num_threads() has been called
    in this process -- torch overrides omp_set_num_threads() globally at the
    libgomp level (shared by the whole process), which silently neutralizes
    OMP_NUM_THREADS for ccpo_lagrangian.so too (see the comment on ccpo_lagrangian_bind.cpp::ccpo_omp_set_num_threads)."""
    _LIB.ccpo_omp_set_num_threads(int(n))

_LIB.solve_ccpo_ld_c.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_double),  # cost_base
    ctypes.POINTER(ctypes.c_double),  # Sigma
    ctypes.POINTER(ctypes.c_double),  # B_vec
    ctypes.POINTER(ctypes.c_uint8),   # infeasible_scenario
    ctypes.POINTER(ctypes.c_double),  # R_ext
    ctypes.POINTER(ctypes.c_double),  # lambda_init
    ctypes.c_int,                     # T
    ctypes.c_double,                  # rel_tol
    ctypes.c_int,                     # tol_window
    ctypes.POINTER(ctypes.c_double),  # lambda_star_out
    ctypes.POINTER(ctypes.c_double),  # L_out
    ctypes.POINTER(ctypes.c_uint8),   # feasible_out
]
_LIB.solve_ccpo_ld_c.restype = None


def _dptr(a: np.ndarray):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def evaluate_ccpo_lagrangian_raw(
    n: int, N: int, k: int, Q: int, L: int, U: int, min_feas: int,
    cost_base: np.ndarray,
    Sigma: np.ndarray,
    B_vec: np.ndarray,
    infeasible_scenario: np.ndarray,
    lam: np.ndarray,
    order: np.ndarray,
    R_ext: np.ndarray | None = None,
    omp_threads: int = 0,
) -> tuple[float, np.ndarray, bool]:
    """omp_threads > 0: scenario loop parallelized with OpenMP
    (evaluate_ccpo_lagrangian_omp_c, results bit-identical to the
    sequential version). The number of threads is set IN the calling
    thread (OpenMP ICV per host thread: an omp_set_num_threads done from
    the main thread does not apply to the ThreadPoolExecutor threads).

    Direct call (numpy in, numpy out) -- no torch here, see CCPOLagrangian for autograd use.

    R_ext: (N,n) -- external linear correction per scenario (fixed×free
    cross term, see ccpo_ld.hpp "FIX -- cross term"). None or omitted =
    zeros, valid ONLY for a ROOT subproblem (no variable
    fixed by the enclosing tree) -- for an actual residual node, the caller
    MUST provide the R_ext computed on the C++ side (more()) or rebuilt
    identically on the Python side (see ccpo_graph.CCPOResidualInstance.R_ext)."""
    cost_base = np.ascontiguousarray(cost_base, dtype=np.float64)
    Sigma = np.ascontiguousarray(Sigma, dtype=np.float64)
    B_vec = np.ascontiguousarray(B_vec, dtype=np.float64)
    infeasible_u8 = np.ascontiguousarray(infeasible_scenario, dtype=np.uint8)
    lam = np.ascontiguousarray(lam, dtype=np.float64)
    order_i32 = np.ascontiguousarray(order, dtype=np.int32)
    if R_ext is None:
        R_ext = np.zeros((N, n), dtype=np.float64)
    R_ext = np.ascontiguousarray(R_ext, dtype=np.float64)

    subgrad_out = np.zeros((N, n), dtype=np.float64)
    L_out = np.zeros(1, dtype=np.float64)
    feasible_out = np.zeros(1, dtype=np.uint8)

    if omp_threads > 0:
        _LIB.ccpo_omp_set_num_threads(int(omp_threads))
        fn = _LIB.evaluate_ccpo_lagrangian_omp_c
    else:
        fn = _LIB.evaluate_ccpo_lagrangian_c
    fn(
        n, N, k, Q, L, U, min_feas,
        _dptr(cost_base), _dptr(Sigma), _dptr(B_vec),
        infeasible_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        _dptr(lam),
        order_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        _dptr(R_ext),
        _dptr(subgrad_out), _dptr(L_out),
        feasible_out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    )
    return float(L_out[0]), subgrad_out, bool(feasible_out[0])


def evaluate_ccpo_lagrangian_omp_raw(
    n: int, N: int, k: int, Q: int, L: int, U: int, min_feas: int,
    cost_base: np.ndarray,
    Sigma: np.ndarray,
    B_vec: np.ndarray,
    infeasible_scenario: np.ndarray,
    lam: np.ndarray,
    order: np.ndarray,
    R_ext: np.ndarray | None = None,
) -> tuple[float, np.ndarray, bool]:
    """IDENTICAL to evaluate_ccpo_lagrangian_raw (same contract), but calls
    evaluate_ccpo_lagrangian_omp_c (scenario loop parallelized with OpenMP, see
    ccpo_ld.hpp) -- to test correctness (must return EXACTLY the
    same L/subgrad/feasible as the sequential version, no numerical
    tolerance expected since each scenario is independent) and the time
    gain."""
    cost_base = np.ascontiguousarray(cost_base, dtype=np.float64)
    Sigma = np.ascontiguousarray(Sigma, dtype=np.float64)
    B_vec = np.ascontiguousarray(B_vec, dtype=np.float64)
    infeasible_u8 = np.ascontiguousarray(infeasible_scenario, dtype=np.uint8)
    lam = np.ascontiguousarray(lam, dtype=np.float64)
    order_i32 = np.ascontiguousarray(order, dtype=np.int32)
    if R_ext is None:
        R_ext = np.zeros((N, n), dtype=np.float64)
    R_ext = np.ascontiguousarray(R_ext, dtype=np.float64)

    subgrad_out = np.zeros((N, n), dtype=np.float64)
    L_out = np.zeros(1, dtype=np.float64)
    feasible_out = np.zeros(1, dtype=np.uint8)

    _LIB.evaluate_ccpo_lagrangian_omp_c(
        n, N, k, Q, L, U, min_feas,
        _dptr(cost_base), _dptr(Sigma), _dptr(B_vec),
        infeasible_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        _dptr(lam),
        order_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        _dptr(R_ext),
        _dptr(subgrad_out), _dptr(L_out),
        feasible_out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    )
    return float(L_out[0]), subgrad_out, bool(feasible_out[0])


def solve_ccpo_ld_raw(
    n: int, N: int, k: int, Q: int, L: int, U: int, min_feas: int,
    cost_base: np.ndarray, Sigma: np.ndarray, B_vec: np.ndarray,
    infeasible_scenario: np.ndarray, R_ext: np.ndarray,
    T: int = 50, rel_tol: float = 1e-3, tol_window: int = 15,
    lambda_init: np.ndarray | None = None,
) -> tuple[np.ndarray, float, bool]:
    """Full LD subgradient (T iterations) -- computes the reference λ*,
    used for the targets of the supervised warm-up (see
    warmup_on_roots on the MKP side). Returns (lambda_star (N,n), L_star, feasible)."""
    cost_base = np.ascontiguousarray(cost_base, dtype=np.float64)
    Sigma = np.ascontiguousarray(Sigma, dtype=np.float64)
    B_vec = np.ascontiguousarray(B_vec, dtype=np.float64)
    infeasible_u8 = np.ascontiguousarray(infeasible_scenario, dtype=np.uint8)
    R_ext = np.ascontiguousarray(R_ext, dtype=np.float64)
    if lambda_init is None:
        lambda_init = np.zeros((N, n), dtype=np.float64)
    lambda_init = np.ascontiguousarray(lambda_init, dtype=np.float64)

    lambda_star_out = np.zeros((N, n), dtype=np.float64)
    L_out = np.zeros(1, dtype=np.float64)
    feasible_out = np.zeros(1, dtype=np.uint8)

    _LIB.solve_ccpo_ld_c(
        n, N, k, Q, L, U, min_feas,
        _dptr(cost_base), _dptr(Sigma), _dptr(B_vec),
        infeasible_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        _dptr(R_ext), _dptr(lambda_init),
        T, rel_tol, tol_window,
        _dptr(lambda_star_out), _dptr(L_out),
        feasible_out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    )
    return lambda_star_out, float(L_out[0]), bool(feasible_out[0])


class CCPOLagrangian(torch.autograd.Function):
    """
    forward(lam) -> L(lam) (scalar), for a fixed residual instance
    (passed via `ctx` through the other, non-differentiated arguments).

    backward: envelope theorem -- the subgradient computed in the forward
    (together with L, in a single C++ pass) IS the exact gradient of L with
    respect to λ at fixed x* (the argmax/argmin of theta_solve/zeta_solve). No
    differentiation through these combinatorial routines is needed or
    possible -- exactly the same principle as lagrangian_ld_cpp on the MKP side.

    If the subproblem is proven infeasible (feasible=False), returns
    L=NaN and a zero gradient -- the caller (training loop) must
    filter out these examples BEFORE the backward, not rely on this edge case
    to propagate a useful signal (on LDResult::feasible).
    """

    @staticmethod
    def forward(ctx, lam: torch.Tensor, n, N, k, Q, L, U, min_feas,
                cost_base_np, Sigma_np, B_vec_np, infeasible_np, order_np, R_ext_np):
        lam_np = lam.detach().cpu().numpy().astype(np.float64)
        L_val, subgrad_np, feasible = evaluate_ccpo_lagrangian_raw(
            n, N, k, Q, L, U, min_feas, cost_base_np, Sigma_np, B_vec_np,
            infeasible_np, lam_np, order_np, R_ext_np,
        )
        if not feasible:
            ctx.feasible = False
            ctx.save_for_backward(torch.zeros_like(lam))
            return torch.tensor(float("nan"), dtype=lam.dtype, device=lam.device)

        ctx.feasible = True
        subgrad = torch.from_numpy(subgrad_np).to(dtype=lam.dtype, device=lam.device)
        ctx.save_for_backward(subgrad)
        return torch.tensor(L_val, dtype=lam.dtype, device=lam.device)

    @staticmethod
    def backward(ctx, grad_output):
        (subgrad,) = ctx.saved_tensors
        # dL/dlam = subgrad (already computed in the forward); chained with grad_output
        # (scalar, typically 1.0 since L is directly the loss).
        return (grad_output * subgrad,) + (None,) * 13


def ccpo_lagrangian(lam: torch.Tensor, n: int, N: int, k: int, Q: int, L: int, U: int,
                     min_feas: int, cost_base_np: np.ndarray, Sigma_np: np.ndarray,
                     B_vec_np: np.ndarray, infeasible_np: np.ndarray,
                     order_np: np.ndarray, R_ext_np: np.ndarray | None = None) -> torch.Tensor:
    """Convenient entry point: ccpo_lagrangian(lam, ...) -> L(lam), differentiable in lam.

    R_ext_np: (N,n) -- external linear correction (see evaluate_ccpo_lagrangian_raw).
    None = zeros, valid ONLY at the root (see the docstring above)."""
    if R_ext_np is None:
        R_ext_np = np.zeros((N, n), dtype=np.float64)
    return CCPOLagrangian.apply(
        lam, n, N, k, Q, L, U, min_feas, cost_base_np, Sigma_np, B_vec_np, infeasible_np,
        order_np, R_ext_np,
    )


_LIB.ccpo_zeta_order_diag_c.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_uint8),
]
_LIB.ccpo_zeta_order_diag_c.restype = None


def ccpo_zeta_order_diag(n, N, k, Q, L, U, mode, cost_base, Sigma, B_vec, infeasible, lam, order, R_ext):
    """DIAGNOSTIC: per scenario (t_ms, nodes explored, zeta value, feasible). mode 0 = common
    `order`; mode 1 = order argsort(-cost_j) specific to each scenario."""
    cost_base = np.ascontiguousarray(cost_base, dtype=np.float64)
    Sigma = np.ascontiguousarray(Sigma, dtype=np.float64)
    B_vec = np.ascontiguousarray(B_vec, dtype=np.float64)
    inf8 = np.ascontiguousarray(infeasible, dtype=np.uint8)
    lam = np.ascontiguousarray(lam, dtype=np.float64)
    order32 = np.ascontiguousarray(order, dtype=np.int32)
    R_ext = np.ascontiguousarray(R_ext, dtype=np.float64)
    t = np.zeros(N); nodes = np.zeros(N, dtype=np.int64); val = np.zeros(N); feas = np.zeros(N, dtype=np.uint8)
    _LIB.ccpo_zeta_order_diag_c(
        n, N, k, Q, L, U, mode, _dptr(cost_base), _dptr(Sigma), _dptr(B_vec),
        inf8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), _dptr(lam),
        order32.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), _dptr(R_ext),
        _dptr(t), nodes.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), _dptr(val),
        feas.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
    return t, nodes, val, feas.astype(bool)


def ccpo_zeta_warm_diag(n, N, k, Q, L, U, warm_mode, cost_base, Sigma, B_vec, infeasible, lam, order, R_ext):
    """DIAGNOSTIC: zeta_solve per scenario with warm_mode (0 historical, 1 greedy incumbent, 2 + theta cap).
    Returns (t_ms, nodes, zeta value, feasible, value of the greedy incumbent or NaN)."""
    cost_base = np.ascontiguousarray(cost_base, dtype=np.float64)
    Sigma = np.ascontiguousarray(Sigma, dtype=np.float64)
    B_vec = np.ascontiguousarray(B_vec, dtype=np.float64)
    inf8 = np.ascontiguousarray(infeasible, dtype=np.uint8)
    lam = np.ascontiguousarray(lam, dtype=np.float64)
    order32 = np.ascontiguousarray(order, dtype=np.int32)
    R_ext = np.ascontiguousarray(R_ext, dtype=np.float64)
    t = np.zeros(N); nodes = np.zeros(N, dtype=np.int64); val = np.zeros(N)
    feas = np.zeros(N, dtype=np.uint8); warm = np.zeros(N)
    # argtypes set HERE (not at import): the old ccpo_lagrangian.so does not have this function.
    f = _LIB.ccpo_zeta_warm_diag_c
    f.argtypes = _LIB.ccpo_zeta_order_diag_c.argtypes + [ctypes.POINTER(ctypes.c_double)]
    f.restype = None
    _LIB.ccpo_zeta_warm_diag_c(
        n, N, k, Q, L, U, warm_mode, _dptr(cost_base), _dptr(Sigma), _dptr(B_vec),
        inf8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), _dptr(lam),
        order32.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), _dptr(R_ext),
        _dptr(t), nodes.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), _dptr(val),
        feas.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), _dptr(warm))
    return t, nodes, val, feas.astype(bool), warm


def ccpo_zeta_branch_diag(n, N, k, Q, L, U, strategy, warm_mode, cost_base, Sigma, B_vec, infeasible, lam, order, R_ext):
    """DIAGNOSTIC: zeta_solve_ex per scenario depending on the branching strategy (see ccpo_zeta_branch_diag_c).
    Returns (t_ms, nodes, zeta value, feasible)."""
    cost_base = np.ascontiguousarray(cost_base, dtype=np.float64)
    Sigma = np.ascontiguousarray(Sigma, dtype=np.float64)
    B_vec = np.ascontiguousarray(B_vec, dtype=np.float64)
    inf8 = np.ascontiguousarray(infeasible, dtype=np.uint8)
    lam = np.ascontiguousarray(lam, dtype=np.float64)
    order32 = np.ascontiguousarray(order, dtype=np.int32)
    R_ext = np.ascontiguousarray(R_ext, dtype=np.float64)
    t = np.zeros(N); nodes = np.zeros(N, dtype=np.int64); val = np.zeros(N); feas = np.zeros(N, dtype=np.uint8)
    f = _LIB.ccpo_zeta_branch_diag_c  # argtypes here: the old .so does not have this function
    f.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint8)]
    f.restype = None
    f(n, N, k, Q, L, U, strategy, warm_mode, _dptr(cost_base), _dptr(Sigma), _dptr(B_vec),
      inf8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), _dptr(lam),
      order32.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), _dptr(R_ext),
      _dptr(t), nodes.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), _dptr(val),
      feas.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
    return t, nodes, val, feas.astype(bool)


def ccpo_zeta_set_config(warm_mode: int, branching: int) -> None:
    """Regle zeta_solve (defaut de production : 2, 1 ; ancien comportement : 0, 0). Hors section parallele."""
    _LIB.ccpo_zeta_set_config_c.argtypes = [ctypes.c_int, ctypes.c_int]
    _LIB.ccpo_zeta_set_config_c.restype = None
    _LIB.ccpo_zeta_set_config_c(int(warm_mode), int(branching))


def ccpo_zeta_get_config():
    _LIB.ccpo_zeta_get_config_c.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
    _LIB.ccpo_zeta_get_config_c.restype = None
    w, b = ctypes.c_int(), ctypes.c_int()
    _LIB.ccpo_zeta_get_config_c(ctypes.byref(w), ctypes.byref(b))
    return w.value, b.value


def ccpo_zeta_set_config2(warm_mode: int, branching: int, infeas_prune: int, inherit_infeas: int) -> None:
    """Same as ccpo_zeta_set_config + infeasibility detection in zeta_solve_ex and inheritance (production default: 2,1,1,1)."""
    _LIB.ccpo_zeta_set_config2_c.argtypes = [ctypes.c_int] * 4
    _LIB.ccpo_zeta_set_config2_c.restype = None
    _LIB.ccpo_zeta_set_config2_c(int(warm_mode), int(branching), int(infeas_prune), int(inherit_infeas))


def solve_ccpo_ld_projected(
    n: int, N: int, k: int, Q: int, L: int, U: int, min_feas: int,
    cost_base: np.ndarray, Sigma: np.ndarray, B_vec: np.ndarray,
    infeasible_scenario: np.ndarray, order: np.ndarray, R_ext: np.ndarray,
    mode: str, T: int = 50, rel_tol: float = 1e-3, tol_window: int = 15,
    omp_threads: int = 0,
) -> tuple[np.ndarray, float, bool, int]:
    """LD subgradient PROJECTED onto the family of λ that the GNN can produce
    -- consistent warm-up targets.

    Same scheme as solve_ccpo_ld (ccpo_ld.hpp): λ0=0, step 1/sqrt(it+1),
    best λ kept, stop on the relative improvement of best_L over a
    window. Only difference: projection of the subgradient according to `mode`:
      "E0"  : presolve-infeasible rows frozen at 0 (uncentered GNN output);
      "E0c" : E0 + Σ_{j∈E} λ_j = 0 (GNN output centered over E, --center_lam).
    λ starts at 0 and each step stays in the subspace -> the kept λ lies in it
    exactly (up to rounding). No inheritance of the infeasibility proofs
    (only affects the computation cost, not L).
    Returns (lambda_best (N,n), L_best, feasible, n_eval)."""
    if mode not in ("E0", "E0c"):
        raise ValueError(f"mode de projection inconnu : {mode}")
    infeas = np.ascontiguousarray(infeasible_scenario, dtype=np.uint8)
    elig = np.where(infeas == 0)[0]
    lam = np.zeros((N, n), dtype=np.float64)
    best_L, best_lam = float("inf"), lam.copy()
    hist: list[float] = []
    n_eval = 0
    for it in range(T):
        Lv, g, feas = evaluate_ccpo_lagrangian_raw(
            n, N, k, Q, L, U, min_feas, cost_base, Sigma, B_vec, infeas, lam, order, R_ext,
            omp_threads=omp_threads)
        n_eval += 1
        if not feas or not np.isfinite(Lv):
            return lam, float("nan"), False, n_eval
        if Lv < best_L:
            best_L, best_lam = float(Lv), lam.copy()
        hist.append(best_L)
        if len(hist) > tol_window:
            old = hist[-1 - tol_window]
            if abs(old - best_L) / max(1.0, abs(old)) < rel_tol:
                break
        g = np.array(g, dtype=np.float64, copy=True)
        g[infeas != 0] = 0.0
        if mode == "E0c" and len(elig):
            g[elig] -= g[elig].mean(axis=0, keepdims=True)
        lam = lam - (1.0 / np.sqrt(it + 1.0)) * g
    return best_lam, best_L, True, n_eval
