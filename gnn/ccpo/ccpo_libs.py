"""
ccpo_libs.py — Location of the CCPO C++ libraries called from Python (ctypes).

They are compiled by CMake with the rest of the repository (see README, « Building »):
  ccpo_lagrangian.so   L(λ) and subgradient (solver_generic/ccpo/ccpo_lagrangian_bind.cpp)
  presolve_exact.so    certified exact presolve (solver_generic/ccpo/presolve_bind.cpp)
  ccpo_graph.so        GNN graph in C++ (solver_bab/ccpo/ccpo_graph_bind.cpp)
Build folder: $BUILD_DIR, by default <repository>/build.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BUILD_DIR = Path(os.environ.get("BUILD_DIR", REPO / "build"))
_SUBDIR = {"ccpo_lagrangian": "solver_generic", "presolve_exact": "solver_generic", "ccpo_graph": "solver_bab"}


def lib_path(name: str) -> Path:
    """Path of the library `name` (without extension) in the build folder."""
    return BUILD_DIR / _SUBDIR[name] / f"{name}.so"
