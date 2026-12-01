"""
scenarios.py — Perturbation of the mother instance into N covariance scenarios,
stages (a)(b)(c)(d).

The **factors** (beta, psi, sigma_f) are perturbed, never Sigma directly: any
matrix of the form `sigma_f**2 * outer(beta, beta) + diag(psi)` with `psi > 0` is PSD
by construction, which an entry-wise perturbation would not guarantee.

Stages:
    (a) estimation noise on the loadings:
            beta_j = beta * (1 + delta),   delta ~ N(0, noise_beta**2)
    (b) log-normal noise on the idiosyncratic variances (positivity guaranteed):
            psi_j  = psi * exp(eta),       eta   ~ N(0, noise_psi**2)
    (c) market volatility regime — COMMON to all assets of scenario j:
            sigma_f_j = sigma_f * exp(zeta_j),   zeta_j ~ N(0, noise_market**2)  (scalar)
        This is what correlates the scenarios with each other: without it, they are too
        interchangeable and `∑ z_j ≥ (1-eps)N` becomes trivial.
    (d) discrete idiosyncratic shocks:
            psi_j *= where(shock_j, kappa, 1.0),   shock_j ~ Bernoulli(p_shock)
        Analogue of the Bernoulli of the MKP protocol (missing item -> zero weights). Without it,
        `eps` only cuts a Gaussian tail and the optimum barely changes.

`psi_j > 0` remains automatic (product of `psi > 0` by strictly positive
factors: `exp(eta)`, and `kappa`/`1.0`, both > 0), so no rejection sampling is
needed.

Stages (c) and (d) can be disabled via `include_market_regime`/`include_shocks`
(default: enabled) — useful for the dispersion monotonicity test
(`test_dispersion_increases_with_each_stage`), which checks that each stage
actually adds dispersion, not for production use.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from generators.ccpo.instance import MotherInstance

NOISE_BETA_DEFAULT = 0.10
NOISE_PSI_DEFAULT = 0.10
NOISE_MARKET_DEFAULT = 0.15
P_SHOCK_DEFAULT = 0.05
KAPPA_DEFAULT = 5.0
# Default coefficients, in the form expected by writers.write_episode(noise_params=...) (written to meta.txt).
NOISE_PARAMS_DEFAULT = {"noise_beta": NOISE_BETA_DEFAULT, "noise_psi": NOISE_PSI_DEFAULT,
                        "noise_market": NOISE_MARKET_DEFAULT, "p_shock": P_SHOCK_DEFAULT, "kappa": KAPPA_DEFAULT}


@dataclass
class ScenarioSet:
    """N covariance scenarios derived from a mother instance."""

    N: int
    beta: np.ndarray  # (N, n)
    psi: np.ndarray  # (N, n)
    sigma_f: np.ndarray  # (N,) -- varies if include_market_regime (stage (c))
    Sigma: np.ndarray  # (N, n, n)


def generate_scenarios(
    rng: np.random.Generator,
    mother: MotherInstance,
    N: int,
    noise_beta: float = NOISE_BETA_DEFAULT,
    noise_psi: float = NOISE_PSI_DEFAULT,
    noise_market: float = NOISE_MARKET_DEFAULT,
    p_shock: float = P_SHOCK_DEFAULT,
    kappa: float = KAPPA_DEFAULT,
    include_market_regime: bool = True,
    include_shocks: bool = True,
) -> ScenarioSet:
    """
    Generates N covariance scenarios by perturbing the factors of `mother`,
    stages (a)(b)(c)(d) (see the module docstring).

    `include_market_regime`/`include_shocks` allow disabling (c)/(d)
    individually — reserved for ablation tests, not for production use.
    """
    n = mother.n
    delta = rng.normal(0.0, noise_beta, size=(N, n))
    beta_j = mother.beta[None, :] * (1.0 + delta)

    eta = rng.normal(0.0, noise_psi, size=(N, n))
    psi_j = mother.psi[None, :] * np.exp(eta)

    if include_shocks:
        shock = rng.random((N, n)) < p_shock
        psi_j = psi_j * np.where(shock, kappa, 1.0)

    if include_market_regime:
        zeta = rng.normal(0.0, noise_market, size=N)
        sigma_f_j = mother.sigma_f * np.exp(zeta)
    else:
        sigma_f_j = np.full(N, mother.sigma_f, dtype=np.float64)

    Sigma_j = np.empty((N, n, n), dtype=np.float64)
    for j in range(N):
        Sigma_j[j] = sigma_f_j[j] ** 2 * np.outer(beta_j[j], beta_j[j]) + np.diag(psi_j[j])

    return ScenarioSet(N=N, beta=beta_j, psi=psi_j, sigma_f=sigma_f_j, Sigma=Sigma_j)
