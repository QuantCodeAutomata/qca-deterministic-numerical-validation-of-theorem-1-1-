"""
Finite-n exact optimal objective value and certainty-equivalent computations.

Implements the exact finite-n formula from Theorem 1.1:
  inf_gamma E[exp(-V_1^gamma)] = (det(Gamma_n^H) * prod_i (Lambda_n^H)_{ii})^(-1/2)

and the normalized certainty equivalent:
  C_n(H) = (1/(2n)) * (log det Gamma_n^H + sum_i log (Lambda_n^H)_{ii})

along with the decomposition terms:
  D_n(H) = (1/n) * log det Gamma_n^H
  P_n(H) = (1/n) * sum_i log (Lambda_n^H)_{ii}

Custom — Context7 found no library equivalent for this theorem (paper Theorem 1.1).
"""

from __future__ import annotations

import numpy as np
from typing import Tuple

from .fgn_covariance import (
    build_toeplitz_covariance,
    compute_precision_matrix,
    compute_cholesky_logdet,
)


def compute_finite_n_certainty_equivalent(
    n: int, H: float
) -> Tuple[float, float, float]:
    """
    Compute the normalized certainty equivalent C_n(H) and its decomposition.

    C_n(H) = (1/(2n)) * (log det Gamma_n^H + sum_i log (Lambda_n^H)_{ii})
           = 0.5 * (D_n(H) + P_n(H))

    where:
      D_n(H) = (1/n) * log det Gamma_n^H
      P_n(H) = (1/n) * sum_i log (Lambda_n^H)_{ii}

    Parameters
    ----------
    n : int
        Number of time steps (matrix size).
    H : float
        Hurst parameter in (0, 1).

    Returns
    -------
    Tuple[float, float, float]
        (D_n, P_n, C_n) — the log-determinant term, precision diagonal term,
        and normalized certainty equivalent.
    """
    if n < 2:
        raise ValueError(f"n must be >= 2, got {n}")
    if not 0.0 < H < 1.0:
        raise ValueError(f"H must be in (0,1), got {H}")

    Gamma = build_toeplitz_covariance(n, H)
    Lambda = compute_precision_matrix(Gamma)

    # D_n = (1/n) * log det Gamma_n
    # Compute via Cholesky: log det = 2 * sum(log(diag(L)))
    log_det = compute_cholesky_logdet(Gamma)
    D_n = log_det / n

    # P_n = (1/n) * sum_i log(Lambda_{ii})
    diag_Lambda = np.diag(Lambda)
    P_n = float(np.sum(np.log(diag_Lambda))) / n

    C_n = 0.5 * (D_n + P_n)

    return D_n, P_n, C_n


def compute_finite_n_optimal_objective(n: int, H: float) -> float:
    """
    Compute the exact finite-n optimal objective value:

    inf_gamma E[exp(-V_1^gamma)] = (det(Gamma_n^H) * prod_i (Lambda_n^H)_{ii})^(-1/2)

    Returns the log of this quantity: -n * C_n(H).

    Parameters
    ----------
    n : int
        Number of time steps.
    H : float
        Hurst parameter in (0, 1).

    Returns
    -------
    float
        log of the optimal objective = -n * C_n(H).
    """
    _, _, C_n = compute_finite_n_certainty_equivalent(n, H)
    # log inf_gamma E[exp(-V_1^gamma)] = -n * C_n(H)
    return -n * C_n


def compute_convergence_table(
    H_values: list[float],
    n_values: list[int],
    M_series: int = 200,
    quad_limit: int = 200,
) -> list[dict]:
    """
    Compute the full convergence table: for each (H, n), compute
    (D_n, P_n, C_n) alongside the asymptotic targets (D, P, C_infty)
    and absolute errors.

    Parameters
    ----------
    H_values : list of float
        Hurst parameters to test.
    n_values : list of int
        Matrix sizes to test.
    M_series : int
        Series truncation for spectral density.
    quad_limit : int
        Max quadrature subdivisions.

    Returns
    -------
    list of dict
        One record per (H, n) combination.
    """
    # Import here to avoid circular imports
    from .spectral_density import compute_asymptotic_certainty_equivalent

    results = []
    for H in H_values:
        D_inf, P_inf, C_inf = compute_asymptotic_certainty_equivalent(
            H, M_series=M_series, quad_limit=quad_limit
        )
        for n in n_values:
            D_n, P_n, C_n = compute_finite_n_certainty_equivalent(n, H)
            results.append(
                {
                    "H": H,
                    "n": n,
                    "D_n": D_n,
                    "P_n": P_n,
                    "C_n": C_n,
                    "D_infty": D_inf,
                    "P_infty": P_inf,
                    "C_infty": C_inf,
                    "abs_err_D": abs(D_n - D_inf),
                    "abs_err_P": abs(P_n - P_inf),
                    "abs_err_C": abs(C_n - C_inf),
                }
            )
    return results
