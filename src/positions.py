"""
Optimal adapted position computations for exp_2 (Theorem 1.2).

Implements the exact finite-n optimal scaled position covariance:
  phi_{n,i} = n^{-H} gamma^n_{(i-1)/n} = -sum_{j<i} (Lambda_n^H)_{ij} X_j

and the finite-dimensional covariance matrix:
  Sigma_n = A * Gamma_n^H * A^T

where A has rows a_{i_n(t_r)} with a_i(j) = -(Lambda_n^H)_{ij} for j < i, 0 otherwise.

Custom — Context7 found no library equivalent for optimal position covariance (Theorem 1.2).
"""

from __future__ import annotations

import numpy as np
from typing import Tuple

from .fgn_covariance import build_toeplitz_covariance, compute_precision_matrix


def index_map(t: float, n: int) -> int:
    """
    Map interior time t to matrix index i_n(t) = floor(n * t) + 1 (1-based).

    Parameters
    ----------
    t : float
        Interior time in (0, 1).
    n : int
        Number of time steps.

    Returns
    -------
    int
        1-based index i_n(t).
    """
    if not 0.0 < t < 1.0:
        raise ValueError(f"t must be strictly interior in (0,1), got {t}")
    return int(np.floor(n * t)) + 1  # 1-based


def build_position_coefficient_row(i: int, Lambda: np.ndarray) -> np.ndarray:
    """
    Build the coefficient row a_i of length n for the i-th position:

    a_i(j) = -(Lambda_n^H)_{i-1, j-1}  for j < i  (0-based: row i-1, col j-1)
    a_i(j) = 0                           for j >= i

    so that phi_{n,i} = a_i^T X = -sum_{j=1}^{i-1} (Lambda)_{ij} X_j

    Parameters
    ----------
    i : int
        1-based position index (1 <= i <= n).
    Lambda : np.ndarray
        n x n precision matrix.

    Returns
    -------
    np.ndarray
        Row coefficient vector of shape (n,).
    """
    n = Lambda.shape[0]
    if not 1 <= i <= n:
        raise ValueError(f"i must be in [1, n], got i={i}, n={n}")
    a = np.zeros(n)
    # j from 1 to i-1 (0-based: 0 to i-2)
    for j in range(i - 1):  # j < i, 0-based
        a[j] = -Lambda[i - 1, j]  # Lambda is 0-indexed
    return a


def build_position_coefficient_matrix(
    times: list[float], n: int, Lambda: np.ndarray
) -> np.ndarray:
    """
    Build the matrix A of shape (m, n) whose rows are the coefficient vectors
    a_{i_n(t_r)} for each interior time t_r.

    Parameters
    ----------
    times : list of float
        Interior times in (0, 1).
    n : int
        Number of time steps.
    Lambda : np.ndarray
        n x n precision matrix.

    Returns
    -------
    np.ndarray
        Matrix A of shape (m, n) where m = len(times).
    """
    rows = []
    for t in times:
        i = index_map(t, n)
        a = build_position_coefficient_row(i, Lambda)
        rows.append(a)
    return np.array(rows)


def compute_position_covariance(
    times: list[float], n: int, H: float
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute the exact finite-dimensional covariance matrix of scaled positions:

    Sigma_n = A * Gamma_n^H * A^T

    where A[r, :] = a_{i_n(t_r)} and position phi_{n,i} = a_i^T X
    with X ~ N(0, Gamma_n^H).

    Parameters
    ----------
    times : list of float
        Interior times in (0, 1) — must not include 0 or 1.
    n : int
        Number of time steps.
    H : float
        Hurst parameter in (0, 1).

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        (Sigma_n, A) — covariance matrix of shape (m, m) and coefficient matrix A.
    """
    Gamma = build_toeplitz_covariance(n, H)
    Lambda = compute_precision_matrix(Gamma)
    A = build_position_coefficient_matrix(times, n, Lambda)
    # Sigma_n = A Gamma A^T
    Sigma_n = A @ Gamma @ A.T
    return Sigma_n, A


def compute_position_covariance_scan(
    times: list[float],
    n_values: list[int],
    H: float,
) -> list[dict]:
    """
    Compute position covariance diagnostics across a range of n values.

    Returns diagonal variances and max off-diagonal for each n and time pair.

    Parameters
    ----------
    times : list of float
        Interior times to test.
    n_values : list of int
        Matrix sizes to scan.
    H : float
        Hurst parameter.

    Returns
    -------
    list of dict
        One record per n value with covariance matrix, diagonal, and off-diagonal stats.
    """
    results = []
    for n in n_values:
        Sigma_n, A = compute_position_covariance(times, n, H)
        diag_vars = np.diag(Sigma_n)
        m = len(times)
        # Extract off-diagonal entries
        off_diag = np.abs(Sigma_n - np.diag(diag_vars))
        max_off_diag = float(np.max(off_diag)) if m > 1 else 0.0
        results.append(
            {
                "n": n,
                "H": H,
                "Sigma_n": Sigma_n,
                "diag_vars": diag_vars,
                "max_off_diag": max_off_diag,
            }
        )
    return results


def monte_carlo_position_covariance(
    times: list[float],
    n: int,
    H: float,
    B: int = 10000,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Optional Monte Carlo estimate of position covariance as validation.

    Samples X^{(b)} ~ N(0, Gamma_n^H) and computes empirical covariance
    of (phi_{n,i_1}, ..., phi_{n,i_m}).

    Parameters
    ----------
    times : list of float
        Interior times for positions.
    n : int
        Number of time steps.
    H : float
        Hurst parameter.
    B : int
        Number of Monte Carlo samples.
    rng : np.random.Generator, optional
        Random number generator for reproducibility.

    Returns
    -------
    np.ndarray
        Empirical covariance matrix of shape (m, m).
    """
    if rng is None:
        rng = np.random.default_rng(42)

    Gamma = build_toeplitz_covariance(n, H)
    Lambda = compute_precision_matrix(Gamma)
    A = build_position_coefficient_matrix(times, n, Lambda)

    # Draw B samples X^{(b)} ~ N(0, Gamma)
    # Use Cholesky: X = L z where z ~ N(0, I)
    from scipy.linalg import cholesky

    L = cholesky(Gamma, lower=True)
    z = rng.standard_normal(size=(n, B))
    X_samples = L @ z  # (n, B)

    # phi_{n,i} = A X  for each sample
    phi_samples = A @ X_samples  # (m, B)

    # Empirical covariance (unbiased)
    return np.cov(phi_samples, ddof=1)


def compute_auxiliary_covariance_decay(
    H: float,
    K: int = 200,
    M_series: int = 200,
    N_grid: int = 8192,
    max_lag: int = 50,
    quad_limit: int = 300,
    quad_epsabs: float = 1.49e-10,
    quad_epsrel: float = 1.49e-10,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute auxiliary process covariance Cov(Y_0, Y_m) for lags m = 0,...,max_lag.

    Y_m = -sum_{k=1}^K c_k^H X_{m-k}
    Cov(Y_0, Y_m) = (1/(2*pi)) * integral e^{im*lam} * f_H(lam) * |q_H(lam)|^2 d lam

    Parameters
    ----------
    H : float
        Hurst parameter.
    K, M_series, N_grid : int
        Parameters for Fourier coefficient computation.
    max_lag : int
        Maximum lag for covariance computation.
    quad_limit, quad_epsabs, quad_epsrel : quadrature settings.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        (lags, cov_values) arrays of shape (max_lag + 1,).
    """
    from scipy.integrate import quad as sci_quad
    from .spectral_density import compute_fourier_coefficients, spectral_density

    if abs(H - 0.5) < 1e-10:
        lags = np.arange(max_lag + 1)
        return lags, np.zeros(max_lag + 1)

    c_k = compute_fourier_coefficients(H, K=K, M_series=M_series, N_grid=N_grid)
    k_arr = np.arange(1, K + 1)
    eps = 1e-8

    cov_values = []
    lags = np.arange(max_lag + 1)
    for m in lags:
        def integrand(lam: float, m_val: int = m) -> float:
            q_val = np.dot(c_k, np.exp(-1j * k_arr * lam))
            f_val = spectral_density(lam, H, M=M_series)
            return np.real(np.exp(1j * m_val * lam) * f_val * abs(q_val) ** 2)

        res, _ = sci_quad(
            integrand,
            eps,
            np.pi,
            limit=quad_limit,
            epsabs=quad_epsabs,
            epsrel=quad_epsrel,
        )
        cov_values.append(res / np.pi)

    return lags, np.array(cov_values)
