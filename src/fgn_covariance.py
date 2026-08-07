"""
Fractional Gaussian Noise (fGn) covariance functions.

Implements the covariance sequence and Toeplitz matrix for fGn
derived from fractional Brownian motion with Hurst parameter H.

Custom — Context7 found no library equivalent for fGn Toeplitz matrices (paper Eq. 1.1).
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import toeplitz, cho_factor, cho_solve
from typing import Tuple


def rho_H(k: int, H: float) -> float:
    """
    Fractional Gaussian noise covariance at lag k.

    rho_H(k) = 0.5 * (|k+1|^(2H) - 2|k|^(2H) + |k-1|^(2H))

    Parameters
    ----------
    k : int
        Lag index (non-negative integer).
    H : float
        Hurst parameter in (0, 1).

    Returns
    -------
    float
        Covariance value rho_H(k).
    """
    if not 0.0 < H < 1.0:
        raise ValueError(f"Hurst parameter H must be in (0,1), got {H}")
    k_abs = abs(k)
    # Use exact formula; note |k| can be 0, yielding rho_H(0) = 1
    val = 0.5 * (
        abs(k_abs + 1) ** (2 * H)
        - 2.0 * abs(k_abs) ** (2 * H)
        + abs(k_abs - 1) ** (2 * H)
    )
    return val


def rho_H_array(lags: np.ndarray, H: float) -> np.ndarray:
    """
    Vectorized fractional Gaussian noise covariance for an array of lags.

    Parameters
    ----------
    lags : np.ndarray
        Array of lag values (non-negative integers).
    H : float
        Hurst parameter in (0, 1).

    Returns
    -------
    np.ndarray
        Array of covariance values.
    """
    if not 0.0 < H < 1.0:
        raise ValueError(f"Hurst parameter H must be in (0,1), got {H}")
    k = np.abs(np.asarray(lags, dtype=float))
    return 0.5 * (
        np.abs(k + 1) ** (2 * H)
        - 2.0 * np.abs(k) ** (2 * H)
        + np.abs(k - 1) ** (2 * H)
    )


def build_toeplitz_covariance(n: int, H: float) -> np.ndarray:
    """
    Build the n x n Toeplitz covariance matrix Gamma_n^H for fGn.

    Gamma_n^H[i,j] = rho_H(|i-j|)

    Uses scipy.linalg.toeplitz with the first column
    [rho_H(0), rho_H(1), ..., rho_H(n-1)].
    # Using scipy.linalg.toeplitz — Context7 confirmed

    Parameters
    ----------
    n : int
        Matrix size (number of time steps).
    H : float
        Hurst parameter in (0, 1).

    Returns
    -------
    np.ndarray
        n x n symmetric positive-definite Toeplitz covariance matrix.
    """
    if n < 1:
        raise ValueError(f"Matrix size n must be >= 1, got {n}")
    first_col = rho_H_array(np.arange(n), H)
    return toeplitz(first_col)


def compute_precision_matrix(Gamma: np.ndarray) -> np.ndarray:
    """
    Compute the precision matrix Lambda = Gamma^(-1) via Cholesky factorization.

    For numerical stability, uses Cholesky factorization and solves n linear
    systems with standard basis vectors.
    # Using scipy.linalg.cho_factor, cho_solve — Context7 confirmed

    Parameters
    ----------
    Gamma : np.ndarray
        Symmetric positive-definite covariance matrix of shape (n, n).

    Returns
    -------
    np.ndarray
        n x n precision matrix Lambda = Gamma^(-1).
    """
    n = Gamma.shape[0]
    c, low = cho_factor(Gamma)
    # Solve for all basis vectors simultaneously: Lambda = Gamma^{-1} I
    Lambda = cho_solve((c, low), np.eye(n))
    return Lambda


def compute_cholesky_logdet(Gamma: np.ndarray) -> float:
    """
    Compute log det(Gamma) via Cholesky factorization as 2 * sum(log(diag(L))).

    Parameters
    ----------
    Gamma : np.ndarray
        Symmetric positive-definite matrix.

    Returns
    -------
    float
        log det(Gamma).
    """
    # Using scipy.linalg.cho_factor — Context7 confirmed
    c, low = cho_factor(Gamma)
    # Extract diagonal of Cholesky factor L
    L_diag = np.diag(c) if not low else np.diag(c)
    return 2.0 * np.sum(np.log(np.abs(L_diag)))


def verify_benchmark_H_half(n: int, tol: float = 1e-12) -> bool:
    """
    Verify the exact Brownian benchmark H=1/2: Gamma_n = I_n, Lambda_n = I_n.

    At H=0.5, rho_H(k) = delta_{k,0}, so Gamma_n = I and Lambda_n = I.

    Parameters
    ----------
    n : int
        Matrix size.
    tol : float
        Absolute tolerance for identity check.

    Returns
    -------
    bool
        True if Gamma_n and Lambda_n are identity matrices (within tolerance).
    """
    H = 0.5
    Gamma = build_toeplitz_covariance(n, H)
    Lambda = compute_precision_matrix(Gamma)
    gamma_is_identity = np.allclose(Gamma, np.eye(n), atol=tol)
    lambda_is_identity = np.allclose(Lambda, np.eye(n), atol=tol)
    return gamma_is_identity and lambda_is_identity
