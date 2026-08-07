"""
Spectral density and asymptotic integral computations for fractional Gaussian noise.

Implements:
  - Exact spectral density f_H(lambda) with series truncation control
  - Asymptotic log-determinant D(H) via spectral quadrature
  - Asymptotic precision term P(H) via spectral quadrature
  - Asymptotic certainty-equivalent growth rate C_infty(H)

Custom — Context7 found no library equivalent for fGn spectral density (paper Theorem 1.1).
"""

from __future__ import annotations

import numpy as np
from scipy.special import gamma as gamma_func
from scipy.integrate import quad
from typing import Tuple


# ---------------------------------------------------------------------------
# Spectral density helpers
# ---------------------------------------------------------------------------

def _spectral_density_series_sum(
    lam: float,
    H: float,
    M: int = 200,
) -> float:
    """
    Compute the infinite series sum_{m in Z} |lambda + 2*pi*m|^(-1-2H)
    with symmetric truncation at |m| <= M.

    Parameters
    ----------
    lam : float
        Frequency in (-pi, pi), not at 0.
    H : float
        Hurst parameter in (0, 1).
    M : int
        Truncation bound; increase until convergence.

    Returns
    -------
    float
        Truncated series value.
    """
    ms = np.arange(-M, M + 1)
    vals = np.abs(lam + 2.0 * np.pi * ms) ** (-1.0 - 2.0 * H)
    return float(np.sum(vals))


def spectral_density(
    lam: float,
    H: float,
    M: int = 200,
) -> float:
    """
    Exact spectral density of fractional Gaussian noise:

    f_H(lambda) = 2 * Gamma(2H+1) * sin(pi*H) * (1 - cos(lambda))
                  * sum_{m in Z} |lambda + 2*pi*m|^(-1-2H)

    Never evaluate at lambda=0 (singularity); all integrals over f_H remain finite.

    Parameters
    ----------
    lam : float
        Frequency value in (-pi, pi) excluding 0.
    H : float
        Hurst parameter in (0, 1).
    M : int
        Truncation bound for the infinite series over m.

    Returns
    -------
    float
        Spectral density value at lam.
    """
    if abs(lam) < 1e-15:
        raise ValueError("lambda=0 is a singularity; spectral density undefined at 0")
    if abs(H - 0.5) < 1e-10:
        # Exact Brownian benchmark: f_{1/2}(lambda) = 1 for all lambda != 0
        return 1.0
    prefactor = 2.0 * gamma_func(2.0 * H + 1.0) * np.sin(np.pi * H)
    cosine_term = 1.0 - np.cos(lam)
    series = _spectral_density_series_sum(lam, H, M)
    return prefactor * cosine_term * series


def spectral_density_vectorized(
    lam_arr: np.ndarray,
    H: float,
    M: int = 200,
) -> np.ndarray:
    """
    Vectorized spectral density on a grid, skipping lambda=0.

    Parameters
    ----------
    lam_arr : np.ndarray
        Array of frequency values; must not contain 0.
    H : float
        Hurst parameter in (0, 1).
    M : int
        Truncation bound for series.

    Returns
    -------
    np.ndarray
        Spectral density values.
    """
    if abs(H - 0.5) < 1e-10:
        # Exact Brownian benchmark: f_{1/2}(lambda) = 1 everywhere
        return np.ones(len(lam_arr))
    ms = np.arange(-M, M + 1)
    prefactor = 2.0 * gamma_func(2.0 * H + 1.0) * np.sin(np.pi * H)
    lam = lam_arr[:, np.newaxis]  # (N, 1)
    terms = np.abs(lam + 2.0 * np.pi * ms[np.newaxis, :]) ** (-1.0 - 2.0 * H)
    series_vals = np.sum(terms, axis=1)  # (N,)
    cosine_term = 1.0 - np.cos(lam_arr)
    return prefactor * cosine_term * series_vals


def check_series_convergence(H: float, M_values: list[int] | None = None) -> dict:
    """
    Check convergence of the series truncation by comparing D(H) across M values.

    Parameters
    ----------
    H : float
        Hurst parameter.
    M_values : list of int, optional
        Series truncation bounds to compare.

    Returns
    -------
    dict
        Dictionary with M values as keys and (D, P, C_infty) as values.
    """
    if M_values is None:
        M_values = [50, 100, 200, 500]
    results = {}
    for M in M_values:
        D, P, C = compute_asymptotic_certainty_equivalent(H, M_series=M)
        results[M] = {"D": D, "P": P, "C_infty": C}
    return results


# ---------------------------------------------------------------------------
# Asymptotic quantities via quadrature
# ---------------------------------------------------------------------------

def compute_D_infty(
    H: float,
    M_series: int = 200,
    quad_limit: int = 200,
    quad_epsabs: float = 1.49e-10,
    quad_epsrel: float = 1.49e-10,
) -> float:
    """
    Asymptotic log-determinant term:

    D(H) = (1/(2*pi)) * integral_{-pi}^{pi} log f_H(lambda) d lambda
         = (1/pi) * integral_{0}^{pi} log f_H(lambda) d lambda  (by symmetry)

    Uses scipy.integrate.quad with split-domain to avoid the singularity at 0.
    # Using scipy.integrate.quad — Context7 confirmed

    Parameters
    ----------
    H : float
        Hurst parameter in (0, 1).
    M_series : int
        Truncation for spectral density series.
    quad_limit : int
        Max number of subdivisions for adaptive quadrature.
    quad_epsabs, quad_epsrel : float
        Absolute and relative tolerance for quadrature.

    Returns
    -------
    float
        D(H) = (1/(2*pi)) * integral_{-pi}^{pi} log f_H(lambda) d lambda
    """
    if abs(H - 0.5) < 1e-10:
        # Exact benchmark: f_{1/2}(lam) = 1 => log f = 0 => D = 0
        return 0.0

    eps = 1e-8  # small offset to avoid lambda=0 singularity

    def integrand(lam: float) -> float:
        return np.log(spectral_density(lam, H, M=M_series))

    # Integrate over (eps, pi) and (pi - eps) using symmetry; domain [eps, pi]
    result, _ = quad(
        integrand,
        eps,
        np.pi,
        limit=quad_limit,
        epsabs=quad_epsabs,
        epsrel=quad_epsrel,
    )
    # By symmetry f_H(lam) = f_H(-lam), so integral_{-pi}^{pi} = 2 * integral_{0}^{pi}
    # D(H) = (1/(2*pi)) * 2 * integral_{eps}^{pi}  (eps -> 0 limit is fine since
    # log(f_H) is integrable near 0 despite f_H's power-law singularity)
    return result / np.pi


def compute_P_infty(
    H: float,
    M_series: int = 200,
    quad_limit: int = 200,
    quad_epsabs: float = 1.49e-10,
    quad_epsrel: float = 1.49e-10,
) -> float:
    """
    Asymptotic precision term:

    P(H) = log((1/(2*pi)) * integral_{-pi}^{pi} 1/f_H(lambda) d lambda)

    Parameters
    ----------
    H : float
        Hurst parameter in (0, 1).
    M_series : int
        Truncation for spectral density series.
    quad_limit : int
        Max quadrature subdivisions.
    quad_epsabs, quad_epsrel : float
        Quadrature tolerances.

    Returns
    -------
    float
        P(H) = log(mean of 1/f_H over [-pi, pi]).
    """
    if abs(H - 0.5) < 1e-10:
        # Exact benchmark: f_{1/2}(lam) = 1 => 1/f = 1 => mean = 1 => log = 0
        return 0.0

    eps = 1e-8

    def integrand(lam: float) -> float:
        return 1.0 / spectral_density(lam, H, M=M_series)

    result, _ = quad(
        integrand,
        eps,
        np.pi,
        limit=quad_limit,
        epsabs=quad_epsabs,
        epsrel=quad_epsrel,
    )
    # mean_{[-pi,pi]} 1/f_H = (1/(2*pi)) * 2 * integral_{eps}^{pi} 1/f_H
    mean_inv = result / np.pi
    return float(np.log(mean_inv))


def compute_asymptotic_certainty_equivalent(
    H: float,
    M_series: int = 200,
    quad_limit: int = 200,
    quad_epsabs: float = 1.49e-10,
    quad_epsrel: float = 1.49e-10,
) -> Tuple[float, float, float]:
    """
    Compute the asymptotic certainty-equivalent growth rate C_infty(H).

    C_infty(H) = 0.5 * (D(H) + P(H))

    where D(H) = (1/(2*pi)) integral log f_H d lambda
    and   P(H) = log((1/(2*pi)) integral 1/f_H d lambda).

    This can also be written as C_infty(H) = 0.5 * log(AM(1/f_H) / GM(1/f_H)),
    which is always >= 0 by the AM-GM inequality, with equality iff 1/f_H is constant
    (i.e., H = 1/2, where f_H = 1).

    Parameters
    ----------
    H : float
        Hurst parameter in (0, 1).
    M_series, quad_limit, quad_epsabs, quad_epsrel : same as above.

    Returns
    -------
    Tuple[float, float, float]
        (D_infty, P_infty, C_infty) — the two components and their half-sum.
    """
    D = compute_D_infty(H, M_series, quad_limit, quad_epsabs, quad_epsrel)
    P = compute_P_infty(H, M_series, quad_limit, quad_epsabs, quad_epsrel)
    C = 0.5 * (D + P)
    return D, P, C


# ---------------------------------------------------------------------------
# Fourier coefficients and projection (for exp_2)
# ---------------------------------------------------------------------------

def compute_fourier_coefficients(
    H: float,
    K: int = 100,
    M_series: int = 200,
    N_grid: int = 4096,
) -> np.ndarray:
    """
    Compute Fourier coefficients of 1/f_H:

    c_k^H = (1/(2*pi)) * integral_{-pi}^{pi} e^{iku} / f_H(u) du,  k = 1, ..., K

    Uses an FFT-grid approximation on a dense periodic grid excluding u=0.
    # Using numpy.fft — Context7 confirmed for FFT-based Fourier approximation

    Parameters
    ----------
    H : float
        Hurst parameter in (0, 1).
    K : int
        Number of Fourier coefficients to compute.
    M_series : int
        Series truncation for spectral density.
    N_grid : int
        FFT grid size (should be >> K for accuracy).

    Returns
    -------
    np.ndarray
        Array of shape (K,) with c_1^H, ..., c_K^H.
    """
    # Grid on (-pi, pi) excluding 0, use N_grid evenly spaced points
    # Shift grid by half a step to avoid lam=0
    lam_grid = np.linspace(-np.pi, np.pi, N_grid + 1)[:-1]  # excludes endpoint
    # Shift by half step
    delta = 2.0 * np.pi / N_grid
    lam_grid = lam_grid + delta / 2.0  # never hits 0 exactly

    # Evaluate 1/f_H on grid
    f_vals = spectral_density_vectorized(lam_grid, H, M=M_series)
    inv_f_vals = 1.0 / f_vals  # (N_grid,)

    # FFT: DFT of inv_f_vals gives Fourier coefficients
    # c_k = (1/(2*pi)) * integral e^{iku} / f(u) du
    #      ≈ (delta / (2*pi)) * sum_j e^{ik*lam_j} / f(lam_j)
    # Using np.fft.fft: X[k] = sum_j x[j] * e^{-2*pi*i*j*k/N}
    # We want sum_j inv_f[j] * e^{i*k*lam_j}; lam_j = -pi + (j+0.5)*delta
    # = e^{i*k*(-pi + 0.5*delta)} * sum_j inv_f[j] * e^{i*k*j*delta}
    # = e^{i*k*(-pi + 0.5*delta)} * sum_j inv_f[j] * e^{2*pi*i*j*k/N}
    # The IFFT gives sum_j x[j]*e^{2*pi*i*j*k/N} = N * IFFT(x)[k]

    ifft_vals = np.fft.ifft(inv_f_vals)  # shape (N_grid,)
    # c_k ≈ (delta/(2*pi)) * N * e^{i*k*(-pi + delta/2)} * ifft_vals[k]
    #      = e^{i*k*(-pi + delta/2)} * ifft_vals[k]   (since delta*N/(2*pi)=1)
    k_arr = np.arange(1, K + 1)
    phase = np.exp(1j * k_arr * (-np.pi + delta / 2.0))
    c_k = phase * ifft_vals[k_arr]
    # Take real part (c_k should be real for symmetric f_H, check imaginary small)
    return np.real(c_k)


def compute_sigma_H_squared(
    H: float,
    K: int = 200,
    M_series: int = 200,
    N_grid: int = 8192,
    quad_limit: int = 300,
    quad_epsabs: float = 1.49e-10,
    quad_epsrel: float = 1.49e-10,
) -> float:
    """
    Compute the asymptotic variance sigma_H^2 from the negative-frequency projection:

    q_H(lambda) = sum_{k=1}^K c_k^H * e^{-ik*lambda}
    sigma_H^2   = (1/(2*pi)) * integral_{-pi}^{pi} f_H(lam) |q_H(lam)|^2 d lam

    Parameters
    ----------
    H : float
        Hurst parameter in (0, 1).
    K : int
        Number of Fourier terms to include in q_H.
    M_series : int
        Series truncation for spectral density.
    N_grid : int
        Grid size for Fourier coefficient computation.
    quad_limit : int
        Max quadrature subdivisions.
    quad_epsabs, quad_epsrel : float
        Quadrature tolerances.

    Returns
    -------
    float
        sigma_H^2 value.
    """
    if abs(H - 0.5) < 1e-10:
        # Benchmark: at H=0.5, f_H=1, 1/f_H=1, c_k=0, sigma_H^2=0
        return 0.0

    c_k = compute_fourier_coefficients(H, K=K, M_series=M_series, N_grid=N_grid)
    k_arr = np.arange(1, K + 1)
    eps = 1e-8

    def integrand(lam: float) -> float:
        # q_H(lam) = sum_k c_k * e^{-ik*lam}
        q_val = np.dot(c_k, np.exp(-1j * k_arr * lam))
        f_val = spectral_density(lam, H, M=M_series)
        return f_val * abs(q_val) ** 2

    result, _ = quad(
        integrand,
        eps,
        np.pi,
        limit=quad_limit,
        epsabs=quad_epsabs,
        epsrel=quad_epsrel,
    )
    # By symmetry: integral_{-pi}^{pi} = 2 * integral_{0}^{pi}
    sigma2 = result / np.pi  # = (1/(2*pi)) * 2 * integral_{0}^{pi}
    return float(np.real(sigma2))
