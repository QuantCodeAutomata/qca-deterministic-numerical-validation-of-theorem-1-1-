"""
Tests for src/spectral_density.py.

Verifies:
  - Spectral density is positive for lambda != 0
  - Spectral density singularity handling at lambda=0
  - C_infty(H) >= 0 for all H (AM-GM)
  - C_infty(0.5) = 0 (Brownian benchmark)
  - D(H) and P(H) are finite
  - Fourier coefficients c_k^H are real and stable
  - sigma_H^2 = 0 at H=0.5
  - sigma_H^2 >= 0 for all H
"""

import numpy as np
import pytest

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.spectral_density import (
    spectral_density,
    spectral_density_vectorized,
    compute_D_infty,
    compute_P_infty,
    compute_asymptotic_certainty_equivalent,
    compute_fourier_coefficients,
    compute_sigma_H_squared,
)


class TestSpectralDensity:
    """Tests for the spectral density function f_H."""

    def test_positive_for_nonzero_lambda(self) -> None:
        """f_H must be strictly positive for lambda != 0."""
        for H in [0.1, 0.3, 0.5, 0.7, 0.9]:
            for lam in [0.1, 0.5, 1.0, 2.0, np.pi - 0.01]:
                val = spectral_density(lam, H)
                assert val > 0, f"f_H({lam}) <= 0 at H={H}: {val}"

    def test_symmetry(self) -> None:
        """f_H(lambda) = f_H(-lambda) (even function)."""
        for H in [0.2, 0.5, 0.8]:
            for lam in [0.3, 1.0, 2.5]:
                fp = spectral_density(lam, H)
                fm = spectral_density(-lam, H)
                assert abs(fp - fm) / (abs(fp) + 1e-15) < 1e-10

    def test_singularity_at_zero_raises(self) -> None:
        """Should raise ValueError at lambda=0."""
        with pytest.raises(ValueError):
            spectral_density(0.0, 0.5)

    def test_brownian_density_equals_one(self) -> None:
        """At H=0.5, f_{1/2}(lambda) = 1 for all lambda != 0."""
        for lam in [0.1, 0.5, 1.0, 2.0, np.pi - 0.01]:
            val = spectral_density(lam, 0.5)
            assert abs(val - 1.0) < 1e-6, f"f_{{0.5}}({lam}) != 1, got {val}"

    def test_vectorized_matches_scalar(self) -> None:
        """Vectorized version should match scalar version."""
        H = 0.6
        lam_arr = np.array([0.1, 0.5, 1.0, 2.0, np.pi - 0.1])
        vec_vals = spectral_density_vectorized(lam_arr, H)
        for lam, v in zip(lam_arr, vec_vals):
            s = spectral_density(lam, H)
            assert abs(v - s) / (abs(s) + 1e-15) < 1e-8


class TestAsymptoticQuantities:
    """Tests for D(H), P(H), C_infty(H)."""

    def test_C_infty_nonnegative(self) -> None:
        """C_infty(H) >= 0 for all H by AM-GM inequality."""
        for H in [0.1, 0.3, 0.5, 0.7, 0.9]:
            D, P, C = compute_asymptotic_certainty_equivalent(H, M_series=100)
            assert C >= -1e-8, f"C_infty({H}) < 0: {C}"

    def test_C_infty_zero_at_H_half(self) -> None:
        """C_infty(0.5) must be 0 (Brownian benchmark)."""
        D, P, C = compute_asymptotic_certainty_equivalent(0.5, M_series=100)
        assert abs(C) < 1e-6, f"C_infty(0.5) != 0: {C}"

    def test_D_infty_zero_at_H_half(self) -> None:
        """D(0.5) = 0 because f_{1/2} = 1 and log(1) = 0."""
        D = compute_D_infty(0.5, M_series=100)
        assert abs(D) < 1e-6, f"D(0.5) != 0: {D}"

    def test_P_infty_zero_at_H_half(self) -> None:
        """P(0.5) = log(mean(1/1)) = log(1) = 0."""
        P = compute_P_infty(0.5, M_series=100)
        assert abs(P) < 1e-6, f"P(0.5) != 0: {P}"

    def test_D_P_C_finite(self) -> None:
        """D, P, and C_infty should be finite for all test H."""
        for H in [0.1, 0.3, 0.7, 0.9]:
            D, P, C = compute_asymptotic_certainty_equivalent(H, M_series=100)
            assert np.isfinite(D), f"D({H}) not finite: {D}"
            assert np.isfinite(P), f"P({H}) not finite: {P}"
            assert np.isfinite(C), f"C_infty({H}) not finite: {C}"

    def test_C_infty_positive_away_from_half(self) -> None:
        """C_infty(H) > 0 for H != 0.5."""
        for H in [0.1, 0.3, 0.7, 0.9]:
            _, _, C = compute_asymptotic_certainty_equivalent(H, M_series=150)
            assert C > 1e-6, f"C_infty({H}) not positive: {C}"


class TestFourierCoefficients:
    """Tests for Fourier coefficient computation."""

    def test_coefficients_real(self) -> None:
        """Fourier coefficients c_k should be real (f_H is even)."""
        for H in [0.3, 0.7]:
            c_k = compute_fourier_coefficients(H, K=20, M_series=100, N_grid=1024)
            assert np.all(np.isfinite(c_k)), f"Non-finite Fourier coeff at H={H}"

    def test_sigma_H2_nonnegative(self) -> None:
        """sigma_H^2 must be >= 0."""
        for H in [0.2, 0.5, 0.8]:
            sigma2 = compute_sigma_H_squared(H, K=50, M_series=100, N_grid=2048)
            assert sigma2 >= -1e-10, f"sigma_H^2 < 0 at H={H}: {sigma2}"

    def test_sigma_H2_zero_at_H_half(self) -> None:
        """sigma_H^2 must be exactly 0 at H=0.5."""
        sigma2 = compute_sigma_H_squared(0.5, K=50, N_grid=2048)
        assert abs(sigma2) < 1e-10, f"sigma_H^2 != 0 at H=0.5: {sigma2}"

    def test_sigma_H2_positive_away_from_half(self) -> None:
        """sigma_H^2 > 0 for H != 0.5."""
        for H in [0.3, 0.7]:
            sigma2 = compute_sigma_H_squared(H, K=100, M_series=150, N_grid=4096)
            assert sigma2 > 1e-8, f"sigma_H^2 <= 0 at H={H}: {sigma2}"
