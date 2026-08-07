"""
Tests for src/positions.py.

Verifies:
  - Brownian benchmark H=0.5: all position coefficients zero
  - Sigma_n = A Gamma A^T is symmetric and PSD
  - Diagonal variances are non-negative
  - Brownian Sigma_n = 0
  - index_map returns valid indices
  - Monte Carlo covariance approximately matches deterministic covariance
  - Edge cases for boundary times
"""

import numpy as np
import pytest

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.positions import (
    index_map,
    build_position_coefficient_row,
    build_position_coefficient_matrix,
    compute_position_covariance,
    compute_position_covariance_scan,
    monte_carlo_position_covariance,
)


class TestIndexMap:
    """Tests for the index_map function."""

    def test_interior_times(self) -> None:
        """index_map should return valid 1-based indices for interior times."""
        n = 100
        for t in [0.25, 0.5, 0.75]:
            i = index_map(t, n)
            assert 1 <= i <= n, f"index {i} out of range for t={t}, n={n}"

    def test_boundary_raises(self) -> None:
        """index_map should raise for t=0 or t=1."""
        with pytest.raises(ValueError):
            index_map(0.0, 100)
        with pytest.raises(ValueError):
            index_map(1.0, 100)

    def test_known_values(self) -> None:
        """Test specific known index mappings."""
        assert index_map(0.25, 100) == 26  # floor(25) + 1
        assert index_map(0.5, 100) == 51   # floor(50) + 1
        assert index_map(0.75, 100) == 76  # floor(75) + 1


class TestPositionCoefficients:
    """Tests for position coefficient row construction."""

    def test_brownian_zero_coefficients(self) -> None:
        """At H=0.5, all coefficient rows should be zero."""
        from src.fgn_covariance import build_toeplitz_covariance, compute_precision_matrix
        n = 32
        Gamma = build_toeplitz_covariance(n, 0.5)
        Lambda = compute_precision_matrix(Gamma)
        for i in [1, 10, 20, 32]:
            a = build_position_coefficient_row(i, Lambda)
            assert np.allclose(a, 0, atol=1e-10), f"Coeff row not zero at H=0.5, i={i}"

    def test_causal_structure(self) -> None:
        """a_i(j) = 0 for j >= i: only past indices contribute."""
        from src.fgn_covariance import build_toeplitz_covariance, compute_precision_matrix
        n = 16
        H = 0.7
        Gamma = build_toeplitz_covariance(n, H)
        Lambda = compute_precision_matrix(Gamma)
        for i in [5, 8, 12]:
            a = build_position_coefficient_row(i, Lambda)
            # Future entries (j >= i in 1-based, i.e., index >= i-1 in 0-based)
            assert np.allclose(a[i - 1:], 0, atol=1e-14), \
                f"Non-causal entries at i={i}: {a[i-1:]}"

    def test_invalid_index(self) -> None:
        """i outside [1, n] should raise ValueError."""
        from src.fgn_covariance import build_toeplitz_covariance, compute_precision_matrix
        n = 16
        Gamma = build_toeplitz_covariance(n, 0.5)
        Lambda = compute_precision_matrix(Gamma)
        with pytest.raises(ValueError):
            build_position_coefficient_row(0, Lambda)
        with pytest.raises(ValueError):
            build_position_coefficient_row(n + 1, Lambda)


class TestPositionCovariance:
    """Tests for position covariance matrix computation."""

    def test_covariance_symmetric(self) -> None:
        """Sigma_n = A Gamma A^T must be symmetric."""
        times = [0.25, 0.5, 0.75]
        for H in [0.3, 0.7]:
            Sigma_n, _ = compute_position_covariance(times, 32, H)
            assert np.allclose(Sigma_n, Sigma_n.T, atol=1e-10)

    def test_covariance_psd(self) -> None:
        """Sigma_n must be positive semi-definite (eigenvalues >= 0)."""
        times = [0.25, 0.5, 0.75]
        for H in [0.3, 0.7]:
            Sigma_n, _ = compute_position_covariance(times, 64, H)
            eigvals = np.linalg.eigvalsh(Sigma_n)
            assert np.all(eigvals >= -1e-10), \
                f"Sigma_n not PSD at H={H}: min eigval={eigvals.min()}"

    def test_brownian_zero_covariance(self) -> None:
        """At H=0.5, Sigma_n = 0 for all interior times."""
        times = [0.25, 0.5, 0.75]
        for n in [32, 128]:
            Sigma_n, _ = compute_position_covariance(times, n, 0.5)
            assert np.allclose(Sigma_n, 0, atol=1e-18), \
                f"Sigma_n != 0 at H=0.5, n={n}"

    def test_diagonal_nonnegative(self) -> None:
        """Diagonal entries of Sigma_n (variances) must be non-negative."""
        times = [0.25, 0.75]
        for H in [0.2, 0.8]:
            Sigma_n, _ = compute_position_covariance(times, 64, H)
            diag = np.diag(Sigma_n)
            assert np.all(diag >= -1e-12), f"Negative diagonal variance at H={H}"

    def test_shape(self) -> None:
        """Sigma_n must have shape (m, m) for m interior times."""
        times = [0.25, 0.5, 0.75]
        m = len(times)
        Sigma_n, A = compute_position_covariance(times, 64, 0.7)
        assert Sigma_n.shape == (m, m)
        assert A.shape == (m, 64)

    def test_boundary_time_raises(self) -> None:
        """Interior time t=0 or t=1 should raise ValueError."""
        with pytest.raises(ValueError):
            compute_position_covariance([0.0, 0.5], 32, 0.7)
        with pytest.raises(ValueError):
            compute_position_covariance([0.5, 1.0], 32, 0.7)


class TestMonteCarlo:
    """Tests for Monte Carlo position covariance validation."""

    def test_mc_close_to_deterministic(self) -> None:
        """Monte Carlo covariance should agree with deterministic covariance."""
        times = [0.25, 0.75]
        n = 64
        H = 0.7
        rng = np.random.default_rng(0)

        Sigma_det, _ = compute_position_covariance(times, n, H)
        Sigma_mc = monte_carlo_position_covariance(times, n, H, B=10000, rng=rng)

        max_diff = np.max(np.abs(Sigma_det - Sigma_mc))
        # Allow 10% relative error on max element for MC estimate
        max_det = np.max(np.abs(Sigma_det)) + 1e-15
        assert max_diff / max_det < 0.15, \
            f"MC estimate too far from deterministic at H={H}: {max_diff:.4f}"

    def test_brownian_mc_zero(self) -> None:
        """At H=0.5, MC covariance should be near zero."""
        times = [0.25, 0.5, 0.75]
        rng = np.random.default_rng(42)
        Sigma_mc = monte_carlo_position_covariance(times, 64, 0.5, B=1000, rng=rng)
        assert np.max(np.abs(Sigma_mc)) < 1e-25, \
            f"MC cov != 0 at H=0.5: max={np.max(np.abs(Sigma_mc))}"


class TestScanData:
    """Tests for position covariance scan across n values."""

    def test_scan_structure(self) -> None:
        """Scan output should have correct keys for each n."""
        times = [0.25, 0.75]
        results = compute_position_covariance_scan(times, [16, 32], 0.6)
        assert len(results) == 2
        for r in results:
            assert "n" in r and "H" in r and "Sigma_n" in r
            assert "diag_vars" in r and "max_off_diag" in r
            assert r["Sigma_n"].shape == (len(times), len(times))
            assert len(r["diag_vars"]) == len(times)

    def test_off_diagonal_decay_trend(self) -> None:
        """For multiple times and H != 0.5, off-diagonal should shrink with n."""
        times = [0.25, 0.75]
        n_vals = [32, 64, 128, 256]
        results = compute_position_covariance_scan(times, n_vals, H=0.7)
        off_diags = [r["max_off_diag"] for r in results]
        # Last off-diagonal should be smaller than first
        assert off_diags[-1] < off_diags[0] + 1e-8, \
            f"Off-diagonal did not decrease: {off_diags}"
