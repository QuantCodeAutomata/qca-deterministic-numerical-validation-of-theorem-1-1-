"""
Tests for src/fgn_covariance.py.

Verifies:
  - rho_H(0) = 1 for all H
  - Symmetric Toeplitz structure
  - Positive definiteness of Gamma_n^H
  - Brownian benchmark H=0.5 (Gamma=I)
  - rho_H(-k) = rho_H(k) symmetry
  - Precision matrix satisfies Lambda @ Gamma = I
  - Edge cases
"""

import numpy as np
import pytest
from scipy.linalg import eigvalsh

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.fgn_covariance import (
    rho_H,
    rho_H_array,
    build_toeplitz_covariance,
    compute_precision_matrix,
    compute_cholesky_logdet,
    verify_benchmark_H_half,
)


class TestRhoH:
    """Tests for the fGn covariance function rho_H."""

    def test_rho_H_zero_lag_equals_one(self) -> None:
        """rho_H(0) must equal 1 for any valid H."""
        for H in [0.1, 0.25, 0.5, 0.75, 0.9]:
            val = rho_H(0, H)
            assert abs(val - 1.0) < 1e-12, f"rho_H(0) != 1 for H={H}, got {val}"

    def test_rho_H_symmetry(self) -> None:
        """rho_H(-k) == rho_H(k) for integer lags."""
        for H in [0.2, 0.5, 0.8]:
            for k in [1, 2, 5, 10]:
                assert abs(rho_H(-k, H) - rho_H(k, H)) < 1e-14

    def test_rho_H_brownian_delta(self) -> None:
        """At H=0.5, rho_H(k) = delta_{k,0}."""
        assert abs(rho_H(0, 0.5) - 1.0) < 1e-12
        for k in [1, 2, 3, 10]:
            val = rho_H(k, 0.5)
            assert abs(val) < 1e-12, f"rho_{0.5}({k}) != 0, got {val}"

    def test_rho_H_invalid_H(self) -> None:
        """Invalid H raises ValueError."""
        with pytest.raises(ValueError):
            rho_H(0, 0.0)
        with pytest.raises(ValueError):
            rho_H(0, 1.0)
        with pytest.raises(ValueError):
            rho_H(0, -0.1)

    def test_rho_H_array_matches_scalar(self) -> None:
        """Vectorized rho_H_array matches scalar rho_H."""
        H = 0.7
        lags = np.array([0, 1, 2, 5, 10])
        arr = rho_H_array(lags, H)
        for k, a in zip(lags, arr):
            assert abs(a - rho_H(k, H)) < 1e-14

    def test_rho_H_long_memory_decay(self) -> None:
        """For H > 0.5, covariances decay slowly; for H < 0.5, they can be negative."""
        H_lm = 0.8  # long memory
        H_am = 0.2  # anti-persistent
        # Long memory: rho_H(k) > 0 for large k
        for k in [5, 10, 20]:
            assert rho_H(k, H_lm) > 0, f"Expected positive correlation at H=0.8, k={k}"
        # Anti-persistent: rho_H(k) < 0 for k>=1
        for k in [1, 2, 3]:
            assert rho_H(k, H_am) < 0, f"Expected negative correlation at H=0.2, k={k}"


class TestToeplitzCovariance:
    """Tests for Toeplitz covariance matrix construction."""

    def test_symmetry(self) -> None:
        """Gamma_n^H must be symmetric."""
        for H in [0.3, 0.5, 0.7]:
            Gamma = build_toeplitz_covariance(8, H)
            assert np.allclose(Gamma, Gamma.T, atol=1e-14)

    def test_unit_diagonal(self) -> None:
        """Diagonal entries of Gamma_n^H must be rho_H(0) = 1."""
        for H in [0.2, 0.5, 0.8]:
            Gamma = build_toeplitz_covariance(10, H)
            assert np.allclose(np.diag(Gamma), 1.0, atol=1e-12)

    def test_toeplitz_structure(self) -> None:
        """Entries Gamma[i,j] must depend only on |i-j|."""
        H = 0.6
        n = 8
        Gamma = build_toeplitz_covariance(n, H)
        for i in range(n):
            for j in range(n):
                expected = rho_H(abs(i - j), H)
                assert abs(Gamma[i, j] - expected) < 1e-14

    def test_positive_definite(self) -> None:
        """Gamma_n^H must be positive definite (all eigenvalues > 0)."""
        for H in [0.1, 0.3, 0.5, 0.7, 0.9]:
            Gamma = build_toeplitz_covariance(16, H)
            eigvals = eigvalsh(Gamma)
            assert np.all(eigvals > 0), f"Gamma not PD at H={H}, min eigval={eigvals.min()}"

    def test_brownian_identity(self) -> None:
        """At H=0.5, Gamma_n must equal the identity matrix."""
        for n in [8, 32, 128]:
            Gamma = build_toeplitz_covariance(n, 0.5)
            assert np.allclose(Gamma, np.eye(n), atol=1e-12)

    def test_invalid_n(self) -> None:
        """n < 1 must raise ValueError."""
        with pytest.raises(ValueError):
            build_toeplitz_covariance(0, 0.5)

    def test_single_element(self) -> None:
        """n=1: Gamma = [[1]]."""
        Gamma = build_toeplitz_covariance(1, 0.7)
        assert Gamma.shape == (1, 1)
        assert abs(Gamma[0, 0] - 1.0) < 1e-12


class TestPrecisionMatrix:
    """Tests for precision matrix computation."""

    def test_precision_inverse(self) -> None:
        """Lambda @ Gamma should be close to identity."""
        for H in [0.3, 0.5, 0.7]:
            for n in [8, 32]:
                Gamma = build_toeplitz_covariance(n, H)
                Lambda = compute_precision_matrix(Gamma)
                product = Lambda @ Gamma
                assert np.allclose(product, np.eye(n), atol=1e-9), \
                    f"Lambda @ Gamma != I at H={H}, n={n}"

    def test_brownian_precision_identity(self) -> None:
        """At H=0.5, Lambda = I."""
        for n in [8, 32, 128]:
            Gamma = build_toeplitz_covariance(n, 0.5)
            Lambda = compute_precision_matrix(Gamma)
            assert np.allclose(Lambda, np.eye(n), atol=1e-10)

    def test_precision_symmetric(self) -> None:
        """Precision matrix must be symmetric."""
        for H in [0.2, 0.8]:
            Gamma = build_toeplitz_covariance(16, H)
            Lambda = compute_precision_matrix(Gamma)
            assert np.allclose(Lambda, Lambda.T, atol=1e-10)


class TestLogDeterminant:
    """Tests for log-determinant computation."""

    def test_brownian_logdet_zero(self) -> None:
        """At H=0.5, log det Gamma = log det I = 0."""
        for n in [8, 32, 128]:
            Gamma = build_toeplitz_covariance(n, 0.5)
            ld = compute_cholesky_logdet(Gamma)
            assert abs(ld) < 1e-10, f"log det != 0 at H=0.5, n={n}: {ld}"

    def test_logdet_sign(self) -> None:
        """For H != 0.5, Gamma != I so det can differ from 1; value should be finite."""
        for H in [0.2, 0.8]:
            Gamma = build_toeplitz_covariance(32, H)
            ld = compute_cholesky_logdet(Gamma)
            assert np.isfinite(ld), f"log det is not finite at H={H}: {ld}"

    def test_verify_benchmark_H_half(self) -> None:
        """verify_benchmark_H_half should return True for various n."""
        for n in [8, 64]:
            assert verify_benchmark_H_half(n), f"Benchmark failed at n={n}"
