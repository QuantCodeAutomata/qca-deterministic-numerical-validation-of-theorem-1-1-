"""
Tests for src/finite_n.py.

Verifies:
  - C_n(H) = 0.5 * (D_n + P_n) decomposition
  - C_n(0.5) = 0 for all n (Brownian benchmark)
  - C_n(H) >= 0 for all H and n
  - D_n and P_n are finite
  - Convergence: |C_n - C_infty| decreases with n
  - Input validation
"""

import numpy as np
import pytest

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.finite_n import (
    compute_finite_n_certainty_equivalent,
    compute_finite_n_optimal_objective,
    compute_convergence_table,
)


class TestFiniteNCertaintyEquivalent:
    """Tests for the finite-n certainty-equivalent computation."""

    def test_decomposition_identity(self) -> None:
        """C_n = 0.5 * (D_n + P_n) must hold exactly."""
        for H in [0.2, 0.5, 0.8]:
            for n in [16, 64]:
                D_n, P_n, C_n = compute_finite_n_certainty_equivalent(n, H)
                assert abs(C_n - 0.5 * (D_n + P_n)) < 1e-14, \
                    f"Decomposition fails at H={H}, n={n}"

    def test_brownian_zero(self) -> None:
        """At H=0.5, C_n = D_n = P_n = 0 for all n."""
        for n in [8, 32, 128]:
            D_n, P_n, C_n = compute_finite_n_certainty_equivalent(n, 0.5)
            assert abs(D_n) < 1e-10, f"D_n != 0 at H=0.5, n={n}: {D_n}"
            assert abs(P_n) < 1e-10, f"P_n != 0 at H=0.5, n={n}: {P_n}"
            assert abs(C_n) < 1e-10, f"C_n != 0 at H=0.5, n={n}: {C_n}"

    def test_nonnegative_C_n(self) -> None:
        """C_n(H) >= 0 for all H and n."""
        for H in [0.1, 0.3, 0.5, 0.7, 0.9]:
            for n in [8, 32, 64]:
                _, _, C_n = compute_finite_n_certainty_equivalent(n, H)
                assert C_n >= -1e-10, f"C_n < 0 at H={H}, n={n}: {C_n}"

    def test_finite_values(self) -> None:
        """D_n, P_n, C_n must be finite."""
        for H in [0.2, 0.8]:
            for n in [16, 64]:
                D_n, P_n, C_n = compute_finite_n_certainty_equivalent(n, H)
                assert np.isfinite(D_n)
                assert np.isfinite(P_n)
                assert np.isfinite(C_n)

    def test_invalid_n(self) -> None:
        """n < 2 must raise ValueError."""
        with pytest.raises(ValueError):
            compute_finite_n_certainty_equivalent(1, 0.5)

    def test_invalid_H(self) -> None:
        """H outside (0,1) must raise ValueError."""
        with pytest.raises(ValueError):
            compute_finite_n_certainty_equivalent(16, 0.0)
        with pytest.raises(ValueError):
            compute_finite_n_certainty_equivalent(16, 1.0)

    def test_optimal_objective_relation(self) -> None:
        """compute_finite_n_optimal_objective = -n * C_n."""
        for H in [0.3, 0.7]:
            n = 32
            _, _, C_n = compute_finite_n_certainty_equivalent(n, H)
            obj = compute_finite_n_optimal_objective(n, H)
            assert abs(obj - (-n * C_n)) < 1e-12


class TestConvergenceTable:
    """Tests for convergence table generation."""

    def test_table_structure(self) -> None:
        """Convergence table should have correct keys."""
        records = compute_convergence_table([0.3], [8, 16], M_series=50)
        expected_keys = {
            "H", "n", "D_n", "P_n", "C_n", "D_infty", "P_infty",
            "C_infty", "abs_err_D", "abs_err_P", "abs_err_C",
        }
        assert len(records) == 2  # 1 H * 2 n
        for rec in records:
            for k in expected_keys:
                assert k in rec, f"Missing key: {k}"

    def test_brownian_zero_in_table(self) -> None:
        """At H=0.5 in table, C_n and C_infty should both be near 0."""
        records = compute_convergence_table([0.5], [16, 64], M_series=50)
        for rec in records:
            assert abs(rec["C_n"]) < 1e-8
            assert abs(rec["C_infty"]) < 1e-6
            assert abs(rec["abs_err_C"]) < 1e-6

    def test_convergence_improves_with_n(self) -> None:
        """For H != 0.5, |C_n - C_infty| should decrease as n increases."""
        records = compute_convergence_table([0.3], [32, 64, 128, 256], M_series=100)
        errors = [r["abs_err_C"] for r in records]
        # At minimum, last error should be smaller than first
        assert errors[-1] < errors[0], \
            f"Error did not decrease: errors={errors}"
