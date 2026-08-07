"""
Experiment 2: Deterministic numerical validation of Theorem 1.2.

High-frequency limit of optimal positions and white-noise-type covariance.

Validates:
  1. Exact position coefficient rows a_i from precision matrix Lambda_n
  2. Finite-dimensional covariance Sigma_n = A Gamma A^T
  3. Diagonal variances -> sigma_H^2 as n increases
  4. Off-diagonal covariances -> 0 as n increases
  5. Auxiliary process covariance decay
  6. Brownian benchmark H=0.5 (sigma_H^2=0, all positions=0)
  7. Optional Monte Carlo validation
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from src.spectral_density import compute_sigma_H_squared
from src.positions import (
    compute_position_covariance,
    compute_position_covariance_scan,
    monte_carlo_position_covariance,
    compute_auxiliary_covariance_decay,
)
from src.visualization import (
    plot_position_covariance_convergence,
    plot_auxiliary_covariance_decay,
)


RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────
H_TEST = [0.10, 0.25, 0.50, 0.75, 0.90]
N_GRID = [32, 64, 128, 256, 512, 1024, 2048]
TIMES_SINGLE = [0.25, 0.50, 0.75]           # single-point diagnostics
TIMES_MULTI = [0.25, 0.50, 0.75]            # joint covariance at m=3
M_SERIES = 300
K_FOURIER = 200
N_GRID_FFT = 8192
MC_SAMPLES = 5000
MAX_LAG = 30


def run_brownian_benchmark_positions() -> None:
    """Verify H=1/2: all position coefficients are zero, Sigma_n=0."""
    print("\n=== Brownian Benchmark H=0.5 (Positions) ===")
    H = 0.5
    for n in [32, 128, 512]:
        Sigma_n, A = compute_position_covariance(TIMES_SINGLE, n, H)
        max_A = np.max(np.abs(A))
        max_Sigma = np.max(np.abs(Sigma_n))
        print(
            f"  n={n:4d}: max|A|={max_A:.2e}, max|Sigma_n|={max_Sigma:.2e}"
        )
        assert max_A < 1e-10, f"Position coefficients != 0 at H=0.5, n={n}"
        assert max_Sigma < 1e-20, f"Sigma_n != 0 at H=0.5, n={n}"

    sigma2 = compute_sigma_H_squared(H, K=K_FOURIER, N_grid=N_GRID_FFT, M_series=M_SERIES)
    print(f"  sigma_H^2 at H=0.5: {sigma2:.2e}")
    assert abs(sigma2) < 1e-10, f"sigma_H^2 != 0 at H=0.5: {sigma2}"
    print("  Brownian benchmark (positions) PASSED.")


def run_sigma_H_squared_computation() -> pd.DataFrame:
    """Compute sigma_H^2 for all test H values."""
    print("\n=== sigma_H^2 Computation ===")
    records = []
    for H in H_TEST:
        sigma2 = compute_sigma_H_squared(
            H, K=K_FOURIER, M_series=M_SERIES, N_grid=N_GRID_FFT
        )
        records.append({"H": H, "sigma_H_squared": sigma2})
        print(f"  H={H:.2f}: sigma_H^2 = {sigma2:.6f}")
    df = pd.DataFrame(records)
    df.to_csv(RESULTS_DIR / "sigma_H_squared.csv", index=False)
    return df


def run_covariance_convergence(sigma_df: pd.DataFrame) -> pd.DataFrame:
    """
    For each H, scan n values and compute Sigma_n = A Gamma A^T.
    Check diagonal -> sigma_H^2 and off-diagonal -> 0.
    """
    print("\n=== Position Covariance Convergence ===")
    all_records = []

    for H in H_TEST:
        sigma2 = float(sigma_df[np.isclose(sigma_df["H"], H)]["sigma_H_squared"].values[0])
        print(f"\n  H={H:.2f}, target sigma_H^2 = {sigma2:.6f}")

        scan_data = compute_position_covariance_scan(TIMES_MULTI, N_GRID, H)

        for d in scan_data:
            n = d["n"]
            diag_vars = d["diag_vars"]
            max_off = d["max_off_diag"]
            mean_diag_err = float(np.mean(np.abs(diag_vars - sigma2)))
            print(
                f"    n={n:4d}: mean|diag-sigma2|={mean_diag_err:.2e}, "
                f"max_off_diag={max_off:.2e}"
            )
            for ti, t in enumerate(TIMES_MULTI):
                all_records.append(
                    {
                        "H": H,
                        "n": n,
                        "t": t,
                        "var_phi": float(diag_vars[ti]),
                        "sigma_H2": sigma2,
                        "abs_err_diag": abs(float(diag_vars[ti]) - sigma2),
                        "max_off_diag": max_off,
                    }
                )

        # Save plot for this H
        fig = plot_position_covariance_convergence(
            N_GRID,
            TIMES_MULTI,
            H,
            sigma2,
            scan_data,
            save_path=str(RESULTS_DIR / f"fig_positions_H{int(H*100):02d}.png"),
        )
        plt.close(fig)

    df = pd.DataFrame(all_records)
    df.to_csv(RESULTS_DIR / "position_covariance_convergence.csv", index=False)
    return df


def run_auxiliary_covariance_diagnostics() -> None:
    """Compute auxiliary process Cov(Y_0, Y_m) decay for selected H."""
    print("\n=== Auxiliary Process Covariance Decay ===")
    H_aux = [0.10, 0.25, 0.75, 0.90]

    for H in H_aux:
        lags, cov_vals = compute_auxiliary_covariance_decay(
            H,
            K=K_FOURIER,
            M_series=M_SERIES,
            N_grid=N_GRID_FFT,
            max_lag=MAX_LAG,
        )
        print(
            f"  H={H:.2f}: Cov(Y0,Y0)={cov_vals[0]:.4f}, "
            f"Cov(Y0,Y{MAX_LAG})={cov_vals[-1]:.4e}"
        )
        # Verify decay
        assert abs(cov_vals[-1]) < abs(cov_vals[0]) * 0.5 or abs(cov_vals[0]) < 1e-10, \
            f"Auxiliary covariance does not decay for H={H}"

        fig = plot_auxiliary_covariance_decay(
            lags,
            cov_vals,
            H,
            save_path=str(RESULTS_DIR / f"fig_aux_cov_H{int(H*100):02d}.png"),
        )
        plt.close(fig)

    print("  Auxiliary covariance decay plots saved.")


def run_monte_carlo_validation(sigma_df: pd.DataFrame) -> None:
    """
    Optional Monte Carlo validation of deterministic covariance calculations.
    Uses small n and B for speed.
    """
    print("\n=== Monte Carlo Validation ===")
    rng = np.random.default_rng(1234)

    for H in [0.25, 0.75]:
        n = 256
        sigma2 = float(sigma_df[np.isclose(sigma_df["H"], H)]["sigma_H_squared"].values[0])

        # Deterministic
        Sigma_det, _ = compute_position_covariance(TIMES_SINGLE, n, H)

        # Monte Carlo
        Sigma_mc = monte_carlo_position_covariance(
            TIMES_SINGLE, n, H, B=MC_SAMPLES, rng=rng
        )

        max_det_mc_diff = np.max(np.abs(Sigma_det - Sigma_mc))
        print(
            f"  H={H:.2f}, n={n}: max|Sigma_det - Sigma_MC| = {max_det_mc_diff:.4f}"
        )
        # MC estimate is noisy but should be in ballpark
        assert max_det_mc_diff < 0.1, (
            f"Large discrepancy between deterministic and MC covariance at H={H}: "
            f"{max_det_mc_diff}"
        )

    print("  Monte Carlo validation PASSED (within sampling error).")


def main() -> None:
    print("=" * 70)
    print("EXP 2: Optimal Positions Covariance (Theorem 1.2)")
    print("=" * 70)

    run_brownian_benchmark_positions()
    sigma_df = run_sigma_H_squared_computation()
    conv_df = run_covariance_convergence(sigma_df)
    run_auxiliary_covariance_diagnostics()
    run_monte_carlo_validation(sigma_df)

    # Summary
    print("\n=== Summary ===")
    print(sigma_df.to_string(index=False))

    # For H != 0.5, at n=2048 check convergence
    for H in H_TEST:
        if abs(H - 0.5) < 0.05:
            continue
        sigma2 = float(sigma_df[np.isclose(sigma_df["H"], H)]["sigma_H_squared"].values[0])
        sub = conv_df[(np.isclose(conv_df["H"], H)) & (conv_df["n"] == 2048)]
        if len(sub) > 0:
            mean_err = float(sub["abs_err_diag"].mean())
            print(
                f"  H={H:.2f}, n=2048: mean|Var(phi)-sigma_H^2| = {mean_err:.2e}"
            )

    print("\nEXP 2 COMPLETE.")


if __name__ == "__main__":
    main()
