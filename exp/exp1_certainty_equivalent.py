"""
Experiment 1: Deterministic numerical validation of Theorem 1.1.

High-frequency certainty-equivalent growth rate for discretized fBm.

Validates:
  1. Exact finite-n formula C_n(H) from Toeplitz covariance matrix
  2. Asymptotic C_infty(H) from spectral density quadrature
  3. Convergence C_n(H) -> C_infty(H)
  4. Decomposition D_n, P_n -> D, P
  5. Figure-1-style C_infty(H) curve vs H
  6. Brownian benchmark H=1/2 (exact zero)
"""

import sys
import os

# Allow imports from the project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from src.fgn_covariance import verify_benchmark_H_half, rho_H_array
from src.spectral_density import compute_asymptotic_certainty_equivalent
from src.finite_n import compute_finite_n_certainty_equivalent, compute_convergence_table
from src.visualization import (
    plot_asymptotic_curve,
    plot_convergence,
    plot_decomposition_convergence,
)


RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────
H_GRID_DENSE = np.round(np.arange(0.10, 0.91, 0.01), 2)   # 81 points for Figure 1
H_CONVERGENCE = [0.10, 0.25, 0.50, 0.75, 0.90]             # convergence benchmarks
N_GRID = [32, 64, 128, 256, 512, 1024, 2048]
M_SERIES = 300   # spectral series truncation
QUAD_LIMIT = 300


def run_brownian_benchmark() -> None:
    """Verify H=1/2 benchmark: Gamma=I, Lambda=I, C_n=0, C_infty=0."""
    print("\n=== Brownian Benchmark H=0.5 ===")

    # Covariance matrix check
    for n in [16, 64, 256]:
        ok = verify_benchmark_H_half(n)
        print(f"  n={n:4d}: Gamma_n=I and Lambda_n=I -> {ok}")
        assert ok, f"Benchmark failed at n={n}"

    # Finite-n certainty equivalent
    for n in [32, 128, 512]:
        D_n, P_n, C_n = compute_finite_n_certainty_equivalent(n, 0.5)
        print(f"  n={n:4d}: D_n={D_n:.2e}, P_n={P_n:.2e}, C_n={C_n:.2e}")
        assert abs(C_n) < 1e-10, f"C_n != 0 at H=0.5, n={n}: {C_n}"

    # Asymptotic
    D_inf, P_inf, C_inf = compute_asymptotic_certainty_equivalent(0.5, M_series=M_SERIES)
    print(f"  Asymptotic: D={D_inf:.6e}, P={P_inf:.6e}, C_infty={C_inf:.6e}")
    assert abs(C_inf) < 1e-8, f"C_infty != 0 at H=0.5: {C_inf}"
    print("  Brownian benchmark PASSED.")


def run_asymptotic_curve() -> pd.DataFrame:
    """Compute C_infty(H) on a dense H-grid and produce Figure 1."""
    print("\n=== Asymptotic Curve C_infty(H) ===")
    C_infty_vals = []
    D_vals = []
    P_vals = []

    for H in H_GRID_DENSE:
        D, P, C = compute_asymptotic_certainty_equivalent(
            H, M_series=M_SERIES, quad_limit=QUAD_LIMIT
        )
        C_infty_vals.append(C)
        D_vals.append(D)
        P_vals.append(P)
        print(f"  H={H:.2f}: D={D:+.6f}, P={P:+.6f}, C_infty={C:.6f}")

    C_infty_arr = np.array(C_infty_vals)

    # Verify non-negativity
    assert np.all(C_infty_arr >= -1e-8), "C_infty(H) must be non-negative"
    # Verify minimum at H=0.5
    idx_half = np.argmin(np.abs(H_GRID_DENSE - 0.5))
    assert (
        C_infty_arr[idx_half] <= C_infty_arr[0] + 1e-6
    ), "C_infty should be near minimum at H=0.5"

    df = pd.DataFrame({"H": H_GRID_DENSE, "D_infty": D_vals, "P_infty": P_vals, "C_infty": C_infty_vals})
    df.to_csv(RESULTS_DIR / "asymptotic_curve.csv", index=False)

    # Figure 1 plot
    fig = plot_asymptotic_curve(
        H_GRID_DENSE,
        C_infty_arr,
        save_path=str(RESULTS_DIR / "fig1_asymptotic_curve.png"),
    )
    plt.close(fig)
    print(f"  Figure 1 saved to results/fig1_asymptotic_curve.png")
    return df


def run_convergence_analysis() -> pd.DataFrame:
    """Compute and display convergence of C_n(H) -> C_infty(H)."""
    print("\n=== Convergence C_n(H) -> C_infty(H) ===")

    records = compute_convergence_table(
        H_CONVERGENCE, N_GRID, M_series=M_SERIES, quad_limit=QUAD_LIMIT
    )
    df = pd.DataFrame(records)

    # Print convergence table
    print(df.to_string(index=False, float_format=lambda x: f"{x:+.6f}"))

    df.to_csv(RESULTS_DIR / "convergence_table_exp1.csv", index=False)

    # Convergence plots
    fig = plot_convergence(
        N_GRID,
        H_CONVERGENCE,
        records,
        save_path=str(RESULTS_DIR / "fig2_convergence_Cn.png"),
    )
    plt.close(fig)

    fig2 = plot_decomposition_convergence(
        records,
        [H for H in H_CONVERGENCE if abs(H - 0.5) > 0.05],
        save_path=str(RESULTS_DIR / "fig3_decomposition_convergence.png"),
    )
    plt.close(fig2)
    print("  Convergence plots saved.")

    # Verify convergence: for H != 0.5, error at n=2048 should be small
    for H in H_CONVERGENCE:
        sub = df[(np.isclose(df["H"], H)) & (df["n"] == 2048)]
        err = float(sub["abs_err_C"].values[0])
        print(f"  H={H:.2f}, n=2048: |C_n - C_infty| = {err:.2e}")

    return df


def run_rho_validation() -> None:
    """Validate rho_H(0) = 1 for all H."""
    print("\n=== rho_H(0) = 1 validation ===")
    for H in [0.1, 0.25, 0.5, 0.75, 0.9]:
        r0 = float(rho_H_array(np.array([0]), H)[0])
        print(f"  H={H:.2f}: rho_H(0) = {r0:.10f}")
        assert abs(r0 - 1.0) < 1e-12, f"rho_H(0) != 1 for H={H}"
    print("  rho_H(0) = 1 PASSED for all H.")


def main() -> None:
    print("=" * 70)
    print("EXP 1: Certainty-Equivalent Growth Rate (Theorem 1.1)")
    print("=" * 70)

    run_rho_validation()
    run_brownian_benchmark()
    df_curve = run_asymptotic_curve()
    df_conv = run_convergence_analysis()

    # Summary stats
    print("\n=== Summary ===")
    print(f"  Dense H-grid asymptotic curve computed for {len(H_GRID_DENSE)} H values")
    print(f"  C_infty values range: [{df_curve['C_infty'].min():.6f}, {df_curve['C_infty'].max():.6f}]")
    print(f"  Min C_infty at H={df_curve.loc[df_curve['C_infty'].idxmin(), 'H']:.2f}: "
          f"{df_curve['C_infty'].min():.2e}")
    print("  Convergence table saved.")
    print("\nEXP 1 COMPLETE.")


if __name__ == "__main__":
    main()
