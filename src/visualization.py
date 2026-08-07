"""
Visualization functions for fBm theorem validation experiments.

Produces:
  - Figure 1 style: C_infty(H) vs H asymptotic curve
  - Convergence plots: C_n(H) -> C_infty(H) for each H
  - Decomposition plots: D_n, P_n -> D, P
  - Position covariance convergence plots
  - Auxiliary process covariance decay plots
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd
from pathlib import Path
from typing import Optional


def plot_asymptotic_curve(
    H_grid: np.ndarray,
    C_infty_values: np.ndarray,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot the asymptotic certainty-equivalent growth rate C_infty(H) vs H.

    Mimics Figure 1 from the paper: nonnegative curve, zero at H=0.5,
    increasing away from 1/2.

    Parameters
    ----------
    H_grid : np.ndarray
        Array of Hurst parameter values.
    C_infty_values : np.ndarray
        Corresponding C_infty(H) values.
    save_path : str, optional
        File path to save the figure.

    Returns
    -------
    plt.Figure
        The matplotlib Figure object.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(H_grid, C_infty_values, "b-", linewidth=2, label=r"$C_\infty(H)$")
    ax.axvline(x=0.5, color="r", linestyle="--", linewidth=1, label=r"$H=\frac{1}{2}$ (Brownian)")
    ax.axhline(y=0.0, color="k", linestyle=":", linewidth=0.8)
    ax.set_xlabel(r"Hurst parameter $H$", fontsize=13)
    ax.set_ylabel(r"$C_\infty(H)$", fontsize=13)
    ax.set_title(
        r"Asymptotic certainty-equivalent growth rate $C_\infty(H)$", fontsize=14
    )
    ax.legend(fontsize=12)
    ax.set_xlim(H_grid[0], H_grid[-1])
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_convergence(
    n_values: list[int],
    H_values: list[float],
    convergence_data: list[dict],
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot C_n(H) vs n for each H, with C_infty(H) as horizontal dashed line.

    Parameters
    ----------
    n_values : list of int
        Grid of matrix sizes.
    H_values : list of float
        Hurst parameters tested.
    convergence_data : list of dict
        Output of compute_convergence_table.
    save_path : str, optional
        File path to save the figure.

    Returns
    -------
    plt.Figure
    """
    import pandas as pd

    df = pd.DataFrame(convergence_data)
    n_H = len(H_values)
    fig, axes = plt.subplots(1, n_H, figsize=(4 * n_H, 4), sharey=False)
    if n_H == 1:
        axes = [axes]

    for ax, H in zip(axes, H_values):
        sub = df[np.isclose(df["H"], H)]
        C_inf_val = sub["C_infty"].iloc[0]
        ax.plot(sub["n"], sub["C_n"], "bo-", markersize=4, linewidth=1.5, label=r"$C_n(H)$")
        ax.axhline(y=C_inf_val, color="r", linestyle="--", linewidth=1.5,
                   label=rf"$C_\infty$={C_inf_val:.4f}")
        ax.set_xscale("log", base=2)
        ax.set_xlabel(r"$n$ (matrix size)", fontsize=11)
        ax.set_ylabel(r"$C_n(H)$", fontsize=11)
        ax.set_title(rf"$H = {H:.2f}$", fontsize=12)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    fig.suptitle(r"Convergence of $C_n(H) \to C_\infty(H)$", fontsize=14, y=1.02)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_decomposition_convergence(
    convergence_data: list[dict],
    H_values: list[float],
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot D_n and P_n convergence to D and P for selected H values.

    Parameters
    ----------
    convergence_data : list of dict
        Output of compute_convergence_table.
    H_values : list of float
        Hurst parameters to display.
    save_path : str, optional
        File path to save the figure.

    Returns
    -------
    plt.Figure
    """
    import pandas as pd

    df = pd.DataFrame(convergence_data)
    n_H = len(H_values)
    fig, axes = plt.subplots(2, n_H, figsize=(4 * n_H, 7))
    if n_H == 1:
        axes = axes[:, np.newaxis]

    for col, H in enumerate(H_values):
        sub = df[np.isclose(df["H"], H)].sort_values("n")
        D_inf = sub["D_infty"].iloc[0]
        P_inf = sub["P_infty"].iloc[0]

        ax0 = axes[0, col]
        ax0.plot(sub["n"], sub["D_n"], "go-", markersize=4, linewidth=1.5, label=r"$D_n(H)$")
        ax0.axhline(y=D_inf, color="r", linestyle="--", linewidth=1.5,
                    label=rf"$D(\infty)$={D_inf:.4f}")
        ax0.set_xscale("log", base=2)
        ax0.set_xlabel(r"$n$", fontsize=10)
        ax0.set_ylabel(r"$D_n(H)$", fontsize=10)
        ax0.set_title(rf"$D_n(H)$, $H={H:.2f}$", fontsize=11)
        ax0.legend(fontsize=8)
        ax0.grid(True, alpha=0.3)

        ax1 = axes[1, col]
        ax1.plot(sub["n"], sub["P_n"], "ms-", markersize=4, linewidth=1.5, label=r"$P_n(H)$")
        ax1.axhline(y=P_inf, color="r", linestyle="--", linewidth=1.5,
                    label=rf"$P(\infty)$={P_inf:.4f}")
        ax1.set_xscale("log", base=2)
        ax1.set_xlabel(r"$n$", fontsize=10)
        ax1.set_ylabel(r"$P_n(H)$", fontsize=10)
        ax1.set_title(rf"$P_n(H)$, $H={H:.2f}$", fontsize=11)
        ax1.legend(fontsize=8)
        ax1.grid(True, alpha=0.3)

    fig.suptitle(r"Decomposition convergence: $D_n \to D$, $P_n \to P$", fontsize=13, y=1.01)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_position_covariance_convergence(
    n_values: list[int],
    times: list[float],
    H: float,
    sigma_H2: float,
    scan_data: list[dict],
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot diagonal variances Var(phi_n(t)) and max off-diagonal vs n.

    Parameters
    ----------
    n_values : list of int
        Matrix sizes.
    times : list of float
        Interior times.
    H : float
        Hurst parameter.
    sigma_H2 : float
        Asymptotic variance target.
    scan_data : list of dict
        Output of compute_position_covariance_scan.
    save_path : str, optional
        File path to save the figure.

    Returns
    -------
    plt.Figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ns = [d["n"] for d in scan_data]
    colors = plt.cm.tab10(np.linspace(0, 0.7, len(times)))

    # Diagonal variances
    ax0 = axes[0]
    for ti_idx, t in enumerate(times):
        diag_vals = [d["diag_vars"][ti_idx] for d in scan_data]
        ax0.plot(ns, diag_vals, "o-", color=colors[ti_idx], markersize=4,
                 linewidth=1.5, label=rf"$t={t:.2f}$")
    ax0.axhline(y=sigma_H2, color="r", linestyle="--", linewidth=1.5,
                label=rf"$\sigma_H^2 = {sigma_H2:.4f}$")
    ax0.set_xscale("log", base=2)
    ax0.set_xlabel(r"$n$", fontsize=12)
    ax0.set_ylabel(r"$\mathrm{Var}(\phi_n(t))$", fontsize=12)
    ax0.set_title(rf"Diagonal variance convergence, $H={H:.2f}$", fontsize=12)
    ax0.legend(fontsize=9)
    ax0.grid(True, alpha=0.3)

    # Max off-diagonal
    ax1 = axes[1]
    off_diags = [d["max_off_diag"] for d in scan_data]
    ax1.plot(ns, off_diags, "rd-", markersize=5, linewidth=1.5,
             label=r"max $|\Sigma_n^{off}|$")
    ax1.axhline(y=0, color="k", linestyle=":", linewidth=0.8)
    ax1.set_xscale("log", base=2)
    ax1.set_xlabel(r"$n$", fontsize=12)
    ax1.set_ylabel(r"Max off-diagonal $|\Sigma_n|$", fontsize=12)
    ax1.set_title(rf"Off-diagonal decay, $H={H:.2f}$", fontsize=12)
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    fig.suptitle(
        rf"Position covariance structure, $H={H:.2f}$", fontsize=13, y=1.01
    )
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_auxiliary_covariance_decay(
    lags: np.ndarray,
    cov_values: np.ndarray,
    H: float,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot Cov(Y_0, Y_m) vs lag m for the auxiliary process diagnostic.

    Parameters
    ----------
    lags : np.ndarray
        Lag values.
    cov_values : np.ndarray
        Covariance values.
    H : float
        Hurst parameter.
    save_path : str, optional
        File path to save the figure.

    Returns
    -------
    plt.Figure
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(lags, cov_values, color="steelblue", alpha=0.7, label=r"$\mathrm{Cov}(Y_0, Y_m)$")
    ax.axhline(y=0, color="k", linestyle="-", linewidth=0.8)
    ax.set_xlabel(r"Lag $m$", fontsize=12)
    ax.set_ylabel(r"$\mathrm{Cov}(Y_0, Y_m)$", fontsize=12)
    ax.set_title(
        rf"Auxiliary process covariance decay, $H={H:.2f}$", fontsize=13
    )
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
