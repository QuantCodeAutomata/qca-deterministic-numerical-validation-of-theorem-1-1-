# Deterministic Numerical Validation of Theorems 1.1 and 1.2

## Overview

This repository implements a **deterministic numerical validation** of two theorems from the theory of high-frequency exponential-utility maximization in a discrete-time market driven by fractional Brownian motion (fBm).

### Theorem 1.1 (Exp 1)
**High-frequency certainty-equivalent growth rate** for discretized fBm:

- Implements the exact finite-n optimal objective value formula based on the Toeplitz covariance matrix Γ_n^H and its inverse Λ_n^H.
- Numerically computes the asymptotic certainty-equivalent growth rate C∞(H) from the spectral density f_H via quadrature.
- Verifies convergence C_n(H) → C∞(H) as n → ∞.

### Theorem 1.2 (Exp 2)
**High-frequency limit of optimal positions** and white-noise-type covariance:

- Implements the exact finite-n optimal scaled position covariance via Σ_n = A Γ_n^H A^T.
- Verifies diagonal variances → σ_H² and off-diagonal covariances → 0 as n → ∞.

## Mathematical Setup

- **Risky asset**: S_t = B_t^H (fractional Brownian motion, Hurst H ∈ (0,1))
- **Savings account**: zero interest rate
- **Utility**: exponential utility with risk aversion α = 1
- **Time horizon**: T = 1
- **fGn covariance**: ρ_H(k) = 0.5(|k+1|^{2H} − 2|k|^{2H} + |k−1|^{2H})
- **Spectral density**: f_H(λ) = 2Γ(2H+1)sin(πH)(1−cos λ) · Σ_{m∈Z}|λ+2πm|^{−1−2H}

## Repository Structure

```
├── data/                   # Data directory (model-generated, no empirical data)
├── src/
│   ├── fgn_covariance.py   # fGn covariance, Toeplitz matrix, precision matrix
│   ├── spectral_density.py # Spectral density f_H, asymptotic integrals D/P/C∞
│   ├── finite_n.py         # Finite-n certainty equivalent C_n(H)
│   ├── positions.py        # Optimal position covariance Σ_n
│   └── visualization.py   # Plotting functions
├── exp/
│   ├── exp1_certainty_equivalent.py   # Experiment 1 runner
│   └── exp2_optimal_positions.py      # Experiment 2 runner
├── tests/
│   ├── test_fgn_covariance.py
│   ├── test_spectral_density.py
│   ├── test_finite_n.py
│   └── test_positions.py
├── results/
│   ├── RESULTS.md
│   ├── asymptotic_curve.csv
│   ├── convergence_table_exp1.csv
│   ├── position_covariance_convergence.csv
│   ├── sigma_H_squared.csv
│   └── figures (*.png)
└── README.md
```

## Installation

```bash
pip install numpy scipy matplotlib pandas pytest
```

All required packages are available in the default scientific Python environment.

## Usage

### Run Experiment 1 (Theorem 1.1)
```bash
python exp/exp1_certainty_equivalent.py
```

### Run Experiment 2 (Theorem 1.2)
```bash
python exp/exp2_optimal_positions.py
```

### Run Tests
```bash
pytest tests/ -v
```

## Key Results

- C∞(H) is nonnegative, vanishes at H=1/2, and is strictly positive away from 1/2
- C_n(H) converges to C∞(H) monotonically as n increases
- Position variances Var(φ_n(t)) converge to σ_H² for all interior times t
- Off-diagonal covariances decay to zero (white-noise structure)
- Brownian benchmark H=1/2: exact identity covariance, zero positions, zero gain

See `results/RESULTS.md` for detailed numerical findings.

## Methodology Notes

- Spectral density series truncated at |m| ≤ M = 300 (verified convergent to 1e-10)
- Adaptive quadrature via `scipy.integrate.quad` with tolerance 1.49e-10
- Toeplitz matrices built with `scipy.linalg.toeplitz`
- Log-determinant computed via Cholesky factorization: log det Γ = 2 Σ log(diag L)
- Precision matrix computed via Cholesky solves
- Fourier coefficients computed via FFT on a shifted grid avoiding λ=0
