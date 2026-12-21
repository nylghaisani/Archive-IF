# Fast Retraining of Loan Default Predictors Using Extreme Learning Machine Solved via LU Decomposition with Partial Pivoting

Source code for the paper of the same title, written for **IF2123 Aljabar Linier dan Geometri** (Semester I 2026/2027), Program Studi Teknik Informatika, Institut Teknologi Bandung.

**Author:** Nayla Putri Ghaisani (13525140)

## Overview

An Extreme Learning Machine (ELM) is a single-hidden-layer neural network whose hidden weights are random and frozen. Training it therefore reduces to one system of linear equations, the ridge-regularized normal equations

$$(H^\top H + \lambda I)\,\boldsymbol\beta = H^\top \mathbf t .$$

This repository solves that system with a **self-implemented LU decomposition with partial pivoting** ($PA = LU$, then forward and back substitution) and studies its accuracy, speed, and numerical conditioning on a loan default prediction task.

## Repository contents

| File | Description |
|---|---|
| `elm_lu.py` | All code: LU decomposition, substitutions, ELM training and prediction, accumulated-statistics update, and experiments E1–E5 |
| `default_of_credit_card_clients.csv` | Dataset (30,000 clients, 23 features, binary default label) |
| `requirements.txt` | Python dependencies |
| `results/run_log.txt` | Terminal output of the full run reported in the paper |
| `results/plot_kappa_lambda.png` | Condition number of $A$ versus $\lambda$ (E3) |

## Main functions in `elm_lu.py`

| Function | Purpose |
|---|---|
| `lu_decompose(A, pivot=True)` | Factorizes $PA = LU$ with partial pivoting; $P$ is stored as a permutation vector; raises an error on a near-zero pivot |
| `forward_substitution(L, b, P)` | Solves $L\mathbf y = P\mathbf b$ |
| `backward_substitution(U, y)` | Solves $U\mathbf x = \mathbf y$ |
| `lu_solve(A, b, pivot=True)` | Combines the three steps above |
| `elm_fit(X, t, L, lam, seed)` | Builds $H$, forms $A = H^\top H + \lambda I$ and $\mathbf c = H^\top \mathbf t$, solves for $\boldsymbol\beta$ |
| `elm_predict(X, W, b, beta)` | Returns scores and labels (class 1 if score ≥ 0.5) |
| `update_statistics(...)` | Adds a new batch to $H^\top H$ and $H^\top \mathbf t$, then refactors once |

## How to run

Requires Python 3.9 or newer.

```bash
pip install -r requirements.txt
python elm_lu.py
```

The CSV must be in the same folder as `elm_lu.py`. A full run takes a few minutes on a laptop; most of the time is spent on $L = 2000$ in E1 and E2. The script prints the results of all experiments and saves `plot_kappa_lambda.png`.

## Experiments

| ID | Question | Setting |
|---|---|---|
| E1 | Effect of the number of hidden neurons | $L = 50, \dots, 2000$, $\lambda = 10^{-2}$, 5 seeds |
| E2 | Own LU vs. `numpy.linalg.solve` (residual, solution difference, time) | $L = 250, \dots, 2000$ |
| E3 | Effect of $\lambda$ on $\kappa_2(A)$; LU with vs. without pivoting | $L = 500$, $\lambda = 10^{-2}, \dots, 10^{6}$ |
| E3b | When pivoting matters | $2\times2$ matrix with a tiny first pivot |
| E4 | ELM–LU vs. backpropagation (MLP + Adam) | $L = 500$, 5 seeds |
| E5 | Model update after new data arrive | 50% initial data + 4 batches |

All metrics are deterministic for the fixed seeds (42–46). Timings depend on the machine.

## Main results

From the run in `results/run_log.txt` (Lenovo IdeaPad, AMD Ryzen 5 8645HS, 14 GB RAM, Windows 11):

- The own LU reaches relative residuals of $10^{-16}$–$10^{-15}$ and agrees with `numpy.linalg.solve` to within $2.1\times10^{-12}$. It is as fast as the library at $L = 250$ but 5–128× slower for $L \ge 500$, because the library uses optimized, multi-core LAPACK.
- At $L = 500$, ELM–LU matches the MLP in accuracy (0.816), F1 (0.458 vs. 0.453), and AUC (0.757 vs. 0.756), trains about 9× faster, and is more stable across seeds.
- Increasing $\lambda$ from $10^{-2}$ to $10^{6}$ lowers $\kappa_2(A)$ from $7.3\times10^{4}$ to 54, but F1 drops once $\lambda > 10^{3}$.
- Pivoting makes no difference for the symmetric positive definite $A$, but is essential when a pivot is small (E3b).
- Updating the model with accumulated statistics is about 15× faster than retraining the MLP.

## Dataset

I.-C. Yeh, "Default of credit card clients," UCI Machine Learning Repository, 2009. https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients (licensed under CC BY 4.0).

The data come from credit card clients in Taiwan and are used here as a public stand-in for online-loan data.

## Links

- Paper (PDF): *to be added*
- Video demonstration (YouTube): https://youtu.be/cpQtXXwf6Mc
