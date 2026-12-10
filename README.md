# Optimal causal temporal normalization of space-time operators with mixed derivatives: code and data

This repository contains the scripts and outputs behind every table, figure and number of the article

> J. A. Conejero, A. Falcó and M. Martínez-García, *Optimal causal temporal normalization of space-time operators with mixed derivatives*,

and of its supplementary material. Section, table, theorem and figure numbers below refer to the article.

## Contents

- `*.py`: the scripts listed below.
- `results/`: CSV outputs of the scripts, as used in the article.
- `figures/`: PDF figures produced by the scripts.
- `run_all.sh`: runs every script in order.
- `requirements.txt`, `CITATION.cff`, `LICENSE`.

## Reproducing the calculations

Install the dependencies with `pip install -r requirements.txt` and run `./run_all.sh` from this directory; set `PYTHON` to choose the interpreter, for example `PYTHON=python3 ./run_all.sh`. The full run takes several minutes, most of it in `solver_large.py`. The supplied output was generated with Python 3.12.14, NumPy 2.5.3, SciPy 1.18.1 and Matplotlib 3.11.1. Quantities at roundoff level (about 1e-13 and below) and the unfiltered GMRES runs, whose preconditioner is numerically singular, may differ slightly between library versions. Each script writes to `results/` and, where applicable, `figures/` next to itself. No external data are required. The individual commands are

```sh
export OPENBLAS_NUM_THREADS=1
python verify_displayed_matrices.py
python experiments.py
python causal_checks.py
python vwe_gain.py
python solver_check.py
python greedy_check.py
python constant_filter_bound.py
python algorithm_check.py
python gmres_bound_check.py
python solver_large.py
python split_errors.py
```

| Script | Outputs and checks |
|---|---|
| `verify_displayed_matrices.py` | Checks the displayed operators on the four-time-level grid against direct Kronecker assembly, including the normalized VWE factor, the heterogeneous filter and the finite-window gain. |
| `experiments.py` | Two-mode manufactured solutions for four PDEs, direct projection/solve checks, heterogeneous defect and unconstrained-entry least-squares cross-check. Writes `manufactured.csv`, `global_checks.csv`, `heterogeneous.csv`, `optimality_check.csv` and two figures. |
| `causal_checks.py` | Fixed-space time refinement and an independent two-lag Cholesky, Bellman and least-squares comparison in `causal_checks.csv`. |
| `vwe_gain.py` | Finite-window singular gains and exact envelopes in `vwe_gain.csv`. Produces `vwe_gain.pdf`. |
| `solver_check.py` | Right-preconditioned GMRES for three temporal multipliers and five loads (seeds 2026–2030), with the original residual and SciPy convergence flag, plus a block time-stepping reference. Writes `solver_check.csv` (seed 2026), `solver_seeds.csv` (all loads) and `solver_conditioning.csv` (exact `‖L_W‖₂`, `‖L_W⁻¹‖₂`, `‖W‖₂` and, for `W=I`, the smallest modulus of a zero of the temporal symbol). |
| `greedy_check.py` | Supplementary material, Section S1 and Figure S1. Pure greedy rank-one updates (ALS) on the original and temporally normalized systems for MGT, VWE and heterogeneous MGT, compared with the truncated SVD. Writes `greedy_check.csv` and `greedy_rank.pdf`. |
| `constant_filter_bound.py` | Checks Lemma 4.2, Theorem 4.3 and Proposition 4.4 (trace-ratio filter, Section 4; the numerical counterpart is Section 6.4): the factorization L_W = (W⊗I)M, the exact ‖L_W⁻¹‖₂ against the symbol and explicit bounds for m = 16–256, a randomized sweep of the explicit bound, sharpness in the horizon, sensitivity to the filter constant, the zero of the unfiltered symbol and the case χ ≤ 0. In the code, `c`, `S`, `theta` and `mu` stand for β, K̄, χ and the lower bound f̲ of the manuscript. Writes `constant_filter_bound.csv`. Imports `setup` from `solver_check.py`. |
| `algorithm_check.py` | Implements Algorithm 1 (Frobenius-optimal filter from three spatial inner products and an O(m) recurrence) and Algorithm 2 (application of L_W⁻¹ through X_W + λI = W(T₀ + λL), linear in m) and compares them with the dense formulas for m = 16–256. Writes `algorithm_check.csv` with relative errors and indicative single-thread timings of Algorithm 2 and of the dense reference. Imports `setup` and `unit_filter` from `solver_check.py`. |
| `gmres_bound_check.py` | Checks Corollary 4.5 for m = 16–128: ‖E‖₂ and its face bound, the bound ν and the exact ν\*, the GMRES history (seed 2026), the predicted number of steps and the largest ratio of the residual to its bound. Writes `gmres_bound.csv`. Imports `setup` from `solver_check.py`. |
| `solver_large.py` | Manuscript Table 5: trace-ratio and Frobenius-optimal filters (Algorithm 2) against the block circulant and block α-circulant (α = √k) preconditioners, in 1D for m = 16–256 and in 2D (anisotropic separable medium) for m = 16–64, plus block time stepping. Writes `solver_large.csv` with iterations, residuals and indicative single-thread timings. Run `python solver_large.py 1:256` (dimension:m) to recompute a single case. Imports `algorithm1` from `algorithm_check.py`. |
| `split_errors.py` | Separates the temporal and spatial errors of the manufactured solutions (Section 6.2): refinement in time with n = 1023 fixed (all-at-once normalized solver) and in space with m = 65536 fixed (derivative-chain solver). Writes `split_errors.csv`. Imports from `experiments.py`. |

Every tabulated field error is relative to the sampled exact solution. The original matrix defect, the field error and the solver residual are distinct quantities (Table 1 of the article). The simulations use dimensionless parameters and no experimental measurements. The timings in `algorithm_check.csv` and `solver_large.csv` are indicative single-thread wall-clock times of a Python implementation.

## License

The code is released under the MIT License; see `LICENSE`. The CSV outputs and figures are distributed under the same terms.
