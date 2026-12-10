"""Checks Algorithms 1 and 2 of the manuscript against the dense formulas.

Algorithm 1 computes the Frobenius-optimal filter of Theorem 3.1 from three
spatial inner products and an O(m) recurrence, without forming G and H.
Algorithm 2 applies L_W^{-1} through
    X_W + lambda I = W T_lambda,   T_lambda = P + t0 I + t1 D + lambda (I - B),
so each spatial mode costs one bidiagonal product and one banded lower
triangular solve; the dense temporal factor X_W is never formed.
Run next to solver_check.py:  OPENBLAS_NUM_THREADS=1 python algorithm_check.py
Writes results/algorithm_check.csv (relative errors and single-thread wall-clock
times of Algorithm 2 and of the dense reference that forms X_W; timings are indicative).
"""
import csv
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, solve_banded, solve_triangular
import scipy.sparse as sp

from solver_check import setup, unit_filter


def algorithm1(K0, K1, k, m):
    """Filter coefficients gamma_1..gamma_{m-1} and squared defect (Algorithm 1)."""
    n = K0.shape[0]
    t0, t1 = K0.diagonal().sum()/n, K1.diagonal().sum()/n
    s00 = K0.multiply(K0).sum() - n*t0*t0        # ||K0°||_F^2
    s01 = K0.multiply(K1).sum() - n*t0*t1        # <K0°, K1°>_F
    s11 = K1.multiply(K1).sum() - n*t1*t1        # ||K1°||_F^2
    g11 = s00 + 2*s01/k + s11/k**2
    g12 = s01/k + s11/k**2
    g22 = s11/k**2
    gperp = (s00*s11 - s01**2)/k**2              # g11 g22 - g12^2, cancellation-free
    gamma, v, total = np.empty(m-1), 0.0, 0.0
    for j in range(m-1):
        gamma[j] = g12/(g11 + v)
        v = (gperp + g22*v)/(g11 + v)
        total += v
    return gamma, total, (t0, t1)


def algorithm2(R, gamma, P_band, t, D_band, lambdas, V):
    """Apply L_W^{-1} to R (m x n) with W = (I - B)^{-1} (Algorithm 2)."""
    m = R.shape[0]
    t0, t1 = t
    Y = R @ V                                    # spatial transform
    Y[1:] -= gamma[:, None]*Y[:-1]               # multiply by W^{-1} = I - B
    for j, lam in enumerate(lambdas):            # n independent banded solves
        ab = P_band.copy()
        ab[0] += t0 + t1*D_band[0] + lam
        ab[1] += t1*D_band[1]
        ab[1, :-1] -= lam*gamma
        Y[:, j] = solve_banded((3, 0), ab, Y[:, j])
    return Y @ V.T


def banded(M, lower):
    m = len(M)
    ab = np.zeros((lower+1, m))
    for d in range(lower+1):
        ab[d, :m-d] = np.diag(M, -d)
    return ab


if __name__ == '__main__':
    rows = []
    for m in (16, 32, 64, 128, 256):
        for eps in (0.25, 0.6, 0.9):
            n, k, K0, K1, D, P = setup(m, eps)
            gamma, total, t = algorithm1(sp.csr_matrix(K0), sp.csr_matrix(K1), k, m)
            Wi = unit_filter(K0, K1, m, k)
            err_gamma = np.max(np.abs(-np.diag(Wi, -1) - gamma))/np.max(np.abs(gamma))
            G = K0 + K1/k; G = G - np.eye(n)*np.trace(G)/n
            lambdas, V = eigh(G)
            R = np.random.default_rng(2026).standard_normal((m, n))
            # dense reference: X_W = W (P + t0 I + t1 D), solves with X_W + lambda I
            start = time.perf_counter()
            XW = solve_triangular(Wi, P + t[0]*np.eye(m) + t[1]*D, lower=True, unit_diagonal=True)
            ref = R @ V
            for j, lam in enumerate(lambdas):
                ref[:, j] = solve_triangular(XW + lam*np.eye(m), ref[:, j], lower=True)
            ref = ref @ V.T
            dense_elapsed = time.perf_counter() - start
            P_band, D_band = banded(P, 3), banded(D, 3)
            start = time.perf_counter()
            out = algorithm2(R, gamma, P_band, t, D_band, lambdas, V)
            elapsed = time.perf_counter() - start
            err_apply = np.linalg.norm(out - ref)/np.linalg.norm(ref)
            rows.append((m, n, eps, err_gamma, err_apply, elapsed, dense_elapsed))
            print('m=%4d eps=%.2f  gamma rel.err %.1e  apply rel.err %.1e  time %.4fs  dense %.4fs'
                  % (m, eps, err_gamma, err_apply, elapsed, dense_elapsed))
    out = Path(__file__).resolve().parent/'results'/'algorithm_check.csv'
    with out.open('w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['m', 'n', 'contrast', 'gamma_rel_error', 'apply_rel_error', 'apply_seconds', 'dense_seconds'])
        w.writerows(rows)
