"""Checks for the trace-ratio (constant-material) filter bound on ||L_W^{-1}||_2.

Heterogeneous MGT pencil of solver_check.py:  A = P(x)I + I(x)K0 + D(x)K1,  P = tau D^3 + alpha D^2.
Run next to solver_check.py:  OPENBLAS_NUM_THREADS=1 python constant_filter_bound.py

Statement checked (c = tr K1 / tr K0, gamma = c/(c+k), W^{-1} = I - gamma S_m, theta = alpha c - tau > 0):
  (i)   L_W = (W (x) I) M,  M = P (x) I + (I + cD) (x) S,  S = (k K0 + K1)/(c+k)   [exact identity];
  (ii)  ||L_W^{-1}||_2 = k/(c+k) max_j ||T_m(r_j)||_2,
        r_j(z) = (1 + c w)/(tau w^3 + alpha w^2 + s_j (1 + c w)),  w = (1-z)/k,  s_j = eig(S);
  (iii) ||L_W^{-1}||_2 <= k/(c+k) max_j sup_omega |r_j(i omega)| <= k / ((c+k) mu(s_min)),
        mu(s) = min(s/2, theta w1^3/(1 + c^2 w1^2)),  w1 = sqrt(s/(2 alpha)).
Also: a randomized parameter sweep of (iii), sharpness in the horizon, sensitivity to the
filter constant, the zero of the unfiltered symbol, and the case theta <= 0.
Writes results/constant_filter_bound.csv.

Manuscript notation (Section 5): c -> beta, S -> bar K, theta -> chi, mu(s) -> underline f_s;
Lemma 5.2, Theorem 5.3 and Proposition 5.4.
"""
import csv
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular

from solver_check import setup

TAU, ALPHA = 0.4, 1.2
OMEGA = np.concatenate([[0.0], np.logspace(-4, 5, 200001)])


def mu(s, c, tau=TAU, alpha=ALPHA):
    theta = alpha*c - tau
    w1 = np.sqrt(s/(2*alpha))
    return min(s/2, theta*w1**3/(1 + c*c*w1**2))


def imag_sup(s, c, tau=TAU, alpha=ALPHA):
    w = 1j*OMEGA
    return (np.abs(1 + c*w)/np.abs(tau*w**3 + alpha*w**2 + s*(1 + c*w))).max()


def toeplitz_norm(s, c, k, M, tau=TAU, alpha=ALPHA):
    """k/(c+k) ||T_M(r)||_2 for one spatial mode."""
    D = (np.eye(M) - np.eye(M, k=-1))/k
    F = tau*D@D@D + alpha*D@D + s*(np.eye(M) + c*D)
    return k/(c+k)*np.linalg.norm(solve_triangular(F, np.eye(M) + c*D, lower=True), 2)


def norm_Linv(m, eps, c, filtered=True):
    n, k, K0, K1, D, P = setup(m, eps)
    t0, t1 = np.trace(K0)/n, np.trace(K1)/n
    lam = np.linalg.eigvalsh(K0 - t0*np.eye(n) + (K1 - t1*np.eye(n))/k)
    X = P + t0*np.eye(m) + t1*D
    if filtered:
        g = c/(c+k)
        X = solve_triangular(np.eye(m) - g*np.eye(m, k=-1), X, lower=True, unit_diagonal=True)
    return max(np.linalg.norm(solve_triangular(X + l*np.eye(m), np.eye(m), lower=True), 2)
               for l in lam)


def identity_check(m, eps):
    n, k, K0, K1, D, P = setup(m, eps)
    I = np.eye
    t0, t1 = np.trace(K0)/n, np.trace(K1)/n
    c = t1/t0
    S = (k*K0 + K1)/(c+k)
    W = np.linalg.inv(I(m) - c/(c+k)*I(m, k=-1))
    L = np.kron(W@(P + t0*I(m) + t1*D), I(n)) + np.kron(I(m), K0 - t0*I(n) + (K1 - t1*I(n))/k)
    M = np.kron(P, I(n)) + np.kron(I(m) + c*D, S)
    return np.linalg.norm(L - np.kron(W, I(n))@M)/np.linalg.norm(L)


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    for m in (8, 16):
        print('identity (i), m=%d: |L_W - W_s M|/|L_W| = %.1e' % (m, identity_check(m, .6)))
    rows = []
    for m in (16, 32, 64, 128, 256):
        for eps in (.25, .6, .9):
            n, k, K0, K1, D, P = setup(m, eps)
            c = np.trace(K1)/np.trace(K0)
            s = np.linalg.eigvalsh(k*K0 + K1)/(c+k)
            exact = norm_Linv(m, eps, c)
            symbol = k/(c+k)*max(imag_sup(x, c) for x in s)
            explicit = k/((c+k)*mu(s.min(), c))
            rows.append((m, eps, c, s.min(), exact, symbol, explicit, exact/k))
            print('m=%3d eps=%.2f c=%.12f s_min=%.3f |L^-1|=%.4g symbol=%.4g explicit=%.4g |L^-1|/k=%.3f'
                  % rows[-1])
            assert exact <= symbol*(1 + 1e-10) <= explicit*(1 + 1e-10)
    rng = np.random.default_rng(7)
    worst, bad = 0., 0
    for _ in range(600):
        tau = rng.uniform(.01, 2); c = rng.uniform(.01, 2); alpha = tau/c*rng.uniform(1.0005, 5)
        s = 10**rng.uniform(-3, 4); k = 10**rng.uniform(-3, 0); M = int(rng.integers(4, 300))
        r = toeplitz_norm(s, c, k, M, tau, alpha)*(c+k)*mu(s, c, tau, alpha)/k
        bad += r > 1 + 1e-10
        worst = max(worst, r)
    print('random sweep of (iii), 600 cases with theta>0: violations %d, max ratio %.3f' % (bad, worst))
    k, s, c = 1/64, 11.2, .35
    z = np.exp(1j*np.linspace(0, np.pi, 400001)); w = (1-z)/k
    disc = k/(c+k)*(np.abs(1 + c*w)/np.abs(TAU*w**3 + ALPHA*w**2 + s*(1 + c*w))).max()
    for M in (64, 256, 1024, 4096):
        print('sharpness in T (k=1/64, s=11.2): T=%5.1f  ||T_M||/H-infinity = %.4f'
              % (M*k, toeplitz_norm(s, c, k, M)/disc))
    for m in (16, 32, 64, 128):
        print('filter constant c*(0.99, 1, 1.01), m=%3d, eps=0.6:' % m,
              ['%.3g' % norm_Linv(m, .6, .35*f) for f in (.99, 1., 1.01)])
    for m in (16, 32, 64):
        n, k, K0, K1, D, P = setup(m, .6)
        t0, t1 = np.trace(K0)/n, np.trace(K1)/n
        lam = np.linalg.eigvalsh(K0 - t0*np.eye(n) + (K1 - t1*np.eye(n))/k).min()
        wz = np.poly1d([-1/k, 1/k])
        p = TAU*wz**3 + ALPHA*wz**2 + t1*wz + t0 + lam
        real01 = [r.real for r in p.roots if abs(r.imag) < 1e-10 and 0 < r.real < 1]
        print('W=I, m=%d: t0+lambda_min = %.1f < 0, real zero in (0,1): %s, |L_I^-1| = %.3g'
              % (m, t0 + lam, ['%.4f' % r for r in real01], norm_Linv(m, .6, None, filtered=False)))
    for tau in (.40, .42, .45, .50):
        print('theta=%+.3f, k=1/64, s=11.2, T=1,16,64:' % (ALPHA*.35 - tau),
              ['%.3g' % toeplitz_norm(11.2, .35, 1/64, M, tau) for M in (64, 1024, 4096)])
    out = root/'results'/'constant_filter_bound.csv'
    out.parent.mkdir(exist_ok=True)
    with out.open('w', newline='') as fh:
        wr = csv.writer(fh)
        wr.writerow(['m', 'contrast', 'c', 's_min', 'norm_Linv', 'symbol_bound', 'explicit_bound',
                     'norm_Linv_over_k'])
        wr.writerows(rows)
