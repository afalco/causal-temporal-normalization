"""Projected Kronecker-sum preconditioners versus block alpha-circulant baselines.

Heterogeneous MGT pencil A = P (x) I + I (x) K0 + D (x) K1 with P = 0.4 D^3 + 1.2 D^2,
in one space dimension (m = 16..256, as in solver_check.py) and in two space dimensions
(anisotropic coefficients rho(x) in the x-direction and rho(y) in the y-direction, so that
K_i = K_ix (x) I + I (x) K_iy and the spatial eigenvectors are Kronecker products).

Preconditioners, all applied on the right with GMRES(m+2), x0 = 0, at most 3 cycles,
tolerance 1e-8 on the original residual:
  trace-ratio : W = (I - beta/(beta+k) S)^{-1}, applied with Algorithm 2;
  optimal     : Frobenius-optimal W of Theorem 4.1 (Algorithm 1), applied with Algorithm 2;
  circulant   : block circulant (alpha = 1) of McDonald, Pestana and Wathen;
  alpha-circ  : block alpha-circulant with alpha = sqrt(k) (Lin and Ng).
A block forward substitution (time stepping) is the direct reference.
Timings are single-thread wall-clock times in Python and only indicative.
Run next to solver_check.py and algorithm_check.py:
  OPENBLAS_NUM_THREADS=1 python solver_large.py
Writes results/solver_large.csv.
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.linalg import eigh, solve_banded
from scipy.sparse.linalg import LinearOperator, gmres, splu

from algorithm_check import algorithm1

TAU, ALPHA = 0.4, 1.2
SEEDS = (2026, 2027, 2028, 2029, 2030)


def stiffness1d(faces, h):
    main = (faces[:-1] + faces[1:]) / h**2
    off = -faces[1:-1] / h**2
    return sp.diags([off, main, off], [-1, 0, 1], format='csr')


def temporal(m, k):
    D = (np.eye(m) - np.eye(m, k=-1)) / k
    P = TAU*(D @ D @ D) + ALPHA*(D @ D)
    return D, P


def problem(m, contrast, dim):
    n1 = m - 1
    k = h = 1/m
    faces = (np.arange(n1+1) + 0.5)*h
    r0 = 1 + .35*np.cos(2*np.pi*faces)
    r1 = .35*r0*(1 + contrast*np.sin(2*np.pi*faces))
    K0x, K1x = stiffness1d(r0, h), stiffness1d(r1, h)
    if dim == 1:
        parts = ([K0x], [K1x])
        K0, K1 = K0x, K1x
    else:
        Iy = sp.identity(n1, format='csr')
        K0y, K1y = stiffness1d(r0, h), .35*stiffness1d(r0, h)
        K0 = (sp.kron(K0x, Iy) + sp.kron(Iy, K0y)).tocsr()
        K1 = (sp.kron(K1x, Iy) + sp.kron(Iy, K1y)).tocsr()
        parts = ([K0x, K0y], [K1x, K1y])
    D, P = temporal(m, k)
    return k, K0, K1, parts, D, P


def spatial_basis(parts, k):
    """Eigenpairs of G = (K0 + K1/k)°, using the Kronecker-sum structure in 2D."""
    blocks = [(a + b/k).toarray() for a, b in zip(*parts)]
    eig = [eigh(B) for B in blocks]
    if len(eig) == 1:
        lam, V = eig[0]
        lam = lam - lam.mean()
        return lam, (V,)
    (lx, Vx), (ly, Vy) = eig
    lam = (lx[:, None] + ly[None, :]).ravel()
    return lam - lam.mean(), (Vx, Vy)


def transform(X, V, inverse=False):
    if len(V) == 1:
        return X @ (V[0].T if inverse else V[0])
    Vx, Vy = V
    m = X.shape[0]
    nx, ny = Vx.shape[0], Vy.shape[0]
    Y = X.reshape(m, nx, ny)
    if inverse:
        Y = np.einsum('aij,ki,lj->akl', Y, Vx, Vy, optimize=True)
    else:
        Y = np.einsum('aij,ik,jl->akl', Y, Vx, Vy, optimize=True)
    return Y.reshape(m, nx*ny)


def band(M, lower=3):
    m = len(M)
    ab = np.zeros((lower+1, m))
    for d in range(lower+1):
        ab[d, :m-d] = np.diag(M, -d)
    return ab


def projected(m, k, K0, K1, D, P, lam, V, gamma):
    """Right preconditioner L_W^{-1} (W (x) I) for W^{-1} = I - B, B with subdiagonal gamma.

    By (4.x), (X_W + lambda I)^{-1} W = (T0 + lambda L)^{-1}, so step 2 of Algorithm 2
    cancels against W and only steps 1, 3 and 4 remain."""
    n = K0.shape[0]
    t0, t1 = K0.diagonal().sum()/n, K1.diagonal().sum()/n
    T0 = band(P + t0*np.eye(m) + t1*D)
    bands = []
    for l in lam:
        ab = T0.copy()
        ab[0] += l
        ab[1, :-1] -= l*gamma
        bands.append(ab)
    def apply(R):
        Y = transform(R, V)
        for j, ab in enumerate(bands):
            Y[:, j] = solve_banded((3, 0), ab, Y[:, j], check_finite=False)
        return transform(Y, V, inverse=True)
    return apply


def circulant(m, k, K0, K1, D, P, alpha):
    """Block alpha-circulant preconditioner, diagonalized in time by the FFT."""
    g = alpha**(np.arange(m)/m)
    lp = np.fft.fft(g*P[:, 0])
    ld = np.fft.fft(g*D[:, 0])
    n = K0.shape[0]
    I = sp.identity(n, format='csc')
    lus = [splu((lp[j]*I + K0 + ld[j]*K1).tocsc().astype(complex)) for j in range(m)]
    def apply(R):
        Z = np.fft.fft(g[:, None]*R, axis=0)
        for j, lu in enumerate(lus):
            Z[j] = lu.solve(Z[j])
        return (np.fft.ifft(Z, axis=0)/g[:, None]).real
    return apply


def time_stepping(m, K0, K1, D, P, F):
    n = K0.shape[0]
    lu = splu((P[0, 0]*sp.identity(n) + K0 + D[0, 0]*K1).tocsc())
    X = np.zeros((m, n))
    for i in range(m):
        rhs = F[i].copy()
        for j in range(max(0, i-3), i):
            rhs -= P[i, j]*X[j]
            if D[i, j]:
                rhs -= D[i, j]*(K1 @ X[j])
        X[i] = lu.solve(rhs)
    return X


def run(m, contrast, dim, seeds):
    k, K0, K1, parts, D, P = problem(m, contrast, dim)
    n = K0.shape[0]
    def applyA(u):
        X = u.reshape(m, n)
        return (P @ X + (K0 @ X.T).T + (K1 @ (D @ X).T).T).ravel()
    A = LinearOperator((m*n, m*n), matvec=applyA, dtype=float)
    rows = []
    t = time.perf_counter()
    lam, V = spatial_basis(parts, k)
    t_basis = time.perf_counter() - t
    beta = K1.diagonal().sum()/K0.diagonal().sum()
    gamma_opt, _, _ = algorithm1(K0, K1, k, m)
    makers = {
        'trace-ratio': lambda: projected(m, k, K0, K1, D, P, lam, V, np.full(m-1, beta/(beta+k))),
        'optimal': lambda: projected(m, k, K0, K1, D, P, lam, V, gamma_opt),
        'circulant': lambda: circulant(m, k, K0, K1, D, P, 1.0),
        'alpha-circ': lambda: circulant(m, k, K0, K1, D, P, np.sqrt(k)),
    }
    for label, make in makers.items():
        t = time.perf_counter()
        prec = make()
        t_setup = time.perf_counter() - t + (t_basis if label in ('trace-ratio', 'optimal') else 0)
        B = LinearOperator(A.shape, matvec=lambda u: prec(u.reshape(m, n)).ravel(), dtype=float)
        x0 = np.zeros(m*n)
        t = time.perf_counter(); prec(x0.reshape(m, n) + 1.0); t_apply = time.perf_counter() - t
        for seed in seeds:
            f = np.random.default_rng(seed).standard_normal(m*n); f /= np.linalg.norm(f)
            res = []
            t = time.perf_counter()
            y, info = gmres(A @ B, f, rtol=1e-8, atol=0, restart=m+2, maxiter=3,
                            callback=res.append, callback_type='pr_norm')
            t_solve = time.perf_counter() - t
            rel = np.linalg.norm(f - applyA(B @ y))/np.linalg.norm(f)
            rows.append((dim, m, n, contrast, label, seed, len(res), rel, info,
                         t_setup, t_apply, t_solve))
    for seed in seeds:
        f = np.random.default_rng(seed).standard_normal(m*n); f /= np.linalg.norm(f)
        t = time.perf_counter()
        X = time_stepping(m, K0, K1, D, P, f.reshape(m, n))
        t_solve = time.perf_counter() - t
        rel = np.linalg.norm(f - applyA(X.ravel()))/np.linalg.norm(f)
        rows.append((dim, m, n, contrast, 'time-stepping', seed, m, rel, 0, 0.0, 0.0, t_solve))
    return rows


if __name__ == '__main__':
    cases = [(1, m) for m in (16, 32, 64, 128, 256)] + [(2, m) for m in (16, 32, 64)]
    only = sys.argv[1:]  # optional filter, e.g. "1:256"
    root = Path(__file__).resolve().parent
    out = root/'results'/'solver_large.csv'
    header = ['dim', 'm', 'n', 'contrast', 'preconditioner', 'seed', 'gmres_steps',
              'original_relative_residual', 'info', 'setup_seconds', 'apply_seconds', 'solve_seconds']
    rows = []
    if only and out.exists():
        with out.open() as fh:
            rows = [tuple(r) for r in csv.reader(fh)][1:]
    for dim, m in cases:
        if only and f'{dim}:{m}' not in only:
            continue
        rows = [r for r in rows if not (str(r[0]) == str(dim) and str(r[1]) == str(m))]
        seeds = SEEDS if dim == 1 else SEEDS[:1]
        for contrast in (0.25, 0.6, 0.9):
            new = run(m, contrast, dim, seeds)
            rows += new
            for label in ('trace-ratio', 'optimal', 'circulant', 'alpha-circ', 'time-stepping'):
                its = [r[6] for r in new if r[4] == label]
                ts = np.mean([r[11] for r in new if r[4] == label])
                res = max(r[7] for r in new if r[4] == label)
                print(f'dim={dim} m={m:4d} eps={contrast:.2f} {label:13s} its {min(its)}-{max(its)}'
                      f'  res<={res:.1e}  solve {ts:.3f}s', flush=True)
    out.parent.mkdir(exist_ok=True)
    with out.open('w', newline='') as fh:
        w = csv.writer(fh); w.writerow(header); w.writerows(rows)
