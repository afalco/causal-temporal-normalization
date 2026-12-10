"""Right-preconditioned GMRES with projected Kronecker-sum preconditioners for heterogeneous MGT.

Run with OPENBLAS_NUM_THREADS=1 python solver_check.py.

For every grid, contrast and temporal multiplier W the script records
  * GMRES iterations and the true relative residual of the ORIGINAL system
    (right preconditioning, x0 = 0, restart m+2, at most three cycles), for
    several deterministic Gaussian loads (seeds 2026-2030);
  * the exact norms ||L_W||_2, ||L_W^{-1}||_2 of the projected preconditioner.
    Since the spatial summand G is symmetric and is diagonalised by an
    orthogonal basis, L_W = X_W (x) I + I (x) G is orthogonally similar to the
    block diagonal matrix diag_j(X_W + lambda_j I), so both norms are maxima of
    m x m quantities and require no estimation;
  * ||W||_2.
A block forward substitution (time stepping) reference is written as the
filter 'time-stepping': it is a direct method with m spatial solves.
Outputs: results/solver_check.csv (seed 2026, as in Table 3),
         results/solver_seeds.csv (all seeds), results/solver_conditioning.csv.
"""
import csv
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, solve_triangular, solve
from scipy.sparse.linalg import LinearOperator, gmres

SEEDS = (2026, 2027, 2028, 2029, 2030)


def stiffness(faces, h):
    diagonal = np.diag(faces[:-1] + faces[1:])
    upper = np.diag(-faces[1:-1], 1)
    return (diagonal + upper + upper.T) / h**2


def unit_filter(K0, K1, m, k):
    """Return W^{-1} = I - B of Theorem 3.1 (unit lower bidiagonal)."""
    n = len(K0)
    U = K0 - np.eye(n) * np.trace(K0) / n
    V = K1 - np.eye(n) * np.trace(K1) / n
    G, H = U + V/k, V/k
    a, b = np.sum(G*G), np.sum(G*H)
    # Squared component of H perpendicular to G, avoiding Gram subtraction.
    d = np.sum((H - b/a*G)**2)
    coeff = []
    value = 0.
    for _ in range(m-1):
        coeff.append(b/(a+value))
        value = d + b*b/a * (value/(a+value))
    return np.eye(m) - np.diag(coeff, -1)


def setup(m, contrast):
    n = m - 1
    k = h = 1/m
    faces = (np.arange(n+1)+0.5)*h
    p = 1 + .35*np.cos(2*np.pi*faces)
    q = .35*p*(1+contrast*np.sin(2*np.pi*faces))
    K0, K1 = stiffness(p, h), stiffness(q, h)
    D = (np.eye(m)-np.eye(m, k=-1))/k
    P = .4*(D @ D @ D) + 1.2*(D @ D)
    return n, k, K0, K1, D, P


def time_stepping(P, D, K0, K1, f, m, n):
    """Block forward substitution for A = P(x)I + I(x)K0 + D(x)K1."""
    F = f.reshape(m, n)
    X = np.zeros((m, n))
    for i in range(m):
        rhs = F[i] - sum(P[i, j]*X[j] + D[i, j]*(K1 @ X[j]) for j in range(i))
        X[i] = solve(P[i, i]*np.eye(n) + K0 + D[i, i]*K1, rhs, assume_a='pos')
    return X.ravel()


def test(m, contrast):
    n, k, K0, K1, D, P = setup(m, contrast)
    def apply(u):
        X = u.reshape(m, n)
        return (P@X + X@K0.T + (D@X)@K1.T).ravel()
    A = LinearOperator((m*n, m*n), matvec=apply, dtype=float)
    spatial = K0 + K1/k
    spatial = spatial - np.eye(n)*np.trace(spatial)/n
    lambdas, basis = eigh(spatial)
    reference = np.eye(m) - (0.35/(0.35+k))*np.eye(m, k=-1)
    runs, cond = [], []
    for label, bidiagonal in [('identity', np.eye(m)), ('constant', reference),
                              ('optimal', unit_filter(K0, K1, m, k))]:
        trace_part = P + np.trace(K0)/n * np.eye(m) + np.trace(K1)/n * D
        temporal = solve_triangular(bidiagonal, trace_part, lower=True, unit_diagonal=True)
        factors = [temporal + np.eye(m)*lam for lam in lambdas]
        norm_L = max(np.linalg.norm(F, 2) for F in factors)
        # Triangular inverses by substitution resolve growth far beyond 1/eps,
        # where the smallest singular value is no longer computable.
        norm_Linv = max(np.linalg.norm(solve_triangular(F, np.eye(m), lower=True), 2)
                        for F in factors)
        # For W = I the factors are lower triangular Toeplitz. The smallest modulus
        # of a zero of the symbol sets the growth rate of the inverse entries.
        # Symbol c0 + c1 z + c2 z^2 + c3 z^3 from the first column (P is cubic in D).
        rho = (min(np.abs(np.roots(F[3::-1, 0])).min() for F in factors)
               if label == 'identity' else np.nan)
        W = solve_triangular(bidiagonal, np.eye(m), lower=True, unit_diagonal=True)
        cond.append((m, n, contrast, label, norm_L, norm_Linv, norm_L*norm_Linv,
                     np.linalg.norm(W, 2), rho))
        def precondition(value):
            X = value.reshape(m, n)
            transformed = solve_triangular(bidiagonal, X@basis, lower=True, unit_diagonal=True)
            for j, factor in enumerate(factors):
                transformed[:, j] = solve_triangular(factor, transformed[:, j], lower=True,
                                                     check_finite=False)
            return (transformed @ basis.T).ravel()
        B = LinearOperator(A.shape, matvec=precondition, dtype=float)
        for seed in SEEDS:
            f = np.random.default_rng(seed).standard_normal(m*n)
            f /= np.linalg.norm(f)
            residuals = []
            # Right preconditioning: GMRES minimises the residual of the original system.
            y, info = gmres(A@B, f, rtol=1e-8, atol=0, restart=m+2, maxiter=3,
                            callback=residuals.append, callback_type='pr_norm')
            relative = np.linalg.norm(f-apply(precondition(y))) / np.linalg.norm(f)
            runs.append((m, n, contrast, label, seed, len(residuals), relative, info))
    for seed in SEEDS:
        f = np.random.default_rng(seed).standard_normal(m*n)
        f /= np.linalg.norm(f)
        u = time_stepping(P, D, K0, K1, f, m, n)
        runs.append((m, n, contrast, 'time-stepping', seed, m,
                     np.linalg.norm(f-apply(u)), 0))
    return runs, cond


def write(path, header, rows):
    path.parent.mkdir(exist_ok=True)
    with path.open('w', newline='') as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    runs, cond = [], []
    for m in (16, 32, 64):
        for c in (0., .25, .6, .9):
            r, s = test(m, c)
            runs += r
            cond += s
    write(root/'results'/'solver_seeds.csv',
          ['m', 'n', 'contrast', 'filter', 'seed', 'gmres_steps',
           'original_relative_residual', 'info'], runs)
    write(root/'results'/'solver_check.csv',
          ['m', 'n', 'contrast', 'filter', 'gmres_steps', 'original_relative_residual', 'info'],
          [r[:4]+r[5:] for r in runs if r[4] == 2026])
    write(root/'results'/'solver_conditioning.csv',
          ['m', 'n', 'contrast', 'filter', 'norm_L', 'norm_Linv', 'cond_L', 'norm_W',
           'min_symbol_root'], cond)
    for row in cond:
        print('%d %d %.2f %-8s |L|=%.2e |L^-1|=%.2e cond=%.2e |W|=%.2f root=%.4f' % row)
