"""Checks the GMRES bound for the trace-ratio filter (Corollary on the residual of GMRES).

For W = (I - beta/(beta+k) S)^{-1}, A M^{-1} = I + N with N = (S (x) K~) M^{-1} nilpotent, and
    ||r_j||_2 <= kappa_2(Kbar)^{1/2} nu^j ||r_0||_2,
    nu = ||E||_2 max_{s in sigma(Kbar)} ||s (P + s(I + beta D))^{-1}||_2,  E = Kbar^{-1/2} K~ Kbar^{-1/2}.
The script computes ||E||_2 and its face bound max |beta rho0 - rho1|/(k rho0 + rho1), the bound nu,
the exact weighted norm ||(S (x) E) Ghat||_2, the GMRES history (seed 2026) and the largest ratio
||r_j|| / (kappa^{1/2} nu_exact^j), which must not exceed one. Run next to solver_check.py:
  OPENBLAS_NUM_THREADS=1 python gmres_bound_check.py      Writes results/gmres_bound.csv.
"""
import csv
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, solve_triangular, sqrtm
from scipy.sparse.linalg import LinearOperator, gmres, svds
from solver_check import setup
tau, alpha = .4, 1.2
rows = []
for m in (16, 32, 64, 128):
  for eps in (0.25, 0.6, 0.9):
    n, k, K0, K1, D, P = setup(m, eps)
    beta = np.trace(K1)/np.trace(K0)
    Kb = (k*K0+K1)/(beta+k); Kt = (beta*K0-K1)/(beta+k)
    s, Q = eigh(Kb)
    Kbih = Q @ np.diag(s**-.5) @ Q.T
    E = Kbih @ Kt @ Kbih
    normE = np.abs(np.linalg.eigvalsh(E)).max()
    h = 1/m; faces = (np.arange(n+1)+.5)*h
    r0 = 1+.35*np.cos(2*np.pi*faces); r1 = .35*r0*(1+eps*np.sin(2*np.pi*faces))
    facebound = np.max(np.abs(beta*r0-r1)/(k*r0+r1))
    S = np.eye(m, k=-1); I = np.eye(m)
    Tn = [np.linalg.norm(sv*np.linalg.inv(P+sv*(I+beta*D)), 2) for sv in s]
    nu_b = normE*max(Tn)
    # exact weighted nu: ||(S x E) Ghat||, Ghat = (I x Kb^{1/2}) M^{-1} (I x Kb^{1/2})
    Kbh = Q @ np.diag(s**.5) @ Q.T
    def Minv(X):  # X m x n
        Y = X @ Q
        for j, sv in enumerate(s):
            Y[:, j] = solve_triangular(P+sv*(I+beta*D), Y[:, j], lower=True)
        return Y @ Q.T
    def Nw(v):
        X = v.reshape(m, n); X = Minv(X @ Kbh) @ Kbh
        return (S @ X @ E).ravel()
    def NwT(v):
        X = v.reshape(m, n); X = S.T @ X @ E
        X = X @ Kbh; Y = X @ Q
        for j, sv in enumerate(s):
            Y[:, j] = solve_triangular(P+sv*(I+beta*D), Y[:, j], lower=True, trans='T')
        return (Y @ Q.T @ Kbh).ravel()
    op = LinearOperator((m*n, m*n), matvec=Nw, rmatvec=NwT, dtype=float)
    nu = svds(op, k=1, return_singular_vectors=False, tol=1e-6)[0]
    # GMRES history with trace-ratio preconditioner M^{-1}
    def apply(u):
        X = u.reshape(m, n); return (P@X + X@K0.T + (D@X)@K1.T).ravel()
    A = LinearOperator((m*n, m*n), matvec=apply, dtype=float)
    B = LinearOperator((m*n, m*n), matvec=lambda u: Minv(u.reshape(m, n)).ravel(), dtype=float)
    f = np.random.default_rng(2026).standard_normal(m*n); f /= np.linalg.norm(f)
    res = []
    gmres(A@B, f, rtol=1e-8, atol=0, restart=m+2, maxiter=3, callback=res.append, callback_type='pr_norm')
    kap = np.sqrt(s.max()/s.min())
    pred = int(np.ceil((np.log(1e-8)-np.log(kap))/np.log(nu))) if nu < 1 else None
    viol = max((r/(kap*nu**(j+1)) for j, r in enumerate(res)), default=0)
    rows.append((m, n, eps, normE, facebound, nu_b, nu, len(res), pred, kap, viol))
    print(f"m={m:3d} eps={eps:.2f} |E|={normE:.3f} face={facebound:.3f} nu={nu:.3f} nu_b={nu_b:.3f} maxT={max(Tn):.2f} its={len(res)} pred={pred} sqrtkappa={kap:.1f} max r/(k nu^j)={viol:.2e}")

out = Path(__file__).resolve().parent/'results'/'gmres_bound.csv'
with out.open('w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['m', 'n', 'contrast', 'norm_E', 'face_bound', 'nu_bound', 'nu_exact', 'gmres_steps',
                'predicted_steps', 'sqrt_kappa_Kbar', 'max_ratio_residual_to_bound'])
    w.writerows(rows)
