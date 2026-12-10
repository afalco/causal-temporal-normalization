"""Pure greedy rank-one updates with and without temporal normalization.

Run with OPENBLAS_NUM_THREADS=1 python greedy_check.py.

Each rank-one term x (x) y minimises the residual of the current system
(alternating least squares, 25 sweeps), and earlier terms are not updated,
as in the greedy algorithm analysed by Ammar, Chinesta and Falco. The
system is either the original space-time matrix or its temporal
normalization (Q^{-1} (x) I for MGT and VWE, the Frobenius-optimal causal W
of Theorem 3.1 for heterogeneous MGT). The error is measured against the
exact discrete solution, in relative Frobenius norm, and compared with the
best rank-r approximation (truncated SVD). Two solutions are used: the
rank-two manufactured field of Section 6.2 sampled on the grid, and the
solution for a unit load with zero data (numerically full rank). The median
over three random initialisations is reported.
Outputs: results/greedy_check.csv and figures/greedy_rank.pdf.
"""
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RANK, SWEEPS, SEEDS, M = 10, 25, (0, 1, 2), 32


def laplacian(n, h):
    return (2*np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)) / h**2


def stiffness(faces, h):
    diagonal = np.diag(faces[:-1] + faces[1:])
    upper = np.diag(-faces[1:-1], 1)
    return (diagonal + upper + upper.T) / h**2


def causal_filter(K0, K1, m, k):
    n = len(K0)
    G = K0 + K1/k
    G = G - np.eye(n)*np.trace(G)/n
    H = (K1 - np.eye(n)*np.trace(K1)/n)/k
    a, b, c = np.sum(G*G), np.sum(G*H), np.sum(H*H)
    v, B = 0., np.zeros((m, m))
    for j in range(1, m):
        B[j, j-1] = b/(a+v)
        v = c - b*b/(a+v)
    return np.linalg.inv(np.eye(m) - B)


def apply(terms, X):
    return sum(T @ X @ S.T for T, S in terms)


def greedy(terms, F, U, seed):
    m, n = F.shape
    rng = np.random.default_rng(seed)
    X, R, errors = np.zeros((m, n)), F.copy(), []
    for _ in range(RANK):
        y = rng.standard_normal(n)
        for _ in range(SWEEPS):
            Mx = np.stack([apply(terms, np.outer(e, y)).ravel() for e in np.eye(m)], 1)
            x = np.linalg.lstsq(Mx, R.ravel(), rcond=None)[0]
            My = np.stack([apply(terms, np.outer(x, e)).ravel() for e in np.eye(n)], 1)
            y = np.linalg.lstsq(My, R.ravel(), rcond=None)[0]
        X += np.outer(x, y)
        R = F - apply(terms, X)
        errors.append(np.linalg.norm(X-U)/np.linalg.norm(U))
    return errors


def cases(m):
    n, k = m-1, 1/m
    h = k
    D = (np.eye(m) - np.eye(m, k=-1))/k
    I_m, I_n, K = np.eye(m), np.eye(n), laplacian(n, h)
    P = .4*D@D@D + 1.2*D@D
    Q = 2.25*I_m + .9*D
    Qi = np.linalg.inv(Q)
    yield 'MGT', [(P, I_n), (Q, K)], [(Qi@P, I_n), (I_m, K)], Qi
    P2, Q2 = D@D, I_m + .2*D + .05*D@D
    Q2i = np.linalg.inv(Q2)
    yield 'VWE', [(P2, I_n), (Q2, K)], [(Q2i@P2, I_n), (I_m, K)], Q2i
    faces = (np.arange(n+1)+.5)*h
    p = 1 + .35*np.cos(2*np.pi*faces)
    q = .35*p*(1 + .6*np.sin(2*np.pi*faces))
    K0, K1 = stiffness(p, h), stiffness(q, h)
    W = causal_filter(K0, K1, m, k)
    yield 'MGT-het', [(P, I_n), (I_m, K0), (D, K1)], [(W@P, I_n), (W, K0), (W@D, K1)], W


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    m = M
    n, h = m-1, 1/m
    x, t = np.arange(1, n+1)*h, np.arange(1, m+1)*h
    rank_two = (np.outer(np.exp(t), np.sin(np.pi*x))
                + .25*np.outer(np.exp(-2*t), np.sin(3*np.pi*x)))
    rows = []
    for name, original, normalized, W in cases(m):
        A = sum(np.kron(T, S) for T, S in original)
        unit = np.linalg.solve(A, np.ones(m*n)).reshape(m, n)
        for label, U in (('rank-two', rank_two), ('unit load', unit)):
            F = apply(original, U)
            s = np.linalg.svd(U, compute_uv=False)
            best = [np.sqrt(np.sum(s[r:]**2))/np.linalg.norm(s) for r in range(1, RANK+1)]
            curves = {'original': np.median([greedy(original, F, U, sd) for sd in SEEDS], 0),
                      'normalized': np.median([greedy(normalized, W@F, U, sd) for sd in SEEDS], 0)}
            for r in range(RANK):
                rows.append((name, label, r+1, best[r], curves['original'][r],
                             curves['normalized'][r]))
    out = root/'results'/'greedy_check.csv'
    out.parent.mkdir(exist_ok=True)
    with out.open('w', newline='') as fh:
        writer = csv.writer(fh)
        writer.writerow(['model', 'solution', 'rank', 'best_rank_r', 'greedy_original',
                         'greedy_normalized'])
        writer.writerows(rows)
    plt.rcParams.update({'font.size': 8.5, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.4), sharex=True)
    colours = {'original': '#b5452b', 'normalized': '#1f6f8b', 'best': '#444444'}
    for j, name in enumerate(('MGT', 'VWE', 'MGT-het')):
        for i, label in enumerate(('rank-two', 'unit load')):
            ax = axes[i, j]
            sel = [r for r in rows if r[0] == name and r[1] == label]
            ranks = [r[2] for r in sel]
            ax.semilogy(ranks, [max(r[4], 1e-16) for r in sel], 'o-', ms=3, color=colours['original'],
                        label='greedy, original')
            ax.semilogy(ranks, [max(r[5], 1e-16) for r in sel], 's-', ms=3, color=colours['normalized'],
                        label='greedy, normalized')
            ax.semilogy(ranks, [max(r[3], 1e-16) for r in sel], ':', color=colours['best'],
                        label='best rank $r$ (SVD)')
            ax.set_ylim(1e-16, 2)
            ax.set_xticks(range(2, RANK+1, 2))
            ax.grid(alpha=.25)
            if i == 0:
                ax.set_title(name)
            if i == 1:
                ax.set_xlabel('rank $r$')
            if j == 0:
                ax.set_ylabel(('rank-two solution', 'unit-load solution')[i] + '\nrelative error')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .94))
    (root/'figures').mkdir(exist_ok=True)
    fig.savefig(root/'figures'/'greedy_rank.pdf')
