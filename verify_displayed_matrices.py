"""Rebuild the four small matrices in the numerical examples.

Run `python verify_displayed_matrices.py` with NumPy installed. Entries in
BLOCKS are (main diagonal, off diagonal) of a symmetric 3-by-3 tridiagonal
block. Its position in the tuple is the lag in time, starting at zero.
"""
from fractions import Fraction

import numpy as np


BLOCKS = {
    'MGT': ((232, -93.6), (-230.4, 57.6), (96, 0), (-25.6, 0)),
    'GK': ((48.16, -18.88), (-32.16, 7.68), (6.4, 0), (0, 0)),
    'KG': ((72.64, -27.04), (-32, 0), (16, 0), (0, 0)),
    'VWE': ((99.2, -41.6), (-108.8, 38.4), (41.6, -12.8), (0, 0)),
}


def temporal_toeplitz(first_column):
    m = len(first_column)
    return sum(value * np.eye(m, k=-lag) for lag, value in enumerate(first_column))


def spatial_block(main, off, n):
    return main * np.eye(n) + off * (np.eye(n, k=-1) + np.eye(n, k=1))


def check_four_models():
    m, n = 4, 3
    k = h = 0.25
    It, Ix = np.eye(m), np.eye(n)
    D = (It - np.eye(m, k=-1)) / k
    K = spatial_block(2, -1, n) / h**2
    D2, D3 = D @ D, D @ D @ D
    polynomials = {
        'MGT': (0.4*D3 + 1.2*D2, 2.25*It + 0.9*D),
        'GK': (0.4*D2 + D, 0.7*It + 0.12*D),
        'KG': (D2 + 1.6**2*It, 1.3**2*It),
        'VWE': (D2, It + 0.2*D + 0.05*D2),
    }
    for name, (P, Q) in polynomials.items():
        assembled = np.kron(P, Ix) + np.kron(Q, K)
        blocks = [spatial_block(d, e, n) for d, e in BLOCKS[name]]
        printed = np.block([[blocks[row-col] if row >= col else np.zeros((n, n))
                             for col in range(m)] for row in range(m)])
        np.testing.assert_allclose(printed, assembled, rtol=2e-15, atol=1e-12)
        # Compare the projected system against an explicit least-squares fit.
        basis = [np.kron(X, Ix).ravel() for X in np.eye(m*m).reshape(-1, m, m)]
        basis += [np.kron(It, Y).ravel() for Y in np.eye(n*n).reshape(-1, n, n)]
        design = np.array(basis).T
        fitted = design @ np.linalg.lstsq(design, printed.ravel(), rcond=None)[0]
        centered_Q = Q - np.trace(Q) / m * It
        centered_K = K - np.trace(K) / n * Ix
        predicted = np.kron(centered_Q, centered_K)
        np.testing.assert_allclose(printed - fitted.reshape(printed.shape), predicted, atol=2e-12)
        print(f'{name}: lag blocks {BLOCKS[name]}, projection defect {np.linalg.norm(predicted):.9f}')

    P, Q = polynomials['VWE']
    coefficients = [Fraction(80, 13), Fraction(-1120, 169),
                    Fraction(-4080, 2197), Fraction(9280, 28561)]
    time_factor = temporal_toeplitz([float(c) for c in coefficients])
    np.testing.assert_allclose(Q @ time_factor, P, atol=1e-13)
    normalized = np.kron(time_factor, Ix) + np.kron(It, K)
    vwe_operator = np.kron(P, Ix) + np.kron(Q, K)
    np.testing.assert_allclose(np.kron(Q, Ix) @ normalized, vwe_operator, atol=1e-12)
    print('VWE: first column of Q^{-1}P =', ', '.join(map(str, coefficients)))


def check_heterogeneous_filter():
    m, n = 4, 3
    k = h = 0.25
    faces = (np.arange(n+1) + 0.5) * h
    p = 1 + 0.35*np.cos(2*np.pi*faces)
    q = 0.35*p*(1 + 0.6*np.sin(2*np.pi*faces))

    def stiffness(values):
        upper = np.diag(-values[1:-1], 1)
        return (np.diag(values[:-1] + values[1:]) + upper + upper.T)/h**2

    def centered(X):
        return X - np.eye(n)*np.trace(X)/n

    K0, K1 = stiffness(p), stiffness(q)
    G, H = centered(K0 + K1/k), centered(K1/k)
    # Stack the trace-free lag blocks in temporal rows of the banded matrix Z.
    Z = np.kron(np.eye(m), G.ravel()) - np.kron(np.eye(m, k=-1), H.ravel())
    chol = np.linalg.cholesky(Z @ Z.T)
    inverse_W = chol / np.diag(chol)[None, :]
    gains = -np.diag(inverse_W, -1)
    np.testing.assert_allclose(gains, [0.669025, 0.650574, 0.642857], atol=5e-7)
    W = np.linalg.inv(inverse_W)
    transformed = W @ Z - np.kron(np.eye(m), G.ravel())
    print('Heterogeneous case, K0 =\n', K0, '\nK1 =\n', K1)
    print('Inverse-filter subdiagonal =', -gains,
          'minimum defect =', np.linalg.norm(transformed))


def check_gain():
    # A finite section from the gain study with eta=1 and nu=0.2.
    k = 0.5
    D = temporal_toeplitz([1/k, -1/k, 0, 0])
    Q = np.eye(4) + 0.2*D + D@D
    np.testing.assert_allclose(Q, temporal_toeplitz([5.4, -8.4, 4, 0]))
    gain = 1/np.linalg.svd(Q, compute_uv=False)[-1]
    np.testing.assert_allclose(gain, 0.762227497296, atol=1e-12)
    print('VWE at k=0.5, m=4, nu=0.2, eta=1: finite-window gain =', gain)


if __name__ == '__main__':
    check_four_models()
    check_heterogeneous_filter()
    check_gain()
