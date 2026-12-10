"""Reproduce the fixed-horizon limit and an independent two-lag check.

Run from any directory with Python 3 and NumPy. The CSV is written next to
this script in results/causal_checks.csv. The reported objective is the
squared Frobenius distance to two-factor Kronecker sums.
"""

import csv
from pathlib import Path

import numpy as np


def stiffness(edges):
    """Dirichlet stiffness of -d/dx(a du/dx) from n+1 edge samples."""
    inverse_step = len(edges)
    center = np.diag(edges[:-1] + edges[1:])
    side = np.diag(-edges[1:-1], 1)
    return (center + side + side.T) * inverse_step**2


def traceless(matrix):
    return matrix - np.eye(len(matrix)) * np.trace(matrix) / len(matrix)


def material_matrices(n):
    edges = (np.arange(n + 1) + 0.5) / (n + 1)
    return (stiffness(np.ones_like(edges)),
            stiffness(1 + .6 * np.cos(2 * np.pi * edges)),
            stiffness(.08 * (1 + .5 * np.sin(2 * np.pi * edges))))


def fixed_horizon(n=5, horizon=1.0):
    k0, k1, _ = material_matrices(n)
    U, V = traceless(k0), traceless(k1)
    s, u, g = np.sum(U * U), np.sum(V * V), np.sum(U * V)
    determinant = u * np.sum((U - g / u * V)**2)
    t = np.sqrt(s / u) * horizon
    target = u * np.log(np.cosh(t) + g / np.sqrt(s * u) * np.sinh(t)) - g * horizon
    previous_error = np.inf
    rows = []
    for m in (32, 64, 128, 256, 512, 1024):
        k = horizon / m
        v = 0.0
        objective = 0.0
        for _ in range(m - 1):
            v = (determinant + u * v) / (u + 2 * g * k + (s + v) * k**2)
            objective += v
        scaled = k**2 * objective
        error = abs(scaled / target - 1)
        assert error < previous_error
        previous_error = error
        raw = (m - 1) * u / k**2
        rows.append(dict(experiment='fixed_horizon', n=n, m=m, k=k,
                         scaled_objective=scaled, limit=target,
                         relative_limit_error=error, optimal_over_raw=np.sqrt(objective / raw)))
    return rows


def residual_from_sums(matrix, m, n):
    """Project onto Kronecker sums via two partial traces."""
    tensor = matrix.reshape(m, n, m, n)
    time = np.einsum('tisi->ts', tensor) / n
    space = np.einsum('titj->ij', tensor) / m
    return (matrix - np.kron(time, np.eye(n)) - np.kron(np.eye(m), space)
            + np.trace(matrix) / (m * n) * np.eye(m * n))


def explicit_least_squares(A, m, n):
    """All free entries of W are varied independently in the complete projection."""
    residual = residual_from_sums(A, m, n).ravel()
    directions = []
    rows, cols = np.tril_indices(m, -1)
    for row, col in zip(rows, cols):
        basis = np.zeros((m, m))
        basis[row, col] = 1
        directions.append(residual_from_sums(np.kron(basis, np.eye(n)) @ A, m, n).ravel())
    coefficients = np.linalg.lstsq(np.column_stack(directions), -residual, rcond=None)[0]
    W = np.eye(m)
    W[rows, cols] = coefficients
    return W


def quadratic_case(n=5, m=7):
    k = 1 / m
    K0, K1, K2 = material_matrices(n)
    D = (np.eye(m) - np.diag(np.ones(m - 1), -1)) / k
    A = (np.kron(D @ D, np.eye(n)) + np.kron(np.eye(m), K0)
         + np.kron(D, K1) + np.kron(D @ D, K2))
    C = [traceless(K0 + K1 / k + K2 / k**2),
         traceless(-K1 / k - 2 * K2 / k**2), traceless(K2 / k**2)]
    Wls = explicit_least_squares(A, m, n)
    def cost(W):
        return np.linalg.norm(residual_from_sums(np.kron(W, np.eye(n)) @ A, m, n))**2

    # The banded Cholesky normalization from concatenated vectorized spatial blocks.
    lag_rows = np.zeros((m, m, n**2))
    for row in range(m):
        for lag in range(min(row + 1, len(C))):
            lag_rows[row, row - lag] = C[lag].ravel()
    B = lag_rows.reshape(m, -1)
    lower = np.linalg.cholesky(B @ B.T)
    lower = lower / np.diag(lower)[None, :]
    Wldl = np.linalg.solve(lower, np.eye(m))

    # Independent two-state Bellman recursion, initialized with V_0=0.
    e = np.array([1., 0.])
    F = np.array([[0., 0.], [1., 0.]])
    gram = np.array([[np.sum(x * y) for y in C] for x in C])
    V = np.zeros((2, 2))
    inverse = np.eye(m)
    predicted = 0.0
    for col in range(m - 1):
        p = gram[1:, 0] + F.T @ V @ e
        denominator = gram[0, 0] + e @ V @ e
        feedback = p / denominator
        for lag in range(1, min(2, m - 1 - col) + 1):
            inverse[col + lag, col] = feedback[lag - 1]
        V = gram[1:, 1:] + F.T @ V @ F - np.outer(p, p) / denominator
        predicted += e @ V @ e
    Wdp = np.linalg.solve(inverse, np.eye(m))
    rng = np.linalg.norm(Wls)
    error_ldl = np.linalg.norm(Wldl - Wls) / rng
    error_dp = np.linalg.norm(Wdp - Wls) / rng
    error_cost = abs(predicted / cost(Wls) - 1)
    assert max(error_ldl, error_dp, error_cost) < 1e-10
    return dict(experiment='quadratic_pencil', n=n, m=m, k=k,
                objective=cost(Wls), optimal_over_raw=np.sqrt(cost(Wls) / cost(np.eye(m))),
                relative_ldl_error=error_ldl, relative_bellman_error=error_dp,
                relative_cost_error=error_cost)


if __name__ == '__main__':
    data = fixed_horizon() + [quadratic_case()]
    path = Path(__file__).resolve().parent / 'results' / 'causal_checks.csv'
    path.parent.mkdir(exist_ok=True)
    fields = list(dict.fromkeys(key for entry in data for key in entry))
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(data)
    print(path.read_text(), end='')
