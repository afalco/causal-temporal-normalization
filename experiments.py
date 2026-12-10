"""Reproduce the space-time discretization experiments.

Python 3 with numpy, scipy and matplotlib. Run from any directory with
    OPENBLAS_NUM_THREADS=1 python experiments.py
Results are written alongside this file. No external data are required.
"""

import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
from scipy.fft import dst, idst
from scipy.sparse.linalg import splu, spsolve


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
FIGURES = ROOT / 'figures'


@dataclass(frozen=True)
class Model:
    name: str
    # P(s) in ascending powers, including a zero constant when appropriate.
    polynomial: tuple
    q0: float
    q1: float
    q2: float = 0.


MODELS = (
    Model('MGT', (0., 0., 1.2, 0.4), 2.25, 0.9),
    Model('GK', (0., 1., 0.4), 0.7, 0.12),
    Model('KG', (1.6**2, 0., 1.), 1.3**2, 0.),
    Model('VWE', (0., 0., 1.), 1., 0.2, 0.05),
)
# Each exact mode is amplitude * exp(rate*t) * sin(mode*pi*x).
MODES = ((1., 1., 1), (0.25, -2., 3))


def write_csv(name, rows):
    with (RESULTS / name).open('w', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def forcing_and_data(model, m, n):
    times = np.arange(1, m + 1) / m
    coordinates = np.arange(1, n + 1) / (n + 1)
    exact = np.zeros((m, n))
    forcing = np.zeros_like(exact)
    initial = np.zeros((len(model.polynomial) - 1, n))
    for amplitude, rate, mode in MODES:
        shape = amplitude * np.sin(mode * np.pi * coordinates)
        component = np.exp(rate * times[:, None]) * shape
        eigenvalue = (mode * np.pi)**2
        factor = np.polynomial.polynomial.polyval(rate, model.polynomial)
        factor += eigenvalue * (model.q0 + model.q1 * rate + model.q2 * rate**2)
        forcing += factor * component
        exact += component
        for j in range(len(initial)):
            initial[j] += rate**j * shape
    return forcing, initial, exact


def temporal_coefficients(model, m):
    identity = np.eye(m)
    D = m * (identity - np.eye(m, k=-1))
    P = np.zeros_like(D)
    for coefficient in reversed(model.polynomial):
        P = P @ D + coefficient * identity
    Q = model.q0 * identity + model.q1 * D + model.q2 * (D @ D)
    return D, P, Q


def stiffness(n, faces=None):
    """Dirichlet conservative second-order discretization of -(a u_x)_x."""
    if faces is None:
        faces = np.ones(n + 1)
    off_diagonal = -faces[1:-1]
    return (n + 1)**2 * sp.diags(
        [off_diagonal, faces[:-1] + faces[1:], off_diagonal], [-1, 0, 1], format='csc')


def global_rhs(model, D, K, forcing, initial):
    m, n = forcing.shape
    first = np.zeros(m)
    first[0] = m
    lift = np.zeros((m, n))
    rhs = forcing.copy()
    for order, coefficient in enumerate(model.polynomial[1:], start=1):
        lift = D @ lift + first[:, None] * initial[order - 1]
        rhs += coefficient * lift
        spatial_coefficient = {1: model.q1, 2: model.q2}.get(order, 0.)
        if spatial_coefficient:
            rhs += spatial_coefficient * (K @ lift.T).T
    return rhs


def normalized_solve(P, Q, rhs):
    """Apply Q^{-1}, diagonalize K by DST-I, then solve triangular time systems.

    This dense time-factor implementation exposes the normalized equations. An
    implementation for large time windows would apply Q^{-1} in factored form.
    """
    m, n = rhs.shape
    T = la.solve_triangular(Q, P, lower=True)
    modes_rhs = dst(la.solve_triangular(Q, rhs, lower=True), type=1, norm='ortho', axis=1)
    modes = np.empty_like(rhs)
    frequencies = np.arange(1, n + 1) * np.pi / (2 * (n + 1))
    eigenvalues = 4 * (n + 1)**2 * np.sin(frequencies)**2
    for j, eigenvalue in enumerate(eigenvalues):
        shifted_T = T.copy()
        shifted_T.flat[::m + 1] += eigenvalue
        modes[:, j] = la.solve_triangular(shifted_T, modes_rhs[:, j], lower=True)
    return idst(modes, type=1, norm='ortho', axis=1)


def derivative_chain_solve(model, K, forcing, initial):
    """March the first-order system in physical space using one sparse LU."""
    m, n = forcing.shape
    order = len(initial)
    identity = sp.eye(n, format='csc')
    blocks = [[None] * order for _ in range(order)]
    for j in range(order - 1):
        blocks[j][j] = m * identity
        blocks[j][j + 1] = -identity
    for j, coefficient in enumerate(model.polynomial[:-1]):
        blocks[-1][j] = coefficient * identity
    blocks[-1][0] = blocks[-1][0] + model.q0 * K
    blocks[-1][1] = blocks[-1][1] + model.q1 * K
    mass = model.polynomial[-1] * identity + model.q2 * K
    blocks[-1][-1] += m * mass
    lu = splu(sp.bmat(blocks, format='csc'))
    state = initial.copy()
    solution = np.empty_like(forcing)
    for s, load in enumerate(forcing):
        rhs = m * state
        rhs[-1] = mass @ rhs[-1] + load
        state = lu.solve(rhs.ravel()).reshape(order, n)
        solution[s] = state[0]
    return solution


def relative(matrix, reference):
    return la.norm(matrix - reference) / la.norm(reference)


def refinement_study():
    rows = []
    for model in MODELS:
        previous = None
        for m in (16, 32, 64, 128, 256):
            n = m - 1
            K = stiffness(n)
            forcing, initial, exact = forcing_and_data(model, m, n)
            D, P, Q = temporal_coefficients(model, m)
            rhs = global_rhs(model, D, K, forcing, initial)
            solution = normalized_solve(P, Q, rhs)
            chain = derivative_chain_solve(model, K, forcing, initial)
            error = relative(solution, exact)
            agreement = relative(solution, chain)
            if agreement > 2e-7:
                raise ArithmeticError(f'{model.name} derivative chain mismatch: {agreement}')
            rows.append(dict(model=model.name, m=m, n=n, error=error,
                             order='' if previous is None else np.log2(previous/error),
                             chain_difference=agreement))
            previous = error
    write_csv('manufactured.csv', rows)
    return rows


def kronecker_projection(A, m, n):
    """Assemble an independent least-squares design with all basis matrices."""
    identity_t, identity_x = np.eye(m), np.eye(n)
    temporal = [np.kron(e, identity_x).ravel() for e in np.eye(m*m).reshape(-1, m, m)]
    spatial = [np.kron(identity_t, e).ravel() for e in np.eye(n*n).reshape(-1, n, n)]
    # The last spatial diagonal column is redundant with the temporal diagonals.
    design = np.array(temporal + spatial[:-1]).T
    fit = la.lstsq(design, A.ravel())[0]
    return (design @ fit).reshape(A.shape)


def centered(A):
    return A - np.trace(A)/len(A) * np.eye(len(A))


def direct_checks():
    rows = []
    m, n = 8, 7
    K = stiffness(n)
    identity_x, identity_t = sp.eye(n, format='csc'), sp.eye(m, format='csc')
    for model in MODELS:
        forcing, initial, exact = forcing_and_data(model, m, n)
        D, P, Q = temporal_coefficients(model, m)
        rhs = global_rhs(model, D, K, forcing, initial)
        global_matrix = sp.kron(P, identity_x, format='csc') + sp.kron(Q, K, format='csc')
        direct = spsolve(global_matrix, rhs.ravel()).reshape(m, n)
        normalized = normalized_solve(P, Q, rhs)
        T = la.solve_triangular(Q, P, lower=True)
        normalized_matrix = (sp.kron(T, identity_x) + sp.kron(identity_t, K)).toarray()
        A = global_matrix.toarray()
        true_defect = A - kronecker_projection(A, m, n)
        defect_formula = np.kron(centered(Q), centered(K.toarray()))
        projection_error = la.norm(true_defect - defect_formula) / la.norm(A)
        transformed_defect = relative(kronecker_projection(normalized_matrix, m, n), normalized_matrix)
        residual = la.norm(global_matrix @ normalized.ravel() - rhs.ravel()) / la.norm(rhs)
        agreement = relative(normalized, direct)
        if max(projection_error, transformed_defect, residual, agreement) > 1e-11:
            raise ArithmeticError(f'{model.name} failed global checks.')
        rows.append(dict(model=model.name, m=m, n=n, raw_defect=la.norm(true_defect),
                         relative_defect=la.norm(true_defect)/la.norm(A),
                         projected_formula_error=projection_error,
                         normalized_relative_defect=transformed_defect,
                         normalized_relative_residual=residual, global_solve_difference=agreement))
    write_csv('global_checks.csv', rows)
    return rows


def refinement_figure(rows):
    fig, axis = plt.subplots(figsize=(3.45, 2.45), layout='constrained')
    colors = ['#155e75', '#ac512c', '#546c35', '#754c91']
    for model, color, marker in zip(MODELS, colors, ('o', 's', 'D', '^')):
        subset = [row for row in rows if row['model'] == model.name]
        axis.loglog([row['m'] for row in subset], [row['error'] for row in subset],
                    marker=marker, markersize=6.5 if model.name == 'MGT' else 3.7,
                    markerfacecolor='none' if model.name == 'MGT' else color,
                    color=color, label=model.name, linewidth=1.15)
    grid = np.array([16,32,64,128,256])
    axis.loglog(grid, 1.25/grid, color='#484e50', linestyle=':', linewidth=1.4, label=r'$m^{-1}$')
    axis.set_xticks(grid, labels=grid)
    from matplotlib.ticker import NullLocator
    axis.xaxis.set_minor_locator(NullLocator())
    axis.set_xlabel('Time steps $m$')
    axis.set_ylabel('Relative space–time error')
    axis.legend(frameon=False, ncol=2, fontsize=8, columnspacing=.7)
    axis.grid(alpha=.22, which='major')
    axis.spines[['top','right']].set_visible(False)
    fig.savefig(FIGURES / 'manufactured.pdf')
    plt.close(fig)


def heterogeneous_operators(m, n, epsilon):
    faces = (np.arange(n + 1) + 0.5) / (n + 1)
    elastic = 1 + .35 * np.cos(2 * np.pi * faces)
    damping = .35 * elastic * (1 + epsilon * np.sin(2 * np.pi * faces))
    K0, K1 = stiffness(n, elastic).toarray(), stiffness(n, damping).toarray()
    G = centered(K0 + m * K1)
    H = centered(m * K1)
    return K0, K1, G, H


def optimal_causal_multiplier(m, G, H):
    a = np.vdot(G, G).real
    b = np.vdot(G, H).real
    gamma = b / a
    # Evaluate c-b²/a as a sum of squares. This avoids cancellation when
    # the face coefficients are close to proportional.
    perpendicular = la.norm(H - gamma * G)**2
    value = np.zeros(m)
    for length in range(1, m):
        previous = value[length - 1]
        value[length] = perpendicular + gamma**2 * a * previous / (a + previous)
    W = np.eye(m)
    for i in range(1, m):
        for lag in range(1, i + 1):
            W[i, i - lag] = W[i, i - lag + 1] * b / (a + value[i - lag])
    return W, np.sqrt(np.sum(value)), gamma


def homogeneous_gain(gamma, m, G, H):
    # Fixed geometric multiplier (I-gamma*S)^(-1), where gamma is the
    # local least-squares coefficient b/a corresponding to a single lag.
    lags = np.arange(1, m)
    return la.norm(gamma*G - H) * np.sqrt(np.sum((m-lags) * gamma**(2*(lags-1))))


def joint_least_squares(A, m, n):
    identity_x, identity_t = np.eye(n), np.eye(m)
    time_basis = np.eye(m**2).reshape(-1, m, m)
    space_basis = np.eye(n**2).reshape(-1, n, n)
    lower = np.argwhere(np.tril(np.ones((m,m)), -1))
    multiplier = [np.kron(time_basis[i*m+j], identity_x) @ A for i,j in lower]
    additive = [-np.kron(element, identity_x) for element in time_basis]
    additive += [-np.kron(identity_t, element) for element in space_basis[:-1]]
    design = np.array([column.ravel() for column in multiplier + additive]).T
    fit = la.lstsq(design, -A.ravel())[0]
    W = identity_t.copy()
    W[lower[:,0], lower[:,1]] = fit[:len(lower)]
    return W, la.norm(A.ravel() + design @ fit)


def heterogeneous_study():
    contrasts = (0., .05, .1, .25, .5, .75, .9)
    rows = []
    for m in (32, 64, 128):
        n = m - 1
        for epsilon in contrasts:
            K0, K1, G, H = heterogeneous_operators(m, n, epsilon)
            W, optimum, gamma = optimal_causal_multiplier(m, G, H)
            raw = np.sqrt(m - 1) * la.norm(H)
            geometric = homogeneous_gain(gamma, m, G, H)
            rows.append(dict(m=m,n=n,epsilon=epsilon,raw_defect=raw,optimal_defect=optimum,
                             optimal_ratio=optimum/raw,geometric_ratio=geometric/raw,
                             gamma=gamma, maximum_row_sum=np.max(np.sum(abs(W),axis=1))))
    write_csv('heterogeneous.csv', rows)
    m, n, epsilon = 8, 7, .6
    K0, K1, G, H = heterogeneous_operators(m, n, epsilon)
    D, P, _ = temporal_coefficients(MODELS[0], m)
    A = np.kron(P, np.eye(n)) + np.kron(np.eye(m), K0) + np.kron(D, K1)
    W, predicted, _ = optimal_causal_multiplier(m, G, H)
    reference, reference_value = joint_least_squares(A, m, n)
    transformed = np.kron(W,np.eye(n)) @ A
    observed = la.norm(transformed - kronecker_projection(transformed, m, n))
    matrix_error = relative(W, reference)
    if max(matrix_error, abs(observed/predicted-1), abs(observed/reference_value-1)) > 1e-10:
        raise ArithmeticError('Causal minimum does not agree with the joint least-squares problem.')
    write_csv('optimality_check.csv', [dict(m=m,n=n,epsilon=epsilon,
              objective_recurrence=predicted,objective_joint_LS=reference_value,
              objective_projected=observed,multiplier_relative_error=matrix_error)])
    return rows


def contrast_figure(rows):
    fig, axis = plt.subplots(figsize=(3.45, 2.45), layout='constrained')
    for m, color, marker in zip((32,64,128), ('#a34e32','#156478','#566c37'), ('o','s','^')):
        subset = [row for row in rows if row['m'] == m]
        axis.plot([row['epsilon'] for row in subset], [row['optimal_ratio'] for row in subset],
                  marker=marker, markersize=4, color=color, linewidth=1.6, label=f'$m={m}$')
    axis.set_xlabel('Damping contrast $\\varepsilon$')
    axis.set_ylabel('Optimal / original defect')
    axis.set_xlim(0,.92)
    axis.set_ylim(bottom=0)
    axis.grid(alpha=.22)
    axis.legend(frameon=False)
    axis.spines[['top','right']].set_visible(False)
    fig.savefig(FIGURES / 'causal_defect.pdf')
    plt.close(fig)


if __name__ == '__main__':
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    refinement = refinement_study()
    direct_checks()
    refinement_figure(refinement)
    contrast_figure(heterogeneous_study())
