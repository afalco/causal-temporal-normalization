"""Finite-window induced gains for the viscous van Wijngaarden–Eringen stencil.

Run `OPENBLAS_NUM_THREADS=1 python vwe_gain.py` from any directory. Requires
NumPy, SciPy and Matplotlib. Tables and the figure are written alongside this file.
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import eig_banded

ROOT = Path(__file__).resolve().parent


def continuum_gain(viscosity, inertia):
    """Sharp gain uniform in the step size and window length, viscosity > 0."""
    nu = np.asarray(viscosity)
    return discrete_gain(0., nu, inertia)


def discrete_gain(step, viscosity, inertia):
    """Sharp induced gain over finite sections for fixed backward Euler step."""
    nu = np.asarray(viscosity)
    gain = np.ones_like(nu, dtype=float)
    active = nu**2 + nu * step < 2 * inertia
    # The simplified branch avoids subtracting two nearly equal numbers when
    # viscosity and step are small. The continuum gain uses the step=0 limit.
    v = nu[active]
    gain[active] = (2 * np.sqrt(inertia * (inertia + v * step + step**2))
                    / ((v + step) * np.sqrt(4 * inertia - v**2)))
    return gain[()]


def measured_gain(count, step, viscosity, inertia):
    """Compute 1/sigma_min(Q) via a symmetric banded eigenvalue problem.

    Interleave the rows and columns of the symmetric dilation [0 Q; Q.T 0].
    Its spectrum consists of the paired positive/negative singular values of Q.
    The interleaved dilation has lower bandwidth three. Selecting eigenvalue
    `count` in zero-based sorted order gives the smallest positive singular value.
    This avoids squaring the condition number or forming a dense inverse.
    """
    main = 1 + viscosity / step + inertia / step**2
    sub = -viscosity / step - 2 * inertia / step**2
    sub_two = inertia / step**2
    bands = np.zeros((4, 2 * count))
    bands[1, :2 * count - 1:2] = main
    bands[1, 1:2 * count - 1:2] = sub
    bands[3, 1:2 * count - 3:2] = sub_two
    smallest = eig_banded(bands, lower=True, eigvals_only=True, select='i',
                          select_range=(count, count))[0]
    return 1 / smallest


def compute_rows():
    inertia = 1.
    rows = []
    viscosities = [.2, .3, .4, .5, .65, .8, 1., 1.2, np.sqrt(2.), 1.6, 2., 2.4]
    cases = [('viscosity', 32., step, nu) for step in (.5, .05) for nu in viscosities]
    cases.extend(('window', time, .05, nu) for nu in (.25, .75, 1.6)
                 for time in (2., 4., 8., 16., 32., 64., 96.))
    for study, time, step, nu in cases:
        count = round(time / step)
        observed = measured_gain(count, step, nu, inertia)
        sharp_step = discrete_gain(step, nu, inertia)
        sharp_uniform = continuum_gain(nu, inertia)
        if observed > (1 + 1e-8) * sharp_step or sharp_step > (1 + 1e-14) * sharp_uniform:
            raise AssertionError('The finite gain exceeds its proven upper bound.')
        rows.append(dict(study=study, eta=inertia, nu=nu, step=step, horizon=time, count=count,
                         finite_gain=observed, sharp_step_gain=sharp_step,
                         sharp_uniform_gain=sharp_uniform, fraction_of_step_gain=observed/sharp_step))
    return rows


def make_figure(rows, destination):
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.55, 2.9), constrained_layout=True)
    colors = ['#b64822', '#17617b', '#33845a']
    viscosity = np.linspace(.2, 2.4, 400)
    left.plot(viscosity, continuum_gain(viscosity, 1.), color='#313641', ls='--', lw=1.5,
              label=r'Uniform bound $G$')
    for step, color, marker in zip((.5, .05), colors, ('s', 'o')):
        chosen = [r for r in rows if r['study'] == 'viscosity' and r['step'] == step]
        left.plot(viscosity, discrete_gain(step, viscosity, 1.), color=color,
                  lw=1.6, label=rf'$G_k$, $k={step:g}$')
        left.plot([r['nu'] for r in chosen], [r['finite_gain'] for r in chosen],
                  marker=marker, ls='none', ms=3.7, color=color, mfc='white', markeredgewidth=1.1,
                  label=rf'measured, $k={step:g}$, $T=32$')
    left.set_xlabel(r'Viscosity $\nu$')
    left.set_ylabel('Induced temporal gain')
    left.set_xlim(.17, 2.45)
    left.set_ylim(bottom=.75)
    left.legend(frameon=False, loc='upper right', fontsize=8)
    for nu, color, marker in zip((.25, .75, 1.6), colors, ('s', 'o', '^')):
        chosen = [r for r in rows if r['study'] == 'window' and r['nu'] == nu]
        right.plot([r['horizon'] for r in chosen], [r['fraction_of_step_gain'] for r in chosen],
                   marker=marker, color=color, lw=1.55, ms=4, label=rf'$\nu={nu:g}$')
    right.axhline(1., color='#606873', ls='--', lw=1.)
    right.set_xlabel(r'Window length $T=mk$')
    right.set_ylabel(r'Finite gain / $G_k$')
    right.set_xscale('log', base=2)
    right.set_xticks([2,4,8,16,32,64,96], labels=['2','4','8','16','32','64','96'])
    right.set_ylim(0, 1.05)
    right.legend(frameon=False, loc='lower right', fontsize=8)
    for ax in (left, right):
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(labelsize=8, length=3)
        ax.grid(axis='y', color='#dbe3e5', lw=.65)
        ax.set_axisbelow(True)
    fig.savefig(destination, bbox_inches='tight', pad_inches=.025)
    plt.close(fig)


if __name__ == '__main__':
    # Independent check of the band packing against a small dense SVD.
    n, k, nu, eta = 9, .13, .57, 1.
    D = (np.eye(n) - np.eye(n, k=-1)) / k
    Q = np.eye(n) + nu * D + eta * D @ D
    np.testing.assert_allclose(measured_gain(n, k, nu, eta),
                               1/np.linalg.svd(Q, compute_uv=False)[-1], rtol=2e-12)
    data = compute_rows()
    results = ROOT / 'results'
    figures = ROOT / 'figures'
    results.mkdir(exist_ok=True)
    figures.mkdir(exist_ok=True)
    with (results / 'vwe_gain.csv').open('w', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)
    make_figure(data, figures / 'vwe_gain.pdf')
