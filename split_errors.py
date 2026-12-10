"""Separates the temporal and spatial discretization errors of the manufactured solutions.

Temporal study: fine fixed spatial grid (n = 1023 interior nodes) and m = 16..256 time steps,
solved all-at-once with the temporal normalization (as in Table 4).
Spatial study: fine fixed time step (m = 65536) and n = 7..127, solved by marching the
uneliminated derivative chain (the independent solver of Section 7.2).
Each error is the relative Frobenius error against the sampled exact solution.
Run next to experiments.py:  OPENBLAS_NUM_THREADS=1 python split_errors.py
Writes results/split_errors.csv.
"""
import csv
import numpy as np

from experiments import (MODELS, RESULTS, forcing_and_data, temporal_coefficients, stiffness,
                         global_rhs, normalized_solve, derivative_chain_solve, relative)

rows = []
for model in MODELS:
    previous = None
    for m in (16, 32, 64, 128, 256):
        n = 1023
        K = stiffness(n)
        forcing, initial, exact = forcing_and_data(model, m, n)
        D, P, Q = temporal_coefficients(model, m)
        error = relative(normalized_solve(P, Q, global_rhs(model, D, K, forcing, initial)), exact)
        rows.append(dict(model=model.name, study='time', m=m, n=n, error=error,
                         order='' if previous is None else np.log2(previous/error)))
        previous = error
    previous = None
    for n in (7, 15, 31, 63, 127):
        m = 65536
        K = stiffness(n)
        forcing, initial, exact = forcing_and_data(model, m, n)
        error = relative(derivative_chain_solve(model, K, forcing, initial), exact)
        rows.append(dict(model=model.name, study='space', m=m, n=n, error=error,
                         order='' if previous is None else np.log2(previous/error)))
        previous = error
    for r in rows[-10:]:
        print(r['model'], r['study'], r['m'], r['n'], '%.3e' % r['error'], r['order'] if r['order'] == '' else '%.3f' % r['order'], flush=True)
with (RESULTS/'split_errors.csv').open('w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
