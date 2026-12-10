#!/usr/bin/env bash
# Regenerates every table, figure and number of the manuscript and the supplement.
# Outputs are written to results/ and figures/. The full run takes several minutes,
# most of it in solver_large.py.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
PY="${PYTHON:-python}"
for script in verify_displayed_matrices experiments causal_checks vwe_gain solver_check \
              greedy_check constant_filter_bound algorithm_check gmres_bound_check \
              solver_large split_errors; do
    echo "== ${script}.py"
    "$PY" "${script}.py"
done
