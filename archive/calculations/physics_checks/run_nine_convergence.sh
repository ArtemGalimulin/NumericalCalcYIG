#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.. PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg YIG_COLD_ONLY=1
py="${PYTHON:-../../../.venv/bin/python}"
"$py" nine_quadrature.py
for cfg in '193 40 112' '257 40 112' '193 48 112' '321 40 112'; do
    read -r n deg size <<< "$cfg"
    "$py" nine_convergence.py "$n" "$deg" "$size"
done
"$py" nine_summary.py
