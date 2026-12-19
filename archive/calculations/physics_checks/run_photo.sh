#!/usr/bin/env bash
# Первый аргумент, если задан, — полный путь к статье Kuzmichev et al. (2026).
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="..:${PYTHONPATH:-}" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
python_bin="${PYTHON:-../../../.venv/bin/python}"
"$python_bin" photo_edges.py "$@"
"$python_bin" photo_modes.py
"$python_bin" photo_scan.py
"$python_bin" photo_tilt.py
"$python_bin" photo_material.py
"$python_bin" photo_figures.py "$@"
