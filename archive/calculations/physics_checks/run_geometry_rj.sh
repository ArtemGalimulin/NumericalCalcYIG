#!/usr/bin/env bash
# Из каталога прямых частот geos_321_861_*.npz. Контрольная таблица только для сравнения.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.. PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg YIG_COLD_ONLY=1
py="${PYTHON:-../../../.venv/bin/python}"
tmp="$(mktemp -d)"
export YIG_SUM="$tmp/score.so"
trap 'rm -f "$YIG_SUM" "$tmp"/{0.8,1.6}_*.npz; rmdir "$tmp"' EXIT
g++ -O3 -fPIC -shared geom_sum.cpp -o "$YIG_SUM"
if [[ "${1:-}" != report ]]; then
    "$py" geom_rj.py prepare "$tmp"
    "$py" geom_rj.py run "$tmp"
fi
"$py" geom_rj_report.py
"$py" geom_figures.py --rj
"$py" geom_brief.py --rj
