#!/usr/bin/env bash
# Запуск после run_cold.sh и cold_weak.py. Для проверки geom_verify нужны также результаты run_nine_convergence.sh.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.. PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg YIG_COLD_ONLY=1
py="${PYTHON:-../../../.venv/bin/python}"
tmp="$(mktemp -d)"
export YIG_SUM="$tmp/geom.so"
trap 'rm -f "$YIG_SUM"; rmdir "$tmp"' EXIT
g++ -O3 -fPIC -shared geom_sum.cpp -o "$YIG_SUM"
for n in 321 193; do
    if [[ "${1:-report}" == full ]]; then
        "$py" geom_forward.py "$n"
        "$py" -c "from geom_forward import sample;sample($n)"
        "$py" geom_catalog.py "$n"
        "$py" geom_verify.py "$n"
        "$py" geom_scan.py "$n" 861 13
        "$py" geom_invert.py "$n" 861 64
        "$py" geom_check.py "$n"
        if [[ "$n" == 321 ]]; then "$py" geom_audit.py "$n"; "$py" geom_blind.py; "$py" geom_pair.py; "$py" geom_figures.py; "$py" geom_brief.py; fi
    fi
    "$py" geom_report.py "$n"
done
"$py" geom_metrics.py

