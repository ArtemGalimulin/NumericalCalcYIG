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
mkdir -p arrays tables ../../presentation/figures
case "${1:-chains}" in
    full)
        "$py" measurements.py
        "$py" nine_lines.py
        "$py" geom_forward.py 321
        "$py" -c 'from geom_forward import sample; sample(321)'
        "$py" geom_catalog.py 321
        "$py" geom_scan.py 321 861 13
        "$py" geom_invert.py 321 861 64
        "$py" geom_report.py 321
        "$py" geom_check.py 321
        "$py" geom_metrics.py
        "$py" geom_audit.py 321
        "$py" geom_blind.py ;;
    report|chains) ;;
    *) echo "Режимы запуска — full, chains, report" >&2; exit 2 ;;
esac
if [[ "${1:-}" != report ]]; then
    "$py" geom_rj.py prepare "$tmp"
    "$py" geom_rj.py run "$tmp"
fi
"$py" geom_rj_report.py
"$py" geom_figures.py --rj
"$py" geom_brief.py --rj
