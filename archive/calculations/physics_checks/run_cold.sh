#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.. PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg YIG_COLD_ONLY=1
py="${PYTHON:-../../../.venv/bin/python}"
mkdir -p arrays results ../../presentation
case "${1:-report}" in
  full|models) "$py" cold_data.py ;;
  report) ;;
  *) exit 2 ;;
esac
for n in 129 193; do
    if [[ "${1:-report}" == full ]]; then "$py" ablation_disk.py "$n" z; fi
    if [[ "${1:-report}" != report ]]; then
        for step in cold_fit cold_validate cold_extra cold_correlated cold_profiles; do "$py" "$step.py" "$n"; done
    fi
    "$py" cold_report.py "$n"
done
