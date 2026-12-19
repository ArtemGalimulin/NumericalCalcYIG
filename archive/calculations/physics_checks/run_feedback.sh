#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="..:${PYTHONPATH:-}" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
py="${PYTHON:-../../../.venv/bin/python}"
mkdir -p arrays results figures
case "${1:-report}" in
  full)
    for script in pair_survey ggg_surface ggg_feedback ac_layers; do "$py" "$script.py"; done
    ;;
  report|models) ;;
  *) echo 'Допустимы report, models или full'; exit 2 ;;
esac
if [[ "${1:-report}" != report ]]; then
    for script in response_test ac_loss field_angle angle_first strain_test strain_transfer cold_only strain_audit; do
        "$py" "$script.py"
    done
    "$py" relaxed_pair.py 0
    "$py" relaxed_pair.py -0.5
fi
"$py" feedback_figures.py
"$py" validate_feedback.py
