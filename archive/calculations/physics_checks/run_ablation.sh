#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="..:${PYTHONPATH:-}" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
unset YIG_ABLATION_GEOMETRY
py="${PYTHON:-../../../.venv/bin/python}"
mkdir -p arrays results figures
stage="${1:-report}"
case "$stage" in
  full|models|report) ;;
  *) echo 'Допустимы report, models или full'; exit 2 ;;
esac
if [[ "$stage" != report ]]; then
    angles=(z my py mx px small large diagonal)
    if [[ "$stage" == full ]]; then
        "$py" ablation_disk.py 65 "${angles[@]}"
    fi
    for a in "${angles[@]}"; do "$py" ablation_tracks.py 65 "$a"; done
    "$py" ablation_inference.py 65
    for side in 129 193; do
        if [[ "$stage" == full ]]; then "$py" ablation_disk.py "$side" z my; fi
        for a in z my; do "$py" ablation_tracks.py "$side" "$a" scan; done
        "$py" ablation_inference.py "$side"
        "$py" ablation_check.py "$side" z my
        "$py" ablation_strain.py "$side" scan
        "$py" ablation_check.py "$side" stress
        "$py" ablation_range.py "$side"
    done
    "$py" ablation_range.py 193 upper
    "$py" ablation_wide_check.py
    (
        export YIG_ABLATION_GEOMETRY=first
        if [[ "$stage" == full ]]; then "$py" ablation_disk.py 129 z my; fi
        for a in z my; do "$py" ablation_tracks.py 129 "$a" scan; done
        "$py" ablation_inference.py 129
        "$py" ablation_range.py 129
    )
fi
"$py" ablation_summary.py
"$py" ablation_figures.py
