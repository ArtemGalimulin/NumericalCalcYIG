#!/usr/bin/env bash
# Запуск из любого каталога. Для другой среды задайте переменную PYTHON.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="..:${PYTHONPATH:-}" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
python_bin="${PYTHON:-../../../.venv/bin/python}"
mkdir -p arrays tables results figures
run() {
    echo "$1"
    "$python_bin" "$1.py"
}
case "${1:-report}" in
    full)
        run prepare
        run temperatures
        run prism
        run refined
        run geometry
        "$python_bin" -c "from joint_check import MORE, reduce_grid; reduce_grid(257,48,r=200,names=['base','photo','g42_36','g34_30','g46_38','g38_34','g46_40','g46_38_7','g42_36_6'])"
        "$python_bin" -c 'from joint_check import MORE, reduce_grid; reduce_grid(193,40,r=140,names=tuple(MORE))'
        run warm_lines
        ;;
    report|models) ;;
    *) echo 'Выберите report, models или full'; exit 2 ;;
esac
if [[ "${1:-report}" != report ]]; then
    for test in compare search thermal joint_check uncertainty chains profiles tilt tilt_validation layers ellipse; do
        run "$test"
    done
fi
run controls >results/control.txt
run validate
run summary
run diagnostics
run exact
run stress
run transfer
run figures
