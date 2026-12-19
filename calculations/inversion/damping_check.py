"""Сравнить с α=0 при тех же геометриях, привязке к B₁ и приорах."""
import csv
from multiprocessing import Pool

import numpy as np

from geom_catalog import Catalog, DEFAULT_ALPHA, ROOT, check_alpha, predict
from geom_invert import evaluate, save
from geom_rj import LINES, P, SIGMA


def compare_block(i):
    """Пересчитать без затухания только текущий блок из 128 наборов параметров."""
    with np.load(ROOT/f'arrays/geos_321_861_{i}.npz') as block:
        check_alpha(block)
        undamped = Catalog(321, alpha=0).compute(block['q'])
        d0 = predict(undamped, P)
        change = np.max(np.abs(predict(block['f'], P) - d0))
    # Первый столбец содержит сумму весов, остальные — суммы по назначениям.
    return change, np.stack([evaluate(d0.reshape(-1, 30, 40), s).sum(0) for s in SIGMA])


def compare(workers=4):
    """Сравнить прямые суммы, исключив случайный разброс из-за конечных цепей."""
    with Pool(workers) as pool:
        blocks = list(pool.imap(compare_block, range(64)))
    shifts, weights = zip(*blocks)
    with (ROOT/'tables/geom_assign_321.csv').open() as stream:
        active = {(float(r['sigma']), r['line']): r for r in csv.DictReader(stream)}
    rows = []
    for s, w in zip(SIGMA, np.sum(weights, axis=0)):
        for name, p in zip(LINES, w[1:].reshape(9, 40)/w[0]):
            ref = active[s, name]
            damped = np.array([float(ref[f'num{i}']) for i in range(1, 41)])
            diff = np.r_[damped - p, float(ref['outside']) - (1 - p.sum())]
            rows.append(dict(alpha=DEFAULT_ALPHA, sigma=s, line=name,
                             z_zero=p.argmax()+1, z_alpha=damped.argmax()+1,
                             max_change_pp=100*np.abs(diff).max()))
    save('damping_check.csv', rows)
    print(f'Наибольший сдвиг отстройки {1e6*max(shifts):.2f} Гц')
    for s in SIGMA:
        delta = max(row['max_change_pp'] for row in rows if row['sigma'] == s)
        print(f'σ = {s:g} МГц, наибольшее изменение вероятности {delta:.7f} п. п.')


if __name__ == '__main__':
    compare()
