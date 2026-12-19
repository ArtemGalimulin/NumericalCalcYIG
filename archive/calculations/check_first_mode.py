"""Проверка назначения B1 по отстройкам остальных ветвей."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv
import numpy as np
from yig_rectangular_modes import RectTable
from yig_rectangular_rj import TrackRJ, measurements, paired_tracks, subset_weights, NAMES

ROOT = Path(__file__).parent
TARGET = [(1,0),(1,0),(0,1),(3,0),(1,1),(4,0),(5,0),(3,1),(6,0)]


def compare(H, f, y, side=193, step=40, draws=20000, seed=91, **opts):
    """Для каждой опоры оценить интеграл веса и условные вероятности семейств."""
    table = RectTable.load(ROOT/f'rectangular_data/r{side}_48.npz')
    products = np.arange(1800.,9401.,step)
    results = []
    for i in range(23):
        # Оставляем только уровни выше опоры. Низшие могут не возбуждаться.
        assert (np.diff(table.frequency[:,:24],axis=1)>0).all()
        shifted = RectTable(table.bias, table.frequency[:,i:], table.labels[i:],
                            table.shares[i:], table.parity[i:])
        model = TrackRJ(shifted,H,f,y,products=products,**opts)
        _, weights = subset_weights(model.sums,model.counts,model.inclusion)
        c = model.draw(seed+i,steps=draws)
        # Условие отсутствия повторов возвращает точную цель из предложения.
        evidence = weights.mean(axis=0).sum()*c.accepted.mean()
        if c.accepted.sum()<100:
            raise RuntimeError(f'Недостаточно принятых прыжков для уровня {i}')
        groups = model.families(model.probabilities(c))
        scores = [groups[z][j] if z in groups else 0. for j,z in enumerate(TARGET[:y.shape[1]])]
        results.append([*table.labels[i], evidence, c.accepted.mean(), np.median(model.P[c.node]),*scores])
        del model
    rows = np.array(results)
    rows[:,2] /= rows[:,2].sum()
    return rows


def trial(args):
    """Рассчитать один вариант проверки."""
    H,f,obs,kw=args
    return compare(H,f,obs,**kw)


def run(H,f,y):
    """Проверить численную устойчивость, допуски и выбор наблюдаемых ветвей."""
    with (ROOT/'first_mode_check.csv').open('w',newline='',encoding='utf8') as file:
        w = csv.writer(file)
        w.writerow(['case','m','n','probability','acceptance','median_P',*NAMES])
        cases = [('main',y,dict(step=20)),('repeat',y,dict(seed=324)),
                            ('core',y[:,:6],{}),('wide',y,dict(bias=2.5)),
                            ('fine_disk',y,dict(side=257))]
        with ProcessPoolExecutor(3) as pool:
          jobs = pool.map(trial, [(H,f,obs,kw) for _,obs,kw in cases])
          for (name,obs,_),rows in zip(cases,jobs):
            for row in rows:
                w.writerow([name,int(row[0]),int(row[1]),*row[2:],*(['']*(9-obs.shape[1]))])
            file.flush()
            print(name,rows[0,2],rows[rows[:,2].argsort()[::-1][:4],:5],
                  rows[:,2]@rows[:,5:],flush=True)


if __name__ == '__main__':
    fields, passes, _ = measurements()
    run(fields,*paired_tracks(*passes))
