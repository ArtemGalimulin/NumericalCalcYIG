"""Проверка назначений при подстановке меток поля в матрицу движения."""
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from yig_rectangular_modes import RectTable
from yig_rectangular_rj import NAMES, TrackRJ, measurements, paired_tracks

DATA = Path(__file__).with_name("rectangular_data")


class KnownFieldTable:
    """Частоты при заданном однородном поле и параметрах из первой линии."""

    def __init__(self, table, fields, g, p):
        """Сохранить поля и параметры для вычисления отстроек."""
        self.table, self.labels = table, table.labels
        self.fields, self.g, self.p = fields, g, p

    def frequencies(self, fields):
        """Перевести метку поля в b и найти частоты в МГц."""
        curve = PchipInterpolator(self.table.bias, self.table.frequency, axis=0,
                                  extrapolate=False)
        return self.p * curve(self.g * fields / self.p - 1)

    def offsets(self, first, products, count=None):
        """Взять прежнее окно каталога, а прогноз считать прямо по полю."""
        if count is None:
            return self.table.offsets(first, products)
        freq = self.frequencies(self.fields)[:, :count]
        return (freq[:, 1:] - freq[:, :1])[None, :, :]


def first_fit(table, fields, first):
    """По B1 оценить P и g=γ/(2π) в МГц/Э при H_одн=H_метка."""
    curve = PchipInterpolator(table.bias, table.frequency[:, 0])
    def residual(parameters):
        """Разность расчётной и измеренной первой линии."""
        p, g = parameters
        return p * curve(g * fields / p - 1) - first
    return least_squares(residual, [6500., 2.4], bounds=([1800., 1.], [10200.,4.])).x


def compare(table, H, f, y, train, rates):
    """Оценить назначения на обучении и проверить замороженный прогноз."""
    p, g = first_fit(table, H[train], f[train])
    valid = np.isfinite(y[train]).any(axis=0)
    model_table = KnownFieldTable(table, H[train], g, p)
    model = TrackRJ(model_table, H[train], f[train], y[train][:, valid],
                    products=[p], rates=rates)
    chain = model.draw(195, steps=50000)
    mass = model.probabilities(chain)
    groups = model.families(mass)
    q = np.median(model.q[chain.node])
    print(f'P={p:.2f} МГц, g={g:.6f} МГц/Э, 4πMs={p/g:.1f} Гс, q={q:.4f}, приём={chain.accepted.mean():.3f}')
    test = ~train if (~train).any() else train
    pred = model_table.frequencies(H[test])
    df = pred[:, 1:] - pred[:, :1]
    df *= (1 + q * (H[test] - 3500)/100)[:, None]
    print(f'RMSE B1 = {np.sqrt(np.mean((pred[:,0]-f[test])**2)):.3f} МГц')
    original = {0: (1, 0), 2: (0, 1), 4: (1, 1), 5: (4, 0)}
    for k, label in original.items():
        good = np.isfinite(y[test,k])
        if good.any():
            candidates = np.all(abs(table.labels[1:])==label, axis=1)
            err = df[good][:,candidates] - y[test,k][good,None]
            print(f'{NAMES[k]} {label}, RMSE отстройки прежнего семейства '
                  f'{np.sqrt(np.mean(err**2,axis=0)).min():.2f} МГц')
    for j,k in enumerate(np.flatnonzero(valid)):
        top = sorted(groups, key=lambda group:groups[group][j], reverse=True)[:3]
        best = top[0]
        message = [(group, round(float(groups[group][j]),4)) for group in top]
        good = np.isfinite(y[test,k])
        if isinstance(best, tuple) and good.any():
            candidates = (abs(model.labels[:,0])==best[0]) & (model.labels[:,1]==best[1])
            z = np.where(candidates, mass[j,:-1], -1.).argmax()
            err = df[good,z]-y[test,k][good]
            absolute = err+pred[good,0]-f[test][good]
            print(NAMES[k], message, f'RMSE отстройки {np.sqrt(np.mean(err**2)):.2f}, абсолютная {np.sqrt(np.mean(absolute**2)):.2f}')
        else:
            print(NAMES[k], message)


def run(H, f, y):
    """Сравнить общий расчёт, эмпирический q и перенос на другой блок."""
    table = RectTable.load(DATA/'r193_48.npz')
    all_fields = np.ones(len(H), bool)
    for name, mask, rates in [
        ('Все поля, q=0', all_fields, [0.]),
        ('Все поля, свободный q', all_fields, np.arange(-4,11)*.001),
        ('Обучение до 4100 Э', H<=4100, [0.]),
        ('Обучение от 4350 Э', H>=4350, [0.]),
    ]:
        print(name)
        compare(table, H, f, y, mask, np.asarray(rates))


if __name__ == '__main__':
    H, passes, _ = measurements()
    run(H, *paired_tracks(*passes))
