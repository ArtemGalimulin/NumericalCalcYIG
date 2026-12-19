"""Назначение мод с общей аффинной зависимостью поля от метки."""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator
from yig_rectangular_rj import TrackRJ, NAMES


@dataclass
class CalibratedTable:
    """Каталог с одной калибровочной прямой на каждое пробное P."""

    catalog: object
    fields: np.ndarray
    products: np.ndarray
    slope: np.ndarray
    intercept: np.ndarray

    @property
    def labels(self):
        """Вернуть знаковые метки исходного каталога."""
        return self.catalog.labels

    @classmethod
    def fit(cls, catalog, fields, first, products):
        """Найти прямую gH_одн = slope * H_метка + intercept по B1."""
        inverse = PchipInterpolator(catalog.frequency[:, 0], catalog.bias + 1,
                                    extrapolate=False)
        scaled_field = products[:, None] * inverse(first / products[:, None])
        if not np.isfinite(scaled_field).all():
            raise ValueError("Таблица не покрывает поле, нужное для калибровки.")
        design = np.column_stack((fields, np.ones(len(fields))))
        slope, intercept = np.linalg.lstsq(design, scaled_field.T, rcond=None)[0]
        return cls(catalog, fields, products, slope, intercept)

    def frequencies(self, fields, indices=slice(None), count=None):
        """Посчитать частоты по метке поля без измеренной B1 в проверочном спектре."""
        p = self.products[indices]
        scaled_field = (self.slope[indices, None] * fields +
                        self.intercept[indices, None])
        h = scaled_field / p[:, None]
        curves = PchipInterpolator(self.catalog.bias + 1,
                                   self.catalog.frequency[:, :count], axis=0)
        if np.any((h < curves.x[0]) | (h > curves.x[-1])):
            raise ValueError("Таблица не покрывает заданное поле.")
        return p[:, None, None] * curves(h)

    def offsets(self, first, products, count=None):
        """Использовать прежнее окно каталога и отстройки при калиброванном поле."""
        if count is None:
            return self.catalog.offsets(first, products)
        f = self.frequencies(self.fields, count=count)
        return f[:, :, 1:] - f[:, :, :1]


def fit_modes(catalog, fields, first, measured, seed=915, steps=50000):
    """Назначить моды по калиброванному полю без поправок ветвей."""
    products = np.arange(1800., 10201., 20)
    calibrated = CalibratedTable.fit(catalog, fields, first, products)
    model = TrackRJ(calibrated, fields, first, measured, products=products,
                    rates=[0.], bias=0., drift=0.)
    return calibrated, model, model.draw(seed, steps=steps)


def validate_block(catalog, fields, first, measured, train):
    """Заморозить P, калибровку и назначения перед прогнозом другого блока."""
    use = np.isfinite(measured[train]).any(axis=0)
    cal, model, chain = fit_modes(catalog, fields[train], first[train],
                                  measured[train][:, use])
    test = ~train if (~train).any() else train
    index = np.argmin(abs(cal.products-np.median(model.P[chain.node])))
    pred = cal.frequencies(fields[test], np.array([index]), len(model.labels)+1)[0]
    family = model.families(model.probabilities(chain))
    mass = model.probabilities(chain)
    summary = []
    for j,k in enumerate(np.flatnonzero(use)):
        best = max(family, key=lambda z: family[z][j])
        observed = first[test]+measured[test,k]
        good = np.isfinite(observed)
        rmse = np.nan
        if isinstance(best, tuple) and good.any():
            candidates = np.all(abs(model.labels) == best, axis=1)
            signed = np.where(candidates, mass[j,:-1], -1.).argmax()
            rmse = np.sqrt(np.mean((pred[good, signed+1]-observed[good])**2))
        summary.append((NAMES[k], best, family[best][j], family[None][j], rmse))
    return cal, model, chain, index, pred, summary
