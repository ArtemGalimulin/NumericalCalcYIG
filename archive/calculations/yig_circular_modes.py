"""Дипольные моды круглого диска с постоянным профилем по толщине."""

from functools import lru_cache

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.linalg import cholesky, eigh, solve_triangular
from scipy.special import jnp_zeros, jv, jvp, roots_legendre


class BesselBasis:
    """Радиальный базис на единичном диске с мерой x dx, x=r/R."""

    def __init__(self, order, count):
        """Построить ортонормированные функции с гладким поведением на оси."""
        self.order = order
        roots = jnp_zeros(order, count if order else count - 1)
        self.roots = roots if order else np.r_[0., roots]
        values = jv(order, self.roots)
        norm = 0.5 * values**2
        if order:
            norm *= 1 - (order / self.roots)**2
        self.normalization = np.sqrt(norm)

    def evaluate(self, x):
        """Вычислить нормированные функции в точках x."""
        return jv(self.order, np.outer(x, self.roots)) / self.normalization

    def hankel(self, s):
        """Проинтегрировать каждую функцию с J_m(sx) от центра до края."""
        numerator = (s * jvp(self.order, s))[:, None] * jv(self.order, self.roots)
        denominator = self.roots**2 - s[:, None]**2
        coincident = np.isclose(s[:, None], self.roots, atol=1e-8, rtol=0)
        result = np.divide(numerator, denominator, where=~coincident,
                           out=np.zeros_like(numerator)) / self.normalization
        return np.where(coincident, self.normalization, result)


def field_correction(radius, aspect):
    """Вернуть 1−Nzz(r), усреднив поле по толщине и направлениям до края."""
    nodes, weights = roots_legendre(320)
    phi = (nodes + 1) * np.pi / 2
    r = radius[:, None]
    length = np.sqrt(1 - (r * np.sin(phi))**2) - r * np.cos(phi)
    return (aspect / (np.hypot(length, aspect) + length)) @ (weights / 2)


class CircularDisk:
    """Проекция однослойного оператора на угловые секторы и радиальный базис."""

    def __init__(self, thickness_um=12.9, radius_mm=1., count=40, cutoff_factor=55):
        """Подготовить квадратуры по радиусу и безразмерному волновому числу."""
        self.count = count
        aspect = thickness_um / (1000 * radius_mm)
        nodes, weights = roots_legendre(6 * count)
        self.r = (nodes + 1) / 2
        self.static = weights * self.r / 2 * field_correction(self.r, aspect)
        step = .5
        self.s = np.arange(step / 2, cutoff_factor * count, step)
        kd = self.s * aspect
        self.weight = np.sqrt(step * self.s * (1 + np.expm1(-kd) / kd) / 2)
        self.signs = np.repeat([1., -1.], count)

    @lru_cache(maxsize=8)
    def radial_blocks(self, order):
        """Матрица статического поля и взвешенное преобразование Ханкеля."""
        basis = BesselBasis(order, self.count)
        radial = basis.evaluate(self.r)
        static = radial.T @ (self.static[:, None] * radial)
        return static, self.weight[:, None] * basis.hankel(self.s)

    def sector(self, m):
        """Собрать часть энергии, пропорциональную M, для порядков m и m+2."""
        left, a = self.radial_blocks(abs(m))
        right, b = self.radial_blocks(abs(m + 2))
        # Во второй круговой компоненте можно сменить общий знак базиса.
        weighted = np.hstack((a, b if m == -1 else -b))
        block = weighted.T @ weighted
        block[:self.count, :self.count] += left
        block[self.count:, self.count:] += right
        return block

    def modes(self, block, bias, n_count, vectors=False):
        """Положительные частоты в единицах gM при bias=H/M−1."""
        energy = block.copy()
        energy.flat[::len(block)+1] += bias
        lower = cholesky(energy, lower=True)
        hermitian = lower.T @ (self.signs[:, None] * lower)
        selected = (self.count, self.count + n_count - 1)
        result = eigh(hermitian, subset_by_index=selected, eigvals_only=not vectors)
        if not vectors:
            return result
        frequencies, v = result
        return frequencies, solve_triangular(lower.T, v)

    def catalogue(self, max_m=12, n_count=6, nodes=45, bias_range=(.07, 2.8)):
        """Получить частоты в каждом секторе и единую шкалу по опорной моде."""
        bias = np.geomspace(*bias_range, nodes)
        labels, curves = [], []
        for m in range(-max_m, max_m + 1):
            block = self.sector(m)
            curves.append(np.array([self.modes(block, b, n_count) for b in bias]))
            labels.extend((m, n) for n in range(n_count))
        frequencies = np.column_stack(curves)
        first = frequencies[:, labels.index((0, 0))]
        df = frequencies - first[:, None]
        return ModeCatalogue(labels, bias, first, df)


class ModeCatalogue:
    """Интерполяция безразмерных отстроек при заданной первой частоте."""

    def __init__(self, labels, bias, first, df):
        """Исключить первую моду из списка свободных меток."""
        keep = [i for i, z in enumerate(labels) if z != (0, 0)]
        self.labels = [labels[i] for i in keep]
        self.bias = PchipInterpolator(first, bias, extrapolate=False)
        self.first = PchipInterpolator(bias, first, extrapolate=False)
        self.offset = PchipInterpolator(first, df[:, keep], axis=0, extrapolate=False)

    def offsets(self, first_MHz, products_MHz):
        """Сетка прогнозов (произведение gM, поле, мода) с опорой на B1."""
        products = np.atleast_1d(products_MHz)[:, None]
        relative = self.offset(np.atleast_1d(first_MHz)[None, :] / products)
        if not np.isfinite(relative).all():
            raise ValueError("Для этих полей нужно расширить диапазон H/M в каталоге.")
        return products[:, :, None] * relative
