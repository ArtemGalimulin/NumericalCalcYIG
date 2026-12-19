"""Проверка назначений по двум холодным проходам на соседних полях."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares, linear_sum_assignment

from yig_disk_solver import DiskSolver
from yig_doublets import check_spectrum
from yig_measurements import COLD_TEST, COLD_TRAIN, dips, field_index
from yig_spectra_plots import native_cut


FIELDS = np.arange(3350, 3851, 50)
NAMES = ("B1", "B2−", "B2+", "B3", "B4−", "B4+", "B5", "L176", "L188", "L206")
REFERENCE_FIELD_T = .35
REFERENCE_G = 24.


@dataclass
class Observations:
    """Частоты в отдельных проходах и кандидаты на второй центр B3."""

    passes: np.ndarray
    b3_pairs: np.ndarray
    prominence: np.ndarray

    @property
    def frequencies(self):
        """Сохранить линии, совпавшие в обоих проходах по отстройке до 1,5 МГц."""
        offsets = self.passes - self.passes[:, :, :1]
        agreement = np.abs(offsets[0] - offsets[1]) <= 1.5
        return np.where(agreement, self.passes.mean(axis=0), np.nan)

    @property
    def offsets(self):
        """Вычесть измеренный центр B1 в каждом поле."""
        centers = self.frequencies
        return centers - centers[:, :1]


def extract_observations(survey, fields=FIELDS):
    """Проверить комплексные дублеты и проследить минимумы в заданных окнах."""
    passes = np.full((2, len(fields), len(NAMES)), np.nan)
    b3_pairs = np.full((2, len(fields), 2), np.nan)
    prominence = np.full_like(passes, np.nan)
    for scan, name in enumerate((COLD_TRAIN, COLD_TEST)):
        run = survey[name]
        for j, field in enumerate(fields):
            row = field_index(run, field)
            check = check_spectrum(run, row)
            if check is None or check[0] is None:
                continue
            b1 = check[0].one.center + check[0].one.poles[0].item()
            passes[scan, j, 0] = b1
            for group, start in ((1, 1), (3, 4)):
                if check[group] is not None and check[group].frequencies is not None:
                    passes[scan, j, start:start+2] = check[group].frequencies
            if check[2] is not None and check[2].frequencies is not None:
                b3_pairs[scan, j] = check[2].frequencies
            _, amplitude = native_cut(run, field)
            minima = dips(run["frequency"][row], amplitude, .015, 1.3, .5)
            for column, left, right in ((3, 79, 91), (6, 140, 157), (7, 169, 183),
                                        (8, 183, 199), (9, 200, 217)):
                candidates = minima[(minima[:, 0] - b1 >= left) & (minima[:, 0] - b1 < right)]
                if len(candidates):
                    center, depth, _ = candidates[candidates[:, 1].argmax()]
                    passes[scan, j, column] = center
                    prominence[scan, j, column] = depth
    return Observations(passes, b3_pairs, prominence)


def solve_node(side, M, mode_count=110):
    """Классифицировать нижние моды в опорном поле при эффективном M в мТл."""
    disk = DiskSolver(grid_side=side, gamma_over_2pi_Hz_T=REFERENCE_G * 1e9, alpha=0)
    spectrum = disk.solve(field_T=REFERENCE_FIELD_T, magnetization_T=M/1000, mode_count=mode_count)
    labels = [(p.m, p.n) for p in map(disk.classify, spectrum.profiles.T)]
    counts = Counter(labels)
    catalogue = {label: float(f) for label, f in zip(labels, spectrum.frequencies_MHz, strict=True)
                 if label[1] is not None and counts[label] == 1}
    return catalogue, spectrum.frequencies_MHz[-1] - spectrum.frequencies_MHz[0]


class Catalogue:
    """Интерполяция частот и точная смена масштаба для произвольных H, M и g."""

    def __init__(self, nodes, common_only=True):
        """Интерполировать метки на интервалах с непрерывной классификацией."""
        self.axis = np.array(sorted(nodes))
        sets = [set(c) for c, _ in nodes.values()]
        labels = (set.intersection if common_only else set.union)(*sets)
        self.labels = [(0, 0), *sorted(labels - {(0, 0)})]
        self._segments = []
        for i, label in enumerate(self.labels):
            valid = np.array([label in nodes[M][0] for M in self.axis])
            edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
            for left, right in edges.reshape(-1, 2):
                if right - left >= 2:
                    q = self.axis[left:right]
                    curve = PchipInterpolator(q, [nodes[M][0][label] for M in q], extrapolate=False)
                    self._segments.append((i, curve))
        self.first = self._segments[0][1]
        self.coverage = PchipInterpolator(self.axis, [nodes[M][1] for M in self.axis], extrapolate=False)

    def curves(self, q):
        """Вычислить частоты на опорных полях и оставить NaN в разрывах."""
        frequencies = np.full((*np.shape(q), len(self.labels)), np.nan)
        for index, curve in self._segments:
            values = curve(q)
            np.copyto(frequencies[..., index:index+1], values[..., None],
                      where=np.isfinite(values[..., None]))
        return frequencies

    def frequencies(self, field_T, M, g):
        """Использовать неизменность профиля при одинаковом M/H и масштабировать частоты."""
        scale = np.asarray(field_T) / REFERENCE_FIELD_T
        return self.curves(M / scale) * (scale * g / REFERENCE_G)[..., None]

    def by_first_line(self, fields, first, train, offset_T=0.):
        """Оценить общие M и g только по B1 на обучающих полях."""
        field_T = fields * 1e-4 + offset_T
        scale = field_T / REFERENCE_FIELD_T
        bounds = self.axis[0] * scale.max(), self.axis[-1] * scale.min()
        sol = least_squares(
            lambda x: self.first(x[0]/scale[train]) * (scale[train]*x[1]/REFERENCE_G) - first[train],
            [np.mean(bounds), 24.], bounds=([bounds[0], 10.], [bounds[1], 40.]),
            xtol=1e-12, ftol=1e-12, gtol=1e-12,
        )
        return sol.x, self.frequencies(field_T, *sol.x)


def frequency_offsets(frequencies):
    """Вычесть расчётную частоту основной моды для каждого поля."""
    return frequencies - frequencies[..., :1]


def difference_components(observed, modeled, fields):
    """Вернуть расхождение уровней и наклонов для всех пар «ветвь–мода»."""
    mean_residual = np.empty((observed.shape[1], modeled.shape[1]))
    slope_residual = np.full_like(mean_residual, np.nan)
    for branch in range(observed.shape[1]):
        active = np.isfinite(observed[:, branch])
        residual = modeled[active] - observed[active, branch, None]
        mean_residual[branch] = residual.mean(axis=0) if active.any() else np.nan
        if active.sum() >= 2:
            x = (fields[active] - fields[active].mean()) / 100
            slope_residual[branch] = x @ residual / (x @ x)
    return mean_residual, slope_residual


def held_out_error(observed, predicted, assignment, train):
    """Дать ошибки прогноза и дрейфа на тех отложенных точках, где есть метка."""
    residual = predicted[:, assignment] - observed
    valid = ~train[:, None] & np.isfinite(residual) & (assignment >= 0)
    train_count = np.isfinite(residual[train]).sum(axis=0)
    train_shift = np.divide(np.nansum(residual[train], axis=0), train_count,
                            out=np.full(residual.shape[1], np.nan), where=train_count > 0)
    return residual[valid], (residual - train_shift)[valid], valid


def assign_branches(observed, predicted, fields, sigma_level=3., sigma_drift=.5, sigma_gap=None):
    """Найти единую метку на ветвь с правом оставить её без назначения.

    Цена отсутствующей метки равна 9. Вес дрейфа задан на 100 Э.
    Если задан sigma_gap, учитываем расщепления пар B2 и B4.
    Возвращаются индексы, стоимость отдельных пар и общий балл.
    """
    level, drift = difference_components(observed, predicted, fields)
    # Отсутствие двух отсчётов оставляет для ветви только проверку уровня.
    cost = (level / sigma_level)**2 + (np.nan_to_num(drift) / sigma_drift)**2
    cost = np.where(np.isfinite(cost), cost, 1e10)
    table = np.column_stack((cost, np.full((len(cost), len(cost)), 9.)))
    if sigma_gap is None:
        _, col = linear_sum_assignment(table)
        return np.where(col < cost.shape[1], col, -1), cost, table[np.arange(len(cost)), col].sum()

    # У дублета обе метки проверяются совместно. 9 — цена одной ветви без метки.
    # Порядок индексов observed — столбцы NAMES после B1.
    groups = ((0, 1), (3, 4))
    choices = []
    for a, b in groups:
        support = np.isfinite(observed[:, [a, b]]).all(axis=1)
        first = [*np.flatnonzero(cost[a] < 9), cost.shape[1] + a]
        second = [*np.flatnonzero(cost[b] < 9), cost.shape[1] + b]
        pairs = []
        for i in first:
            for j in second:
                penalty = 0.
                if i < cost.shape[1] and j < cost.shape[1]:
                    separation = predicted[support, j] - predicted[support, i]
                    if i == j or np.any(separation <= 0):
                        continue
                    residual = separation - (observed[support, b] - observed[support, a])
                    if len(residual):
                        penalty = np.mean((residual / sigma_gap)**2)
                total = table[a, i] + table[b, j] + penalty
                if total <= 18:
                    pairs.append((total, i, j))
        choices.append(sorted(pairs))

    fixed_rows = np.ravel(groups)
    remaining = np.setdiff1d(np.arange(len(cost)), fixed_rows)
    all_columns = np.arange(table.shape[1])
    best_cost = np.inf
    for c1, i, j in choices[0]:
        for c2, k, l in choices[1]:
            if c1 + c2 >= best_cost:
                break
            fixed_cols = [i, j, k, l]
            if len(set(fixed_cols)) < len(fixed_cols):
                continue
            free_cols = np.setdiff1d(all_columns, fixed_cols)
            _, selected = linear_sum_assignment(table[np.ix_(remaining, free_cols)])
            matched = free_cols[selected]
            total = c1 + c2 + table[remaining, matched].sum()
            if total < best_cost:
                best_cost = total
                col = np.empty(len(cost), dtype=int)
                col[fixed_rows], col[remaining] = fixed_cols, matched
    return np.where(col < cost.shape[1], col, -1), cost, best_cost


def anchored_offsets(catalogue, first, products, return_coverage=False):
    """Дать отстройки на сетке gM, определяя поле по измеренной B1."""
    from scipy.optimize import brentq

    products = np.atleast_1d(products)
    observed_shape = (len(products), len(first))
    effective_m = np.full(observed_shape, np.nan)

    def reference_ratio(q):
        return catalogue.first(q) / (REFERENCE_G * q)

    lower, upper = catalogue.axis[[0, -1]]
    for i, product in enumerate(products):
        for j, ratio in enumerate(first / product):
            if reference_ratio(upper) <= ratio <= reference_ratio(lower):
                effective_m[i, j] = brentq(lambda q: reference_ratio(q) - ratio, lower, upper)
    scale = products[:, None] / (REFERENCE_G * effective_m)
    offsets = frequency_offsets(catalogue.curves(effective_m) * scale[..., None])
    if return_coverage:
        return offsets, catalogue.coverage(effective_m) * scale
    return offsets


def doublet_candidates(offsets, products, labels, observed_pair, train, sigma_center=1.5, sigma_gap=.6):
    """Ранжировать пары по середине и расщеплению на обучающих полях.

    Для каждой пары фиксируется одно произведение gM. Выход содержит его
    значение, индексы нижней и верхней моды и обучающий балл. Знаки m
    сохраняются в расчёте. В списке оставляется лучший вариант семейства.
    """
    target_mean = observed_pair[train].mean(axis=1)[:, None, None]
    target_gap = (observed_pair[train, 1] - observed_pair[train, 0])[:, None, None]
    best_cost = np.full((len(labels), len(labels)), np.inf)
    best_product = np.zeros(best_cost.shape, dtype=int)
    for k, modeled in enumerate(offsets):
        mean = .5 * (modeled[train, :, None] + modeled[train, None, :])
        gap = modeled[train, None, :] - modeled[train, :, None]
        cost = np.mean(((mean - target_mean) / sigma_center)**2
                       + ((gap - target_gap) / sigma_gap)**2, axis=0)
        allowed = np.all(modeled[:, None, :] > modeled[:, :, None], axis=0)
        update = allowed & (cost < best_cost)
        best_cost[update] = cost[update]
        best_product[update] = k
    ranking = {}
    for i, j in zip(*np.unravel_index(best_cost.argsort(axis=None), best_cost.shape), strict=True):
        if not np.isfinite(best_cost[i, j]):
            break
        family = tuple((abs(m), n) for m, n in (labels[i], labels[j]))
        index = best_product[i, j]
        ranking.setdefault(family, (products[index], i, j, best_cost[i, j]))
    return ranking
