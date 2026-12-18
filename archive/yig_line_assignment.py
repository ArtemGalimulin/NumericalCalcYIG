"""Точное суммирование по назначениям извлечённых линий диска ЖИГ."""

import numpy as np
from scipy.special import ndtr
from scipy.stats import norm


def assignment_weights(observed, centers, sigma, bounds, visibility, extra_count):
    """Отделить вес всех пропусков и собрать отношения весов пар к пропускам.

    Каждая расчётная мода даёт максимум одну линию. Независимые
    неназначенные линии имеют пуассоновскую плотность на частотном окне.
    В пределах 6σ нормальная плотность нормирована после усечения.
    """
    left, right = bounds
    tail = ndtr(-6.)
    normalizer = 1 - 2*tail
    inside = (ndtr(np.clip((right-centers)/sigma, -6, 6))
              - ndtr(np.clip((left-centers)/sigma, -6, 6))) / normalizer
    absent = 1 - visibility * inside
    delta = (observed[None, :] - centers[:, None]) / sigma
    density = np.where(abs(delta) <= 6, norm.pdf(delta)/(sigma*normalizer), 0.)
    clutter = extra_count / (right - left)
    pairs = visibility * density / (absent[:, None] * clutter)
    base = np.log(absent).sum() - extra_count + len(observed)*np.log(clutter)
    return base, pairs


def assignment_sum(pairs, marginals=False):
    """Просуммировать веса инъективных назначений по маскам измеренных линий.

    На каждой строке пропускаем моду или назначаем её одной свободной линии.
    Обратный проход даёт маргинальные вероятности отдельных пар.
    """
    n_modes, n_lines = pairs.shape
    active = np.flatnonzero(pairs.any(axis=1))
    edges = [np.flatnonzero(pairs[i]) for i in active]
    masks = np.arange(1 << n_lines)
    bits = 1 << np.arange(n_lines)
    free = [masks[(masks & bit) == 0] for bit in bits]

    mass = np.zeros(masks.size)
    mass[0] = 1.
    history = []
    for mode, line_ids in zip(active, edges, strict=True):
        if marginals:
            history.append(mass)
        updated = mass.copy()
        for line in line_ids:
            src = free[line]
            updated[src | bits[line]] += pairs[mode, line]*mass[src]
        mass = updated
    total = mass.sum()
    if not marginals:
        return total

    probabilities = np.zeros_like(pairs)
    backward = np.ones_like(mass)  # Любой финальный набор свободных линий допустим.
    for mode, line_ids, prefix in reversed(list(zip(active, edges, history, strict=True))):
        updated = backward.copy()
        for line in line_ids:
            src = free[line]
            continuation = pairs[mode, line]*backward[src | bits[line]]
            probabilities[mode, line] = prefix[src] @ continuation / total
            updated[src] += continuation
        backward = updated
    return total, probabilities


def exact_assignment(observed, centers, sigma, bounds, visibility, extra_count, marginals=False):
    """Дать лог-правдоподобие набора частот и, если нужно, вероятности пар."""
    base, pairs = assignment_weights(observed, centers, sigma, bounds, visibility, extra_count)
    if marginals:
        total, probabilities = assignment_sum(pairs, marginals=True)
        return base + np.log(total), probabilities
    return base + np.log(assignment_sum(pairs))
