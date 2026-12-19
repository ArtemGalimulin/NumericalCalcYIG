"""Сопоставление профилей диска и проверка частотных траекторий."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator, RegularGridInterpolator
from scipy.optimize import linear_sum_assignment

from yig_disk_solver import DiskSolver
from yig_neighbor_modes import REFERENCE_FIELD_T, REFERENCE_G


@dataclass
class ProfileNode:
    """Частоты, метки и нормированные профили на общей полярной сетке."""

    q: float
    frequencies: np.ndarray
    labels: list
    vectors: np.ndarray


def solve_profile_node(side, q, count=44, thickness_um=12.9):
    """Решить дисковую задачу и сохранить сопоставимые профили обеих компонент."""
    disk = DiskSolver(grid_side=side, thickness_m=thickness_um*1e-6,
                      gamma_over_2pi_Hz_T=REFERENCE_G * 1e9, alpha=0)
    spectrum = disk.solve(field_T=REFERENCE_FIELD_T, magnetization_T=q / 1000, mode_count=count)
    indices = [disk.classify(v) for v in spectrum.profiles.T]
    r = np.linspace(.015, .96, 28)
    phi = 2*np.pi*np.arange(72)/72
    locations = np.stack((r[:,None] * np.sin(phi), r[:,None] * np.cos(phi)), axis=-1)
    mask = disk.grid.mask
    grid = np.zeros((*mask.shape, 2, count), dtype=complex)
    grid[mask] = spectrum.profiles.reshape(mask.sum(), 2, count)
    coords = disk.grid.coord_m / disk.radius_m
    values = RegularGridInterpolator((coords, coords), grid, bounds_error=False, fill_value=0)(locations)
    vectors = (values*np.sqrt(r)[:,None,None,None]).reshape(-1, count).T.copy()
    vectors /= np.linalg.norm(vectors, axis=1)[:,None]
    return ProfileNode(q, spectrum.frequencies_MHz, [(p.m, p.n) for p in indices], vectors)


def match_profiles(left, right):
    """Максимизировать суммарное перекрытие мод при взаимно однозначном назначении."""
    if left.vectors.shape != right.vectors.shape:
        raise ValueError("Для сравнения нужны одинаковое число мод и общая сетка профилей.")
    mac = abs(left.vectors.conj() @ right.vectors.T)**2
    i,j = linear_sum_assignment(-mac)
    return j, mac[i,j]


def trace_catalogue(nodes, reference_q=272., min_mac=.85):
    """Проследить метки из общего узла по перекрытию профилей, отбрасывая разрывы."""
    nodes = sorted(nodes, key=lambda node: node.q)
    axis = np.array([node.q for node in nodes])
    origin = np.flatnonzero(axis == reference_q).item()
    ref = nodes[origin]
    order = np.broadcast_to(np.arange(len(ref.labels)), (len(axis),len(ref.labels))).copy()
    overlap = np.ones_like(order, dtype=float)
    for direction in (-1,1):
        for i in range(origin+direction, len(axis) if direction>0 else -1, direction):
            prev = i-direction
            indices, mac = match_profiles(nodes[prev], nodes[i])
            order[i] = indices[order[prev]]
            overlap[i] = mac[order[prev]]
    votes = np.array([[node.labels[j] for j in indices] for node,indices in zip(nodes,order,strict=True)],dtype=object)
    labels = []
    for j in range(len(ref.labels)):
        count = Counter(tuple(label) for label in votes[:,j] if label[1] is not None)
        best = count.most_common(1)
        labels.append(best[0][0] if best and best[0][1] > len(axis)/2 else (None,None))
    duplicates = Counter(labels)
    keep = [j for j,z in enumerate(labels) if z[1] is not None and duplicates[z] == 1
            and min(overlap[:,j]) >= min_mac]
    keep.sort(key=lambda j: (labels[j] != (0,0), ref.frequencies[j]))
    if not keep or labels[keep[0]] != (0,0):
        raise ValueError("Не удалось проследить опорную моду (0,0).")
    vals = np.array([n.frequencies[ix] for n,ix in zip(nodes,order,strict=True)])
    return ([labels[j] for j in keep], PchipInterpolator(axis, vals[:,keep], axis=0, extrapolate=False),
            overlap[:,keep], vals[:,0], order, labels)


def nominal_grid(curve, fields, first, train, step_m, step_g, shift_mT=0.):
    """Построить обычную сетку M, g около допустимой полосы первой линии."""
    scale = (fields*1e-4 + shift_mT*1e-3) / REFERENCE_FIELD_T
    lower, upper = curve.x[[0,-1]]
    m_values = np.arange(np.ceil(lower*scale.max()/step_m)*step_m, upper*scale.min(), step_m)
    reference = curve(m_values[:,None]/scale) * (scale/REFERENCE_G)[None,:,None]
    b1 = reference[:,train,0]
    optimum_g = (b1 @ first[train]) / np.sum(b1**2,axis=1)
    shifts = np.arange(-int(.15/step_g),int(.15/step_g)+1)*step_g
    g_values = optimum_g[:,None] + shifts
    error = b1[:,None,:]*g_values[:,:,None] - first[train]
    b1_chi2 = (error**2).sum(axis=-1)/.75**2
    i,j = np.nonzero(b1_chi2 <= b1_chi2.min()+25.)
    selected_g = g_values[i,j]
    return (np.column_stack((m_values[i],selected_g)), reference[i]*selected_g[:,None,None],
            b1_chi2[i,j])


def _anchor_q(curve, first, products):
    """Восстановить M H*/H по произведению gM и первой частоте."""
    axis = np.linspace(*curve.x[[0,-1]], 4001)
    ratios = curve(axis)[:,0] / (REFERENCE_G*axis)
    if np.any(np.diff(ratios)>=0):
        raise ValueError("Для восстановления поля требуется монотонная опорная ветвь.")
    inverse = PchipInterpolator(ratios[::-1],axis[::-1],extrapolate=False)
    return inverse(first[None,:] / products[:,None])


def anchored_grid(curve, first, products):
    """Использовать измеренную B1 как опору и построить условный прогноз."""
    q = _anchor_q(curve, first, products)
    valid = np.isfinite(q).all(axis=1)
    q, products = q[valid], products[valid]
    frequencies = curve(q) * (products[:,None]/(REFERENCE_G*q))[...,None]
    return products[:,None], frequencies, np.zeros(len(products))


def shifted_grid(curve, fields, first, train, products, limit_mT=50.):
    """Оценить общую добавку к полю по B1 на обучении для каждого gM."""
    lab_T = fields*1e-4
    q = _anchor_q(curve, first[train], products)
    target = products[:,None]*REFERENCE_FIELD_T/q
    design = np.column_stack((lab_T[train],np.ones(train.sum())))
    gamma, intercept = (target @ np.linalg.pinv(design).T).T
    offset_mT = 1000*intercept/gamma
    x = gamma[:,None]*lab_T + intercept[:,None]
    with np.errstate(divide="ignore",invalid="ignore"):
        q = products[:,None]*REFERENCE_FIELD_T/x
    frequencies = curve(q) * (x/(REFERENCE_G*REFERENCE_FIELD_T))[...,None]
    valid = np.isfinite(frequencies).all(axis=(1,2)) & (abs(offset_mT)<=limit_mT)
    params = np.column_stack((products/gamma,gamma,offset_mT))
    theory = frequencies[valid]
    score = np.sum(((theory[:,train,0]-first[train])/.75)**2,axis=1)
    return params[valid], theory, score


def branch_cost(observed, modeled, fields, scatter, bias, drift):
    """Оценить согласие траектории с учётом общих ошибок уровня и наклона."""
    n, modes = modeled.shape[0], modeled.shape[2]
    cost = np.full((n,observed.shape[1],modes),1e8)
    for i,branch in enumerate(observed.T):
        seen = np.isfinite(branch)
        if not seen.any():
            continue
        x = (fields[seen]-3500)/100
        covariance = (scatter**2*np.eye(len(x)) + bias**2
                      + drift**2*np.outer(x,x))
        difference = modeled[:,seen]-branch[seen][None,:,None]
        cost[:,i] = np.einsum("ntm,tu,num->nm",difference,np.linalg.inv(covariance),difference,
                              optimize=True)
    return cost


def doublet_constraints(observed, modeled, gap_tolerance=2.):
    """Допустимые пары по порядку и RMSE расщепления на обучающих полях."""
    constraints = []
    for low,high in ((0,1),(3,4)):
        seen = np.isfinite(observed[:,[low,high]]).all(axis=1)
        if not seen.any():
            continue
        gap = modeled[:,seen,None,:] - modeled[:,seen,:,None]
        measured = observed[seen,high]-observed[seen,low]
        good = np.all(gap>0,axis=1) & (np.mean((gap-measured[None,:,None,None])**2,axis=1)
                                      <= gap_tolerance**2)
        constraints.append((low,high,good))
    return constraints


def joint_fit(cost, b1_cost, labels, missing=12., constraints=(), alternatives=True,
              physical_rival=False, required=()):
    """Совместно подобрать параметры и неперекрывающиеся метки целых ветвей.

    Для каждой выбранной семьи дополнительно переподобрать все параметры,
    запретив эту семью на данной ветви. При physical_rival также запрещаем
    пропуск этой ветви. required задаёт наблюдаемые ветви без права пропуска.
    Баллы диагностические.
    """
    branch_count, mode_count = cost.shape[1:]
    table = np.concatenate((cost,np.full((len(cost),branch_count,branch_count),missing)),axis=2)
    if len(required):
        table[:,list(required),mode_count:] = 1e9
    rows = np.arange(branch_count)
    minima = b1_cost + table.min(axis=2).sum(axis=1)
    families = np.array([(abs(m),n) for m,n in labels])

    def matching(matrix,k,cutoff):
        """Разобрать конфликтные пары, сохраняя точную нижнюю границу."""
        _, columns = linear_sum_assignment(matrix)
        weights = matrix[rows,columns]
        total = weights.sum()+b1_cost[k]
        if total >= cutoff or np.any(weights>=1e8):
            return cutoff,None
        for a,b,good in constraints:
            i,j = columns[[a,b]]
            if max(i,j) >= mode_count or good[k,i,j]:
                continue
            left = matrix.copy()
            left[a,i] = 1e9
            best, chosen = matching(left,k,cutoff)
            right = matrix.copy()
            right[a] = 1e9
            right[a,i] = matrix[a,i]
            right[b,j] = 1e9
            second, other = matching(right,k,best)
            return (second,other) if other is not None else (best,chosen)
        return total,columns

    def optimize(forbid_branch=None, forbidden=None):
        """Перебрать узлы, отсеивая их по точной нижней границе балла."""
        best, selected, matches = np.inf, None, None
        for k in minima.argsort():
            if minima[k] >= best:
                break
            matrix = table[k].copy() if forbidden is not None else table[k]
            if forbidden is not None:
                matrix[forbid_branch,np.flatnonzero(forbidden)] = 1e9
            total, columns = matching(matrix,k,best)
            if columns is not None:
                best, selected, matches = total,k,columns
        if matches is None:
            return np.inf,0,np.full(branch_count,-1,dtype=int)
        return best,selected,np.where(matches<mode_count,matches,-1)

    score, node, chosen = optimize()
    competitors = {}
    if alternatives:
        for i,j in enumerate(chosen):
            if j>=0:
                forbidden = np.all(families == families[j],axis=1)
                competitors[i] = optimize(i, np.r_[forbidden,np.full(branch_count,physical_rival)])
            else:
                # Для неназначенной ветви показываем лучшее вынужденное назначение.
                competitors[i] = optimize(i, np.arange(mode_count+branch_count)>=mode_count)
    return score,node,chosen,competitors


def viterbi_modes(observed, predicted, penalty, scatter=.6):
    """Проследить каждую ветвь при заданной цене изменения метки.

    Диагностический расчёт при фиксированных параметрах. Пропущенный
    отсчёт не создаёт эмиссии, а метка переносится к следующему наблюдению.
    Каждая линия анализируется отдельно, без условия взаимной исключительности.
    """
    tracks = []
    for branch in observed.T:
        seen = np.flatnonzero(np.isfinite(branch))
        if not len(seen):
            tracks.append(np.array([],dtype=int))
            continue
        emission = ((predicted[seen]-branch[seen,None])/scatter)**2
        distance = emission[0].copy()
        size = len(distance)
        changes = np.full((size,size),penalty)
        np.fill_diagonal(changes,0.)
        parents = []
        for likelihood in emission[1:]:
            possible = distance[:,None]+changes
            parents.append(possible.argmin(axis=0))
            distance = likelihood+possible.min(axis=0)
        path = [distance.argmin()]
        for previous in reversed(parents):
            path.append(previous[path[-1]])
        tracks.append(np.array(path[::-1]))
    return tracks
