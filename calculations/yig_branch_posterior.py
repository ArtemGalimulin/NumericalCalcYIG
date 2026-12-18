"""Общие по полю назначения наблюдаемых ветвей и их точные дискретные веса."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import gammaln

from yig_doublets import check_spectrum
from yig_measurements import dips, field_index

NAMES = ("B2−", "B2+", "B3", "B4−", "B4+", "B5", "L176", "L188", "L206")


def local_groups(run, row):
    """Найти пять групп по одному спектру вне полосы неподвижного фона."""
    f, y = run["frequency"][row], run["normalized"][row]
    peaks = dips(f, y, .015, 1., .6)
    lo_first, hi_first = (1400, 3450) if run["field"][row] <= 4100 else (3880, 5550)
    strong = peaks[(peaks[:, 0] > lo_first) & (peaks[:, 0] < hi_first)]
    if not len(strong):
        return None
    first = strong[strong[:, 1].argmax(), 0]
    neighbors = [first]
    for lo, hi in ((32., 60.), (77., 99.), (108., 137.), (139., 166.)):
        opts = peaks[(peaks[:, 0] >= first + lo) & (peaks[:, 0] < first + hi)]
        neighbors.append(opts[opts[:, 1].argmax(), 0] if len(opts) else np.nan)
    single = dict(frequency=[f], normalized=[y], s21=[run["s21"][row]],
                  peaks=np.array(neighbors)[None, :, None], crossing=[False])
    return check_spectrum(single, 0)


def extract_tracks(run, fields, checks=None):
    """Извлечь линии независимо на каждом поле, без расчётных частот диска."""
    first = np.full(len(fields), np.nan)
    offsets = np.full((len(fields), len(NAMES)), np.nan)
    for i, field in enumerate(fields):
        row = field_index(run, field)
        groups = local_groups(run, row) if checks is None else checks.get(field)
        if not groups or groups[0] is None:
            continue
        fit = groups[0].one
        first[i] = fit.center + fit.poles[0].item()
        peaks = dips(run["frequency"][row], run["normalized"][row], .015, 1.3, .5)
        peaks[:, 0] -= first[i]
        # Окна заданы по прослеженным в эксперименте группам.
        windows = [(2, 77, 99), (5, 139, 166), (6, 169, 183),
                   (7, 183, 199), (8, 200, 219)]
        for group, start in ((1, 0), (3, 3)):
            if groups[group] and groups[group].frequencies is not None:
                offsets[i, start:start+2] = np.asarray(groups[group].frequencies) - first[i]
            elif group == 3 and field >= 3450:
                # После смены глубин доминирует верхняя компонента B4.
                windows.append((4, 119, 137))
        for column, lo, hi in windows:
            candidates = peaks[(peaks[:, 0] >= lo) & (peaks[:, 0] < hi)]
            if len(candidates):
                offsets[i, column] = candidates[candidates[:, 1].argmax(), 0]
    return first, offsets


def paired_tracks(a, b, tolerance=1.5):
    """Усреднить только отстройки, повторившиеся в двух измерениях."""
    mask = abs(a[1] - b[1]) <= tolerance
    return (a[0] + b[0]) / 2, np.where(mask, (a[1] + b[1]) / 2, np.nan)


@lru_cache(maxsize=12)
def masks_for(n):
    """Для каждой ветви вернуть пары масок до и после назначения моды."""
    masks = np.arange(2**n)
    bits = 1 << np.arange(n)
    pairs = []
    for bit in bits:
        free = masks[(masks & bit) == 0]
        pairs.append((free, free | bit))
    return pairs, np.array([int(mask).bit_count() for mask in masks])


def assignment_sum(ratio, n_available, probability=None):
    """Просуммировать инъективные назначения и вычислить все маргинальные веса.

    ratio[i,j] — отношение плотности ветви i для моды j к плотности
    фоновой гипотезы. Ветви могут не иметь объяснения в данном каталоге.
    По умолчанию k равномерно, внутри k равновероятны все подгруппы.
    Если задано p, каждой подгруппе из k ветвей даём вес p^k (1-p)^(N-k).
    Внутри неё все упорядоченные выборки k разных меток равновероятны.
    """
    ratio = np.asarray(ratio, dtype=float)
    n = len(ratio)
    edges, sizes = masks_for(n)
    if n_available < n or (probability is not None and not 0 < probability <= 1):
        raise ValueError("Нужно хотя бы N меток и 0 < p ≤ 1.")
    if probability is None:
        subset = np.exp(gammaln(sizes+1) + gammaln(n-sizes+1) - gammaln(n+2))
    elif probability == 1:
        subset = (sizes == n).astype(float)
    else:
        subset = probability**sizes * (1.-probability)**(n-sizes)
    final = subset * np.exp(gammaln(n_available-sizes+1) - gammaln(n_available+1))
    forward = np.zeros_like(final)
    forward[0] = 1.
    history = []
    for j in np.flatnonzero(ratio.any(axis=0)):
        rows = np.flatnonzero(ratio[:, j])
        history.append((j, rows, forward))
        updated = forward.copy()
        for i in rows:
            free, taken = edges[i]
            updated[taken] += forward[free] * ratio[i, j]
        forward = updated
    evidence = forward @ final
    marginal = np.zeros_like(ratio)
    if evidence == 0:
        return 0., marginal
    backward = final
    for j, rows, before in reversed(history):
        updated = backward.copy()
        for i in rows:
            free, taken = edges[i]
            continuation = backward[taken] * ratio[i, j]
            marginal[i, j] = before[free] @ continuation / evidence
            updated[free] += continuation
        backward = updated
    return evidence, marginal


def residual_logpdf(errors, x, scatter, bias, drift, df=None):
    """Логарифм плотности невязок с общим сдвигом и наклоном для ветви."""
    cov = scatter**2*np.eye(len(x)) + bias**2 + drift**2*np.outer(x, x)
    inverse = np.linalg.inv(cov)
    quadratic = np.sum((errors @ inverse) * errors, axis=-1)
    if df is not None:
        quadratic = (df + len(x))*np.log1p(quadratic / df)
    return -.5 * (quadratic + np.linalg.slogdet(cov)[1])


@dataclass
class Posterior:
    """Распределение общего масштаба, маргинальные веса и метки с обоими знаками."""

    products: np.ndarray
    mass: np.ndarray
    labels: list
    signed: np.ndarray
    relative_evidence: float

    @property
    def signed_mass(self):
        """Вероятности знаковых мод после интегрирования по масштабу."""
        return np.einsum("p,pbz->bz", self.mass, self.signed)

    @property
    def families(self):
        """Сложить веса знаков одного углового порядка и добавить пропуск."""
        averaged = self.signed_mass
        result = {}
        for (m, n), column in zip(self.labels, averaged.T, strict=True):
            family = abs(m), n
            result[family] = result.get(family, 0.) + column
        result[None] = np.clip(1 - averaged.sum(axis=1), 0, 1)
        return result

    def summary(self):
        """Вернуть для каждой ветви все исходы по убыванию вероятности."""
        families = self.families
        return [sorted(((z, p[i]) for z, p in families.items()), key=lambda pair: -pair[1])
                for i in range(self.signed.shape[1])]

    def quantiles(self):
        """Квантили 5%, 50%, 95% произведения gM в МГц."""
        return self.products[np.searchsorted(self.mass.cumsum(), [.05, .5, .95])]


def infer(catalogue, fields, first, observed, products, *, scatter=.8, bias=1.5,
          drift=.3, probability=None, signed_slots=True, cutoff=-35., limit=245.,
          df=None, stretch=0.):
    """Проинтегрировать по gM на равномерной сетке и по меткам всех ветвей."""
    if len(products) < 2 or products[1] <= products[0] or not np.allclose(np.diff(products), products[1]-products[0]):
        raise ValueError("Требуется равномерная сетка gM.")
    if not np.isfinite(first).all() or not np.isfinite(observed).any(axis=0).all():
        raise ValueError("Проверьте опоры и наличие наблюдений по каждой ветви.")
    labels = catalogue.labels
    families = [(m if signed_slots else abs(m), n) for m, n in labels]
    names, group = np.unique(families, axis=0, return_inverse=True)
    members = np.bincount(group)
    # Обе частоты знаков участвуют с равными априорными весами.
    reference = catalogue.offsets([1900.], products)[:, 0]
    center = np.zeros((len(products), len(names)))
    for j, slot in enumerate(group):
        center[:, slot] += reference[:, j] / members[slot]
    eligible = center <= limit
    ratio = np.zeros((len(products), observed.shape[1], len(labels)))
    for start in range(0, len(products), 64):
        block = slice(start, start+64)
        predictions = catalogue.offsets(first, products[block])
        predictions *= (1 + stretch*(fields-3500.)/100)[None, :, None]
        for i, y in enumerate(observed.T):
            good = np.isfinite(y)
            x = (fields[good] - 3500.) / 100
            outlier = residual_logpdf(y[good] - 115., x, scatter, 75., 1.5, df)
            errors = predictions[:, good, :].transpose(0, 2, 1) - y[good]
            log_ratio = residual_logpdf(errors, x, scatter, bias, drift, df) - outlier
            ratio[block, i] = np.exp(np.where(log_ratio >= cutoff, log_ratio, -np.inf))
    ratio /= members[group]
    evidence = np.empty(len(products))
    for k, available in enumerate(eligible):
        pooled = np.zeros((observed.shape[1], len(names)))
        for i, row in enumerate(ratio[k]):
            pooled[i] = np.bincount(group, weights=row, minlength=len(names))
        pooled[:, ~available] = 0.
        evidence[k], weights = assignment_sum(pooled, available.sum(), probability)
        conditional = np.divide(weights, pooled, out=np.zeros_like(weights), where=pooled>0)
        # После обработки узла исходные отношения плотностей уже не нужны.
        ratio[k] *= conditional[:, group]
    evidence[[0, -1]] *= .5
    if not 0 < evidence.sum() < np.inf:
        raise ValueError("Нет численно разрешимой массы. Проверьте порог отсечения и модель.")
    return Posterior(products, evidence/evidence.sum(), labels, ratio,
                     evidence.sum() / (len(products) - 1))


def family_prediction(catalogue, first, product, families):
    """Для каждой пары (|m|, n) усреднить два знака с равными весами."""
    offsets = catalogue.offsets(first, product)[0]
    columns = []
    for m, n in families:
        indices = [catalogue.labels.index((s, n)) for s in {m, -m}]
        columns.append(offsets[:, indices].mean(axis=1))
    return np.column_stack(columns)


def predict_first(catalogue, product, fields, first, new_fields):
    """Установить линейную зависимость эффективного поля от метки магнита."""
    bias = catalogue.bias(first/product)
    g, intercept = np.polyfit(.1*fields, product*(1+bias), 1)
    new_bias = (g*.1*new_fields + intercept)/product - 1
    return product*catalogue.first(new_bias), g, intercept/g


def transfer(catalogue, products, fields, first, observed, train):
    """Назначить по обучению, прогнозировать отстройки и абсолютные частоты.

    Для каждой ветви возвращаем лучшую семью из каталога, даже если
    гипотеза без совпадения лидирует. В таком случае прогноз диагностический.
    """
    used = np.isfinite(observed[train]).any(axis=0)
    post = infer(catalogue, fields[train], first[train], observed[train][:, used], products)
    product = post.quantiles()[1]
    result = []
    for ranking in post.summary():
        family, prob = next(pair for pair in ranking if pair[0] is not None)
        result.append((family, prob, ranking[0][0] is not None))
    families = [row[0] for row in result]
    predicted, _, _ = predict_first(catalogue, product, fields[train], first[train], fields[~train])
    delta = family_prediction(catalogue, first[~train], product, families)
    absolute = predicted[:, None] + family_prediction(catalogue, predicted, product, families)
    delta_errors = np.full_like(observed[~train], np.nan)
    abs_errors = np.full_like(observed[~train], np.nan)
    delta_errors[:, used] = delta - observed[~train][:, used]
    abs_errors[:, used] = absolute - first[~train, None] - observed[~train][:, used]
    assigned = dict(zip(np.flatnonzero(used), result, strict=True))
    return product, assigned, delta_errors, abs_errors, predicted - first[~train]


def average_stretch(catalogue, fields, first, observed, products, rates, **options):
    """Усреднить по равновероятным наклонам с учётом правдоподобия данных."""
    weights = []
    mass = np.zeros(len(products))
    joint = np.zeros((len(products), observed.shape[1], len(catalogue.labels)))
    for rate in rates:
        result = infer(catalogue, fields, first, observed, products, stretch=rate, **options)
        weights.append(result.relative_evidence)
        unnormalized = result.relative_evidence * result.mass
        mass += unnormalized
        result.signed *= unnormalized[:, None, None]
        joint += result.signed
        del result
    np.divide(joint, mass[:, None, None], out=joint, where=mass[:, None, None] > 0)
    posterior = Posterior(products, mass/mass.sum(), catalogue.labels, joint, np.mean(weights))
    return posterior, np.array(weights) / np.sum(weights)
