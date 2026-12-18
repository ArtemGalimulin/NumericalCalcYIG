"""Разрешение близких резонансных линий по комплексному S21."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import least_squares

from yig_measurements import COLD_TEST, COLD_TRAIN, dips


@dataclass(frozen=True)
class ResonanceFit:
    """Локальный фон, комплексные амплитуды, центры и полуширины линий."""

    center: float
    halfwindow: float
    poles: np.ndarray
    coefficients: np.ndarray
    sign: int
    interior: bool
    background_degree: int = 1

    def basis(self, offset):
        """Построить полиномиальный фон и отклики отдельных резонансов."""
        centers, widths = self.poles
        response = 1 / (offset[:, None] - centers + 1j * self.sign * widths)
        background = np.polynomial.polynomial.polyvander(offset / self.halfwindow, self.background_degree)
        return np.column_stack((background, response))

    def predict(self, frequency):
        """Вычислить комплексный отклик с вычтенной кабельной фазой."""
        return self.basis(frequency - self.center) @ self.coefficients


@dataclass(frozen=True)
class DoubletCheck:
    """Исходные точки, результат сравнения и модели для иллюстрации."""

    frequency: np.ndarray
    response: np.ndarray
    one: ResonanceFit
    two: ResonanceFit
    gain: float
    relative_error: float
    frequencies: tuple | None

    @property
    def status(self):
        """Отличить разрешённый дублет, достаточную одиночную модель и сомнительный срез."""
        if self.frequencies is not None:
            return "doublet"
        return "single" if self.relative_error <= .20 else "uncertain"


@dataclass(frozen=True)
class SurveyCheck:
    """Результат одной группы со ссылкой на проход, поле и соседние проверки."""

    run: str
    field: float
    temperature: float
    group: int
    first_peak: float
    check: DoubletCheck
    supported: bool = False


@dataclass(frozen=True)
class TripletCheck:
    """Результат проверки трёх линий в уже найденной группе."""

    record: SurveyCheck
    frequencies: tuple | None
    repeated: bool = False


def strongest_in_groups(frequency, amplitude, tracked):
    """Уточнить центры групп по самым выраженным минимумам вблизи меток ветвей."""
    centers = tracked.copy()
    peaks = dips(frequency, amplitude, .015, 1., .6)
    for j in np.flatnonzero(np.isfinite(tracked)):
        # Окна соседних групп не перекрываются.
        distances = abs(np.delete(tracked, j) - tracked[j])
        radius = min(9., .45 * np.min(distances[np.isfinite(distances)], initial=np.inf))
        local = peaks[abs(peaks[:, 0] - tracked[j]) <= radius]
        if len(local):
            centers[j] = local[local[:, 1].argmax(), 0]
    return centers, peaks


def _fit(frequency, trace, center, halfwindow, mask, starts, signs, background_degree=1):
    """Подобрать центры и ширины, исключая линейные коэффициенты из оптимизации."""
    x, y = frequency[mask] - center, trace[mask]
    count = starts[0].shape[1]
    background = np.polynomial.polynomial.polyvander(x / halfwindow, background_degree)
    center_limit = min(10., halfwindow - 2.)
    lower = np.array([[-center_limit] * count, [.6] * count])
    upper = np.array([[center_limit] * count, [12.] * count])
    q, _ = np.linalg.qr(background)
    target = y - q @ (q.T @ y)
    scale = max(np.linalg.norm(target), 1e-12)
    evaluated = {}

    def design(poles, sign):
        """Выдать столбцы фона и комплексных резонансов на точках обучения."""
        positions, widths = poles.reshape(2, count)
        return np.column_stack((background, 1 / (x[:, None] - positions + 1j * sign * widths)))

    def evaluate(poles, sign):
        """Вычислить невязку и её производную с учётом исключения линейных параметров."""
        key = (sign, *poles)
        if evaluated.get("key") != key:
            response = design(poles, sign)[:, background_degree + 1:]
            response_derivative = np.column_stack((response**2, -1j * sign * response**2))
            derivative = response_derivative - q @ (q.T @ response_derivative)
            columns = response - q @ (q.T @ response)
            adjoint = columns.conj().T
            gram = adjoint @ columns
            largest = np.max(gram.diagonal().real)
            determinant = (gram[0, 0].real * gram[-1, -1].real - abs(gram[0, -1])**2)
            if count == 1:
                inverse = np.array([[1 / max(largest, 1e-12)]])
            elif count == 2 and determinant > 1e-12 * largest**2:
                inverse = np.array([[gram[1, 1], -gram[0, 1]],
                                    [-gram[1, 0], gram[0, 0]]]) / determinant
            else:
                inverse = np.linalg.pinv(gram, rcond=1e-12, hermitian=True)
            inverse_design = inverse @ adjoint
            coefficients = inverse_design @ target
            error = columns @ coefficients - target
            direct = derivative * np.tile(coefficients, 2)
            # Производная невязки включает изменение амплитуд при сдвиге полюсов.
            adjoint_error = np.zeros((count, 2 * count), dtype=complex)
            adjoint_error[np.tile(np.arange(count), 2), np.arange(2 * count)] = derivative.conj().T @ error
            jacobian = direct - columns @ (inverse_design @ direct + inverse @ adjoint_error)
            evaluated.update(key=key, residual=np.r_[error.real, error.imag] / scale,
                             jacobian=np.vstack((jacobian.real, jacobian.imag)) / scale)
        return evaluated["residual"], evaluated["jacobian"]

    fits = []
    for sign in signs:
        for start in starts:
            point = np.clip(start, lower + .06, upper - .06)
            fit = least_squares(lambda p: evaluate(p, sign)[0], point.ravel(),
                                jac=lambda p: evaluate(p, sign)[1],
                                bounds=(lower.ravel(), upper.ravel()), max_nfev=45)
            fits.append((fit, sign))
    best, sign = min(fits, key=lambda pair: pair[0].cost)
    poles = best.x.reshape(2, count)
    order = np.argsort(poles[0])
    poles = poles[:, order]
    coefficients = np.linalg.lstsq(design(poles, sign), y, rcond=None)[0]
    interior = best.success and np.all(poles > lower + .02) and np.all(poles < upper - .02)
    return ResonanceFit(center, halfwindow, poles, coefficients, sign, bool(interior), background_degree)


def resolve_group(frequency, s21, center, halfwindows=(13., 17.), nearby=()):
    """Проверить выигрыш двух линий на независимой половине точек и в двух окнах."""
    wide = abs(frequency - center) <= 90.
    x, trace = frequency[wide], s21[wide]
    step = np.median(np.diff(x)) if len(x) > 1 else np.inf
    inner, outer = halfwindows
    if (inner < 9 or outer - inner < 2 or x.size < 20
            or min(center - x[0], x[-1] - center) < outer):
        return None
    flank = (abs(x[1:] - center) > 22) & (abs(x[:-1] - center) > 22)
    if not flank.any():
        return None
    slope = np.median(np.angle(trace[1:][flank] * trace[:-1][flank].conj()) / np.diff(x)[flank])
    use = abs(x - center) <= outer
    x, trace = x[use], trace[use] * np.exp(-1j * slope * (x[use] - center))
    trace = trace / np.median(abs(trace))
    min_gap = max(1.4, 2 * step)
    nearby = np.asarray(nearby)
    one_start = (np.array([[0.], [3.]]),)
    indices = np.arange(len(trace))

    def score(halfwindow, parity, seed=None):
        """Обучить на одной половине сетки и измерить ошибку на другой."""
        inside = abs(x - center) <= halfwindow
        test = inside & (indices % 2 == parity)
        train = inside & ~test
        if min(train.sum(), test.sum()) < 9:
            return None
        one = _fit(x, trace, center, halfwindow, train, one_start, (-1, 1))
        start = np.array([[-3., 3.], [2.4, 3.2]])
        starts = [start]
        if seed is not None:
            starts.insert(0, seed)
        else:
            if len(nearby) >= 2:
                starts.append(np.array([np.sort(nearby[:2] - center), [2.5, 2.5]]))
            else:
                starts.extend((np.array([[-5., 0.], [2.4, 3.2]]),
                               np.array([[0., 5.], [3.2, 2.4]])))
        two = _fit(x, trace, center, halfwindow, train, starts, (one.sign,))
        first_error = np.sqrt(np.mean(abs(one.predict(x[test]) - trace[test])**2))
        second_error = np.sqrt(np.mean(abs(two.predict(x[test]) - trace[test])**2))
        background = one.basis(x[test] - center)[:, :2]
        signal = trace[test] - background @ one.coefficients[:2]
        relative = first_error / max(np.sqrt(np.mean(abs(signal)**2)), 1e-12)
        height = abs(two.coefficients[2:]) / two.poles[1]
        gap = np.diff(two.poles[0]).item()
        good = (two.interior and min_gap <= gap <= 15.
                and height.min() >= max(.1 * height.max(), 3 * second_error))
        return one, two, 1 - second_error / max(first_error, 1e-12), relative, good

    first = score(inner, 0)
    if first is None:
        return None
    one, two, gain, relative, good = first
    gains = [gain]
    relatives = [relative]
    positions = [two.poles[0]]
    accepted = good and gain >= .20
    if accepted:
        for window, parity in ((inner, 1), (outer, 0), (outer, 1)):
            result = score(window, parity, two.poles)
            if result is None:
                accepted = False
                break
            _, trial, gain, relative, good = result
            gains.append(gain)
            relatives.append(relative)
            positions.append(trial.poles[0])
            if not good or gain < .20 or np.max(np.ptp(positions, axis=0)) > 1.:
                accepted = False
                break
    frequencies = tuple(center + np.median(positions, axis=0)) if accepted else None
    return DoubletCheck(x, trace, one, two, min(gains), max(relatives), frequencies)


def check_spectrum(run, row):
    """Разрешить дублеты во всех найденных группах одного чистого среза."""
    if run["crossing"][row]:
        return None
    frequency = run["frequency"][row]
    raw = run["s21"][row]
    centers, peaks = strongest_in_groups(frequency, run["normalized"][row], run["peaks"][row, :, 0])
    groups = []
    for j, center in enumerate(centers):
        if not np.isfinite(center):
            groups.append(None)
            continue
        distances = abs(np.delete(centers, j) - center)
        outer = min(17., .48 * np.min(distances[np.isfinite(distances)], initial=np.inf))
        inner = min(13., outer - 2.5)
        near = peaks[abs(peaks[:, 0] - center) <= min(9., inner - 1.)]
        ordered = near[np.argsort(-near[:, 1]), 0]
        groups.append(resolve_group(frequency, raw, center, (inner, outer), ordered))
    return groups


def _visible_triplet_start(check):
    """Использовать три самых выраженных минимума как старт для подгонки."""
    minima = dips(check.frequency, 20 * np.log10(abs(check.response)), .008, 1.4, .4)
    if len(minima) < 3:
        return None
    observed = np.sort(minima[np.argsort(-minima[:, 1])[:3], 0])
    return np.array([observed - check.one.center, [2., 2., 2.]])


def _compare_triplet(check, starts, background_degree=1, screen=False):
    """Сравнить две и три линии в двух окнах и на обеих половинах сетки."""
    center = check.one.center
    frequency, response = check.frequency, check.response
    min_gap = max(1.4, 2 * np.median(np.diff(frequency)))
    position, gains, valid = [], [], []
    two_starts = (check.two.poles,)
    if screen:
        two_starts += (np.array([[-3., 3.], [2.5, 2.5]]),)
    for window in (check.one.halfwindow, np.max(abs(frequency - center))):
        inside = abs(frequency - center) <= window
        for parity in (0, 1):
            test = inside & (np.arange(frequency.size) % 2 == parity)
            train = inside & ~test
            two = _fit(frequency, response, center, window, train, two_starts, (check.two.sign,), background_degree)
            three = _fit(frequency, response, center, window, train, starts, (two.sign,), background_degree)
            err_two = np.sqrt(np.mean(abs(two.predict(frequency[test]) - response[test])**2))
            err_three = np.sqrt(np.mean(abs(three.predict(frequency[test]) - response[test])**2))
            gains.append(1 - err_three / max(err_two, 1e-12))
            position.append(three.poles[0].copy())
            height = abs(three.coefficients[background_degree+1:]) / three.poles[1]
            valid.append(three.interior and np.min(np.diff(three.poles[0])) >= min_gap
                         and np.min(height) >= max(.1 * np.max(height), 3 * err_three))
            if screen:
                if not valid[-1] or gains[-1] < .20 or np.ptp(position, axis=0).max() > 1.:
                    return None
                starts = (three.poles,)
    spread = np.ptp(position, axis=0).max()
    supported = all(valid) and min(gains) >= .20 and spread <= 1.
    return frequency, response, two, three, center + np.median(position, axis=0), min(gains), spread, supported


def check_triplet(run, row, group):
    """Сравнить две и три линии в примере с тремя видимыми минимумами."""
    groups = check_spectrum(run, row)
    if groups is None or groups[group - 1] is None:
        raise ValueError(f"Недоступно частотное окно для группы B{group}.")
    check = groups[group - 1]
    start = _visible_triplet_start(check)
    if start is None:
        raise ValueError("Для этой проверки нужны три заметных минимума.")
    return _compare_triplet(check, (start,))


def _screen_triplet(record):
    """Предложить третий центр и проверить его при линейном и квадратичном фоне."""
    check = record.check
    visible = _visible_triplet_start(check)
    if not record.supported and visible is None:
        return None
    centers, widths = check.two.poles
    starts = [] if visible is None else [visible]
    for offset in (centers[0]-3., centers.mean(), centers[1]+3.):
        trial = np.array([np.r_[centers, offset], np.r_[widths, 2.]])
        starts.append(trial[:, np.argsort(trial[0])])
    linear = _compare_triplet(check, tuple(starts), screen=True)
    if linear is None:
        return TripletCheck(record, None)
    quadratic = _compare_triplet(check, (linear[3].poles,), background_degree=2, screen=True)
    if quadratic is None or np.max(abs(linear[4] - quadratic[4])) > 1.:
        return TripletCheck(record, None)
    return TripletCheck(record, tuple(linear[4]))


def scan_triplets(records, runs, workers=1):
    """Искать третью линию в B2–B4 и проверять продолжение на соседних полях."""
    selected = [record for record in records if 2 <= record.group <= 4]
    if workers == 1:
        results = list(map(_screen_triplet, selected))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_screen_triplet, selected, chunksize=12))
    tested = [result for result in results if result is not None]
    accepted = {(r.record.run, r.record.field, r.record.group): r for r in tested if r.frequencies is not None}
    repeat = {COLD_TRAIN: COLD_TEST, COLD_TEST: COLD_TRAIN}
    for key, result in accepted.items():
        name, field, group = key
        fields = runs[name]["field"]
        row = np.searchsorted(fields, field)
        neighbors = fields[max(row-1, 0):row+2]
        for neighbor in neighbors[neighbors != field]:
            other = accepted.get((name, neighbor, group))
            if other is not None:
                drift = other.record.first_peak - result.record.first_peak
                if np.max(abs(np.subtract(other.frequencies, result.frequencies) - drift)) <= 4.:
                    accepted[key] = replace(result, repeated=True)
                    break
        other = accepted.get((repeat.get(name), field, group))
        if other is not None and np.max(abs(np.subtract(other.frequencies, result.frequencies))) <= 1.:
            accepted[key] = replace(result, repeated=True)
    return [accepted.get((r.record.run, r.record.field, r.record.group), r) for r in tested]


def _check_run(run):
    """Проверить все группы в доступных срезах от 3000 до 5000 Э."""
    records = []
    selected = (run["field"] >= 3000) & (run["field"] <= 5000) & ~run["crossing"]
    for row in np.flatnonzero(selected):
        for group, check in enumerate(check_spectrum(run, row), start=1):
            if check is not None:
                records.append((row, SurveyCheck(run["name"], run["field"][row],
                                run["temperature"][row], group, run["peaks"][row, 0, 0], check)))
    return records


def scan_doublets(runs, workers=1):
    """Проверить все проходы и отметить пары, продолжающиеся на соседних полях или в повторе."""
    if workers == 1:
        per_run = list(map(_check_run, runs.values()))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            per_run = list(pool.map(_check_run, runs.values()))
    records = [(row, record) for track in per_run for row, record in track]
    split = {(record.run, row, record.group): record for row, record in records
             if record.check.frequencies is not None}
    repeat = {COLD_TRAIN: COLD_TEST, COLD_TEST: COLD_TRAIN}
    cold = {(record.run, record.field, record.group): record for record in split.values()
            if record.run in repeat}
    results = []
    for row, record in records:
        connected = False
        if record.check.frequencies is not None:
            frequencies = np.asarray(record.check.frequencies)
            for other in (split.get((record.run, row - 1, record.group)),
                          split.get((record.run, row + 1, record.group))):
                if other is not None:
                    drift = other.first_peak - record.first_peak
                    connected |= bool(np.max(abs(np.asarray(other.check.frequencies) - frequencies - drift)) <= 4.)
            other = cold.get((repeat.get(record.run), record.field, record.group))
            if other is not None:
                connected |= bool(np.max(abs(np.asarray(other.check.frequencies) - frequencies)) <= 1.)
        results.append(replace(record, supported=connected))
    return results
