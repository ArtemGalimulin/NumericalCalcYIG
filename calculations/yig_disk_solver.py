"""Собственные моды насыщенного диска на однослойной сетке в СИ."""

from dataclasses import dataclass
from functools import cached_property
from numbers import Integral
from typing import NamedTuple

import numpy as np
from scipy.fft import irfft2, next_fast_len, rfft2
from scipy.interpolate import RegularGridInterpolator
from scipy.linalg import eig, eigvals
from scipy.sparse.linalg import LinearOperator, cg, eigs


DEFAULT_RADIUS_M = 1e-3
DEFAULT_THICKNESS_M = 12.9e-6
DEFAULT_GAMMA_HZ_PER_T = 28.0e9
DEFAULT_ALPHA = 0.47e-3


def poles(k, n, alpha=DEFAULT_ALPHA, vectors=False):
    """Вернуть n нижних комплексных частот (f − iΓ/2π)/P и, по запросу, профили.

    k — безразмерная матрица восстанавливающего поля. В первой половине
    вектора записаны все u₁, во второй — все u₂, поэтому J меняет блоки местами.
    """
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("Коэффициент Гильберта должен быть конечным и неотрицательным.")
    m = len(k) // 2
    if k.shape != (2*m, 2*m) or not 1 <= n <= m:
        raise ValueError("Проверьте размер матрицы и число мод.")
    jk = np.vstack((-k[m:], k[:m]))
    L = (jk - alpha*k) / (1 + alpha**2)
    if vectors:
        values, vec = eig(L)
    else:
        values = eigvals(L)
    ids = np.flatnonzero(values.imag < 0)
    if len(ids) != m or np.max(values.real) > 1e-10*np.max(abs(values)):
        raise ArithmeticError("Нарушена устойчивость равновесия или потеряна пара частот.")
    ids = ids[np.argsort(-values.imag[ids])[:n]]
    z = 1j * values[ids]
    return (z, vec[:, ids]) if vectors else z


class DiskGrid(NamedTuple):
    """Шаг, координаты центров и маска магнитных ячеек."""

    step_m: float
    coord_m: np.ndarray
    mask: np.ndarray


class ModeSpectrum(NamedTuple):
    """Собственные пары в порядке роста частоты.

    Каждый столбец profiles содержит компоненты x, y подряд для каждой
    ячейки, выбранной маской по строкам. Частоты в Гц, λ в 1/с.
    """

    frequencies_Hz: np.ndarray
    cell_count: int
    profiles: np.ndarray
    eigenvalues: np.ndarray
    residuals: np.ndarray

    @property
    def frequencies_MHz(self):
        """Вернуть частоты в МГц для сравнения со спектрами."""
        return self.frequencies_Hz / 1e6

    @property
    def decay_rates_per_s(self):
        """Вернуть скорости затухания амплитуды Γ в обратных секундах."""
        return np.maximum(-self.eigenvalues.real, 0)

    @property
    def linewidths_MHz(self):
        """Вернуть полные ширины изолированных лоренцевых линий Γ/π в МГц."""
        return self.decay_rates_per_s / (np.pi * 1e6)


class ModeProfile(NamedTuple):
    """Индексы моды и нормированный радиальный профиль главной гармоники."""

    m: int
    n: int | None
    share: float
    rho: np.ndarray
    radial: np.ndarray
    peak: int
    phase_reference: complex


def disk_grid(side, *, radius_m=DEFAULT_RADIUS_M):
    """Вернуть шаг, центры ячеек и маску ЖИГ."""
    if not isinstance(side, Integral) or side < 1:
        raise ValueError("Размер сетки должен быть положительным целым.")
    if not np.isfinite(radius_m) or radius_m <= 0:
        raise ValueError("Радиус должен быть положительным.")
    step_m = 2*radius_m / side
    coord_m = (np.arange(side) + .5)*step_m - radius_m
    mask = coord_m[:, None]**2 + coord_m[None, :]**2 < radius_m**2
    coord_m.setflags(write=False)
    mask.setflags(write=False)
    return DiskGrid(step_m, coord_m, mask)


def _ratio(numerator, denominator):
    """Разделить поэлементно. При нулевом знаменателе вернуть ноль.

    В формулах Ньюэлла общий множитель такого слагаемого равен нулю.
    """
    return np.divide(
        numerator, denominator, out=np.zeros_like(numerator + denominator),
        where=denominator != 0,
    )


def _diagonal_primitive(x, y, z):
    """Вычислить F по модулям аргументов в шагах сетки.

    Первый аргумент задаёт ось компоненты. Для Nzz передаём (z, x, y).
    """
    x, y, z = np.abs(x), np.abs(y), np.abs(z)
    radius = np.sqrt(x*x + y*y + z*z)
    return (
        (2*x*x - y*y - z*z) * radius / 6
        - x*y*z * np.arctan(_ratio(y*z, x*radius))
        + y*(z*z-x*x)/2 * np.arcsinh(_ratio(y, np.hypot(x, z)))
        + z*(y*y-x*x)/2 * np.arcsinh(_ratio(z, np.hypot(x, y)))
    )


def _offdiagonal_primitive(x, y, z):
    """Вычислить G по модулям аргументов и восстановить знак sign(x)*sign(y).
    """
    sign = np.sign(x) * np.sign(y)
    x, y, z = np.abs(x), np.abs(y), np.abs(z)
    radius = np.sqrt(x*x + y*y + z*z)
    return sign * (
        x*y*z * np.arcsinh(_ratio(z, np.hypot(x, y)))
        + y*(3*z*z-y*y)/6 * np.arcsinh(_ratio(x, np.hypot(y, z)))
        + x*(3*z*z-x*x)/6 * np.arcsinh(_ratio(y, np.hypot(x, z)))
        - z**3/6 * np.arctan(_ratio(x*y, z*radius))
        - z*y*y/2 * np.arctan(_ratio(x*z, y*radius))
        - z*x*x/2 * np.arctan(_ratio(y*z, x*radius))
        - x*y*radius/3
    )


def demag_kernel(side, thickness_over_step):
    """Вернуть таблицы Nxx, Nyy, Nxy, Nzz по смещениям.

    Суммируем девять разностей при z = d/Δ и z = 0 с весами Ньюэлла.
    Nyy получаем транспонированием Nxx. Строки и столбцы таблиц задают
    смещения по y и x. Выборка kernel[pair_offsets] даёт значения для [i, j].
    """
    if side < 1 or thickness_over_step <= 0:
        raise ValueError("Размеры сетки и ячеек должны быть положительными.")

    # Размеры выражены в шагах сетки. Расширенная точность нужна при вычитании.
    offsets = np.arange(1 - side, side, dtype=np.longdouble)
    x, y = offsets[None, :], offsets[:, None]
    d = np.longdouble(thickness_over_step)
    nxx = np.zeros((offsets.size, offsets.size), dtype=np.longdouble)
    nxy = np.zeros_like(nxx)
    nzz = np.zeros_like(nxx)

    # Разности первообразных учитывают конечный размер источника и приёмника.
    stencil = ((-1, 1), (0, -2), (1, 1))
    for dx, weight_x in stencil:
        for dy, weight_y in stencil:
            xx, yy = x + dx, y + dy
            weight = weight_x * weight_y
            nxx += weight * (_diagonal_primitive(xx, yy, d) - _diagonal_primitive(xx, yy, 0))
            nxy += weight * (_offdiagonal_primitive(xx, yy, d) - _offdiagonal_primitive(xx, yy, 0))
            nzz += weight * (_diagonal_primitive(d, xx, yy) - _diagonal_primitive(0, xx, yy))

    # Безразмерные коэффициенты в соглашении H_d = -N M в СИ.
    scale = -1 / (2 * np.pi * d)
    return tuple(np.asarray(scale * component, dtype=float) for component in (nxx, nxx.T, nxy, nzz))


@dataclass(frozen=True)
class DiskSolver:
    """Решатель для фиксированной геометрии, которую можно использовать на разных полях.

    grid_side — число ячеек вдоль диаметра. Толщина представлена одним слоем.
    alpha — коэффициент затухания Гильберта по умолчанию. При alpha=0 затухание выключено.
    Геометрия и таблицы Ньюэлла вычисляются при первом обращении.
    """

    grid_side: int = 81
    radius_m: float = DEFAULT_RADIUS_M
    thickness_m: float = DEFAULT_THICKNESS_M
    gamma_over_2pi_Hz_T: float = DEFAULT_GAMMA_HZ_PER_T
    alpha: float = DEFAULT_ALPHA

    def __post_init__(self):
        """Проверить геометрию, частотный масштаб и затухание."""
        if not isinstance(self.grid_side, Integral) or self.grid_side < 1:
            raise ValueError("Размер сетки должен быть положительным целым.")
        parameters = (self.radius_m, self.thickness_m, self.gamma_over_2pi_Hz_T)
        if not all(np.isfinite(value) and value > 0 for value in parameters):
            raise ValueError("Радиус, толщина и γ/(2π) должны быть положительными.")
        if not np.isfinite(self.alpha) or self.alpha < 0:
            raise ValueError("Затухание α должно быть конечным и неотрицательным.")

    @cached_property
    def grid(self):
        """Вернуть шаг, центры ячеек и маску диска."""
        return disk_grid(self.grid_side, radius_m=self.radius_m)

    @cached_property
    def cell_count(self):
        """Вернуть число магнитных ячеек внутри диска."""
        return int(self.grid.mask.sum())

    @cached_property
    def _kernels(self):
        """Сохранить коэффициенты Ньюэлла для каждого смещения."""
        return demag_kernel(self.grid_side, self.thickness_m / self.grid.step_m)

    @cached_property
    def dipolar_tensors(self):
        """Вернуть полные матрицы Nxx, Nyy, Nxy, Nzz для малой сетки.

        Строка задаёт ячейку, где считаем поле, столбец — источник.
        На густой сетке solve() использует свёртку по смещениям.
        """
        iy, ix = np.nonzero(self.grid.mask)
        center = self.grid_side - 1
        offsets = (iy[:, None] - iy[None, :] + center, ix[:, None] - ix[None, :] + center)
        tensors = tuple(kernel[offsets] for kernel in self._kernels)
        for tensor in tensors:
            tensor.setflags(write=False)
        return tensors

    @cached_property
    def _fft_kernels(self):
        """Подготовить изображения ядер с дополнением нулями для открытых границ."""
        side = self.grid_side
        size = next_fast_len(2*side - 1, real=True)
        fft_shape = (size, size)
        indices = np.arange(1-side, side) % size
        kernel_grid = np.zeros((4, *fft_shape))
        kernel_grid[:, indices[:, None], indices] = self._kernels
        return fft_shape, rfft2(kernel_grid).real

    @cached_property
    def _fft_static_sum(self):
        """Свернуть Nzz с маской диска для равномерной намагниченности."""
        side = self.grid_side
        mask = self.grid.mask
        fft_shape, kernels_fft = self._fft_kernels
        static = irfft2(kernels_fft[3] * rfft2(mask, s=fft_shape), s=fft_shape)
        return static[:side, :side][mask]

    def static_fields_T(self, *, field_T, magnetization_T, method="fft"):
        """Вернуть μ₀H_d,z и μ₀H₀ в магнитных ячейках в теслах."""
        if not np.isfinite(field_T) or not np.isfinite(magnetization_T) or magnetization_T <= 0:
            raise ValueError("Поле должно быть конечным, а μ₀Mₛ — конечным и положительным.")
        if method == "fft":
            static_sum = self._fft_static_sum
        elif method == "dense":
            static_sum = self.dipolar_tensors[3].sum(axis=1)
        else:
            raise ValueError("Метод должен быть 'fft' или 'dense'.")
        dipolar_T = -magnetization_T * static_sum
        return dipolar_T, field_T + dipolar_T

    def solve(self, *, field_T, magnetization_T, mode_count=4, method="fft", alpha=None):
        """Рассчитать нижние собственные частоты и профили.

        field_T — μ₀H вдоль нормали, magnetization_T — μ₀Mₛ. Оба в теслах.
        Метод fft подходит для густых сеток. Для всего спектра используется dense.
        alpha=None берёт коэффициент из настроек решателя. Задайте alpha=0 для
        расчёта без затухания или положительное alpha для расчёта с затуханием.
        """
        if alpha is None:
            alpha = self.alpha
        elif not np.isfinite(alpha) or alpha < 0:
            raise ValueError("Затухание α должно быть конечным и неотрицательным.")
        if not isinstance(mode_count, Integral) or not 1 <= mode_count <= self.cell_count:
            raise ValueError("Число мод должно быть целым от 1 до числа магнитных ячеек.")
        if method == "fft" and mode_count == self.cell_count:
            method = "dense"
        _, internal_T = self.static_fields_T(field_T=field_T, magnetization_T=magnetization_T, method=method)
        if np.any(internal_T <= 0):
            raise ValueError("Для расчёта требуется положительное внутреннее поле во всех ячейках.")
        if method == "dense":
            return self._solve_dense(internal_T, magnetization_T, mode_count, alpha)
        return self._solve_fft(internal_T, magnetization_T, mode_count, alpha)

    def _solve_dense(self, internal_T, magnetization_T, mode_count, alpha):
        """Построить полную матрицу движения и решить её собственную задачу."""
        nxx, nyy, nxy, _ = self.dipolar_tensors
        n = self.cell_count
        field_blocks_T = np.empty((n, n, 2, 2))
        field_blocks_T[:, :, 0, 0] = magnetization_T * nxx
        field_blocks_T[:, :, 0, 1] = field_blocks_T[:, :, 1, 0] = magnetization_T * nxy
        field_blocks_T[:, :, 1, 1] = magnetization_T * nyy
        cells = np.arange(n)
        field_blocks_T[cells, cells] += internal_T[:, None, None] * np.eye(2)
        return self._dense_modes(field_blocks_T, mode_count, alpha)

    def _dense_modes(self, field_blocks_T, mode_count, alpha):
        """Диагонализировать поперечные блоки восстанавливающего поля."""
        n = len(field_blocks_T)
        rotation = np.array([[0, -1], [1, 0]])
        damped_rotation = (rotation - alpha*np.eye(2)) / (1 + alpha**2)
        gamma = 2*np.pi*self.gamma_over_2pi_Hz_T
        blocks = gamma * (damped_rotation @ field_blocks_T)
        # Из (i, j, a, b) получаем (i, a, j, b). Пары задают строку и столбец L.
        matrix = blocks.transpose(0, 2, 1, 3).reshape(2*n, 2*n)
        values, vectors = eig(matrix)
        modes = np.flatnonzero(values.imag < 0)
        real_parts = abs(values.real) if alpha == 0 else values.real
        expected_count = n if alpha == 0 else mode_count
        if modes.size < expected_count or real_parts.max() >= 1e-10*np.max(np.abs(values)):
            raise RuntimeError("Не получены пары частот устойчивых колебаний.")
        modes = modes[np.argsort(-values[modes].imag)[:mode_count]]
        values, vectors = values[modes], vectors[:, modes]
        actual = matrix @ vectors
        residuals = np.linalg.norm(actual - vectors*values, axis=0) / np.linalg.norm(actual, axis=0)
        if not np.all(residuals < 1e-10):
            raise RuntimeError("Невязка собственной пары слишком велика.")
        return ModeSpectrum(-values.imag / (2*np.pi), n, vectors, values, residuals)

    def _solve_fft(self, internal_T, magnetization_T, mode_count, alpha):
        """Найти нижние частоты через обратный оператор и дипольную свёртку."""
        side, mask, n = self.grid_side, self.grid.mask, self.cell_count
        fft_shape, kernels_fft = self._fft_kernels
        nxx_fft, nyy_fft, nxy_fft = kernels_fft[:3]

        def restoring(vector):
            """Применить блоки поля в теслах к вектору из компонент x и y."""
            magnetization = np.zeros((2, side, side))
            vector = vector.reshape(2, n)
            magnetization[:, mask] = vector
            vx_fft, vy_fft = rfft2(magnetization, s=fft_shape)
            dipole_fft = np.stack((nxx_fft * vx_fft + nxy_fft * vy_fft,
                                  nxy_fft * vx_fft + nyy_fft * vy_fft))
            dipole = irfft2(dipole_fft, s=fft_shape)[:, :side, :side]
            return (vector * internal_T + magnetization_T * dipole[:, mask]).ravel()

        self_demag = self._kernels[0][side - 1, side - 1]
        diagonal = np.tile(internal_T + magnetization_T * self_demag, 2)
        return self._fft_modes(restoring, diagonal, internal_T.min(), mode_count, alpha)

    def _fft_modes(self, restoring, diagonal, scale, mode_count, alpha):
        """Найти нижний спектр по действию оператора и его диагонали."""
        n = diagonal.size//2
        shape = (2*n, 2*n)
        field_operator = LinearOperator(shape, matvec=restoring, dtype=float)
        preconditioner = LinearOperator(shape, matvec=lambda v: v / diagonal, dtype=float)
        def inverse_motion(vector):
            """Применить обратный оператор движения для поиска нижних частот."""
            vx, vy = vector.reshape(2, n)
            # γ L_α⁻¹ = −B⁻¹(J + αI), где B задаёт восстанавливающее поле.
            rhs = scale * (np.r_[vy, -vx] - alpha*vector)
            result, info = cg(field_operator, rhs, M=preconditioner,
                              rtol=3e-11, maxiter=90)
            if info:
                raise RuntimeError(f"Решатель внутреннего уравнения не сошёлся, info={info}")
            return result

        inverse = LinearOperator(shape, matvec=inverse_motion, dtype=float)
        initial = np.random.default_rng(42).standard_normal(2*n)
        values, vectors = eigs(inverse, k=2*mode_count, which="LM", ncv=min(2*n, 8*mode_count),
                               tol=1e-9, v0=initial)
        selected = np.flatnonzero(values.imag > 0)
        if selected.size != mode_count:
            raise RuntimeError("Не найдено нужное число пар собственных значений.")
        # eigs работает с обратным оператором (gamma * scale) L_α⁻¹.
        gamma = 2*np.pi*self.gamma_over_2pi_Hz_T
        eigenvalues = gamma * scale / values[selected]
        order = np.argsort(-eigenvalues.imag)
        eigenvalues, vectors = eigenvalues[order], vectors[:, selected[order]]
        residuals = np.empty(mode_count)
        for mode, (value, vector) in enumerate(zip(eigenvalues, vectors.T, strict=True)):
            actual = restoring(vector.real) + 1j * restoring(vector.imag)
            vx, vy = vector.reshape(2, n)
            expected = -(value / gamma) * (np.r_[-vy, vx] + alpha*vector)
            residuals[mode] = np.linalg.norm(actual - expected) / np.linalg.norm(actual)
        if not np.all(residuals < 1e-8):
            raise RuntimeError("Невязка собственной пары слишком велика.")
        # Возвращаем компоненты каждой ячейки подряд, как для полной матрицы.
        profiles = vectors.reshape(2, n, mode_count).transpose(1, 0, 2).reshape(2*n, mode_count)
        return ModeSpectrum(-eigenvalues.imag / (2*np.pi), n, profiles, eigenvalues, residuals)

    def classify(self, profile):
        """Вернуть индексы (m,n), долю гармоники и её радиальный профиль."""
        return _mode_profile(profile, self.grid.coord_m, self.grid.mask, self.radius_m)


def _mode_profile(profile, coord_m, mask, radius_m):
    """Спроецировать круговую компоненту на угловые гармоники и посчитать узлы."""
    rho = np.linspace(0.01, 0.95, 160)
    phi = 2*np.pi * np.arange(256) / 256
    vx, vy = profile.reshape(-1, 2).T
    grid = np.zeros(mask.shape, dtype=complex)
    grid[mask] = vx - 1j*vy
    r_m = radius_m * rho[:, None]
    points = np.stack((r_m * np.sin(phi), r_m * np.cos(phi)), axis=-1)
    interpolate = RegularGridInterpolator((coord_m, coord_m), grid, bounds_error=False, fill_value=0)
    circular = interpolate(points)
    coefficients = np.fft.fft(circular, axis=1) / phi.size
    orders = np.rint(np.fft.fftfreq(phi.size) * phi.size).astype(int)
    weights = np.trapezoid(np.abs(coefficients)**2 * rho[:, None], rho, axis=0)
    main = np.argmax(weights)
    total = weights.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("На кольцах нет ненулевого профиля выбранной круговой компоненты.")
    share = weights[main] / total

    radial = coefficients[:, main]
    peak = np.argmax(np.abs(radial))
    phase_reference = radial[peak]
    radial = radial / phase_reference
    signs = np.sign(radial.real[np.abs(radial.real) >= 0.02])
    n = np.count_nonzero(signs[1:] != signs[:-1])
    if share < 0.90 or np.max(np.abs(radial.imag)) > 0.05:
        n = None
    return ModeProfile(int(orders[main]), None if n is None else int(n),
                       float(share), rho, radial, int(peak), phase_reference)


def solve_grid_fft(grid_side, mode_count, *, field_T, magnetization_T, alpha=DEFAULT_ALPHA):
    """Рассчитать спектр диска ЖИГ с исходными параметрами геометрии."""
    return DiskSolver(grid_side, alpha=alpha).solve(
        field_T=field_T, magnetization_T=magnetization_T, mode_count=mode_count,
    )


def mode_indices(profile, coord_m, mask, *, radius_m=DEFAULT_RADIUS_M):
    """Вернуть пару (m,n) для профиля, заданного на сетке."""
    label = _mode_profile(profile, coord_m, mask, radius_m)
    return label.m, label.n
