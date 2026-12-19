"""Оценка эффективного затухания по первой линии холодного спектра."""
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import ndtri
from scipy.stats import rankdata

from inputs import H, F, ROOT, save
from yig_doublets import _fit
from yig_measurements import (COLD_TEST, COLD_TRAIN, DATA_DIR, ARCHIVE_PARTS,
                              extract_rar, field_index, load_run)
from yig_disk_solver import poles
from geom_catalog import Catalog, LO, HI, assemble, design


def cold_spectra():
    """Взять комплексные S21 обеих записей на 30 полях основной инверсии."""
    with TemporaryDirectory() as folder:
        archive = Path(folder)/'data.rar'
        with archive.open('wb') as out:
            for part in ARCHIVE_PARTS:
                with (DATA_DIR/part).open('rb') as src:
                    copyfileobj(src, out)
        extract_rar(archive, folder)
        for tag, name in [('A', COLD_TRAIN), ('B', COLD_TEST)]:
            run = load_run(Path(folder)/name)
            for h, center in zip(H, F):
                i = field_index(run, h)
                yield tag, h, center, run['frequency'][i], run['s21'][i]


def fit_line(f, s, center, window=13, degree=1):
    """Убрать кабельную фазу и найти полуширину одного комплексного резонанса."""
    df = f - center
    flank = (abs(df[1:]) > 22) & (abs(df[1:]) < 90)
    slope = np.median((np.angle(s[1:]*s[:-1].conj())/np.diff(f))[flank])
    use = abs(df) <= window
    x = f[use]
    y = s[use]*np.exp(-1j*slope*df[use])
    y /= np.median(abs(y))
    fit = _fit(x, y, center, window, np.ones(len(x), bool),
               [np.array([[0.], [3.]])], (-1, 1), degree)
    if not fit.interior or not (x[0] < center < x[-1]):
        raise ValueError(f'Ненадёжное определение ширины при {center:g} МГц')
    return fit, x, y


def measure():
    """Повторить измерение в нескольких окнах, не используя расчётные ширины."""
    rows, examples = [], []
    for tag, h, center, f, s in cold_spectra():
        for window, degree in [(13, 1), (9, 1), (17, 1), (13, 2)]:
            fit, x, y = fit_line(f, s, center, window, degree)
            fc, width = fit.poles[:, 0]
            rows.append(dict(run=tag, H=h, window=window, degree=degree,
                             f_MHz=center+fc, halfwidth_MHz=width,
                             residual=np.sqrt(np.mean(abs(fit.predict(x)-y)**2))))
            if tag == 'A' and h in (3500, 4000, 4850) and (window, degree) == (13, 1):
                examples.append((h, x-center, y, fit.predict(x)))
    save('alpha_widths.csv', rows)
    return rows, examples


def check_disk(samples=16):
    """Проверить приближение w = αf на матрицах с ГГГ по всему диапазону полей."""
    cat = Catalog(321)
    rng = np.random.default_rng(814)
    with np.load(ROOT/'arrays/rj_geom_0.8.npz') as data:
        i, j = np.divmod(rng.choice(data['node'].ravel(), samples), len(data['axis']))
        points, scales = data['q'][i], data['axis'][j]
    out = []
    for q, p in zip(points, scales):
        nodes = np.linspace(0, 1, 8)
        x = np.column_stack((np.tile(q, (len(nodes), 1)), nodes))
        correction = design(x, cat.terms)[0] @ cat.coef @ cat.modes
        matrices = assemble(LO+(HI-LO)*q[:8], .54*q[8],
                            .15*(.97/.15)**nodes, correction, cat.K, cat.r)
        for alpha in (.0002, .0006, .002):
            z = p*np.array([poles(k, 1, alpha)[0] for k in matrices])
            assert z.real[0] < F.min() and F.max() < z.real[-1]
            out.append(CubicSpline(z.real, -z.imag/(alpha*z.real))(F))
    return np.array(out)


def sample(fields, f, w, seed=47, correlated=True, intercept=True, steps=30000, burn=5000,
           max_length=500., alpha_max=2.):
    """Четыре цепи Метрополиса. В столбцах 1000α, w₀, разброс и длина корреляции."""
    rng = np.random.default_rng(seed)
    x = f/1000  # Частота в ГГц, ширина в МГц.
    gap = np.diff(fields)
    if len(fields) != len(f) or np.any(gap <= 0):
        raise ValueError("Для каждой частоты нужно поле в порядке возрастания.")
    center = x.mean()
    scale = np.std(w - np.polyval(np.polyfit(x, w, 1), x), ddof=2)
    if not intercept:
        scale = np.std(w - x*(x@w)/(x@x))
    # Сдвиг вдоль прямой почти одинакового прогноза при средней частоте.
    noise = rng.normal(size=(steps+burn, 4, 4))
    noise[:, :, 0] *= scale/np.linalg.norm(x-center if intercept else x)
    noise[:, :, 1] *= scale/np.sqrt(len(x))
    noise[:, :, 1] -= center*noise[:, :, 0]
    noise[:, :, 2] *= scale/np.sqrt(2*len(x))
    noise[:, :, 3] *= 65.
    # Более длинные ходы вдоль связи между разбросом и корреляцией.
    if correlated:
        noise[:, :, 2] += .00055*noise[:, :, 3]
        noise[:, :, :2] *= 1.6
    if not intercept:
        noise[:, :, 1] = 0
    if not correlated:
        noise[:, :, 3] = 0

    def logp(state):
        """Логарифм плотности через условные ошибки на соседних полях."""
        a, b, sd, length = state.T
        e = w - a[:, None]*x - b[:, None]
        rho = np.exp(-gap/np.maximum(length[:, None], 1e-8))
        var = 1-rho**2
        ss = e[:, 0]**2 + (((e[:, 1:]-rho*e[:, :-1])**2)/var).sum(1)
        return -len(x)*np.log(sd) - .5*np.log(var).sum(1) - .5*ss/sd**2

    hi = np.array([alpha_max, 3., 2., max_length])
    state = np.array([[.15, 1.6, .45, 70], [.4, .8, .25, 150],
                      [.8, .1, .2, 20], [1.35, .3, .7, 300]])
    if not intercept:
        state[:, 1] = 0
    if not correlated:
        state[:, 3] = 0
    score = logp(state)
    chain = np.empty((steps, 4, 4))
    logu = np.log(rng.random((steps+burn, 4)))
    for i, delta in enumerate(noise):
        trial = state + delta
        valid = ((trial >= 0) & (trial <= hi)).all(axis=1) & (trial[:, 2] > 0)
        new = logp(np.where(valid[:, None], trial, state))
        accept = valid & (logu[i] < new-score)
        state[accept] = trial[accept]
        score[accept] = new[accept]
        if i >= burn:
            chain[i-burn] = state
    return chain.transpose(1, 0, 2)


def diagnostics(values):
    """Ранговая split R-hat и ошибка среднего по блокам из 500 шагов."""
    def ratio(a):
        z = ndtri((rankdata(a)-.375)/(a.size+.25)).reshape(2*len(a), -1)
        return np.sqrt(1-1/z.shape[1]+z.mean(1).var(ddof=1)/z.var(1, ddof=1).mean())
    batches = values.reshape(-1, 500).mean(1)
    return (max(ratio(values), ratio(abs(values-np.median(values)))),
            batches.std(ddof=1)/np.sqrt(len(batches)))


def infer(rows):
    """Оценить основную модель и повторить её с изменёнными предположениями."""
    cases = [('Основной', 'A', 13, 1, {}),
             ('Повтор B', 'B', 13, 1, {}),
             ('Окно ±9 МГц', 'A', 9, 1, {}),
             ('Окно ±17 МГц', 'A', 17, 1, {}),
             ('Квадратичный фон', 'A', 13, 2, {}),
             ('Независимые ошибки', 'A', 13, 1, dict(correlated=False)),
             ('Без постоянной ширины', 'A', 13, 1, dict(intercept=False)),
             ('3350–4100 Э', 'A', 13, 1, {}),
             ('4350–5000 Э', 'A', 13, 1, {}),
             ('Более широкие приоры', 'A', 13, 1, dict(max_length=1000., alpha_max=4.))]
    summary = []
    for i, (name, tag, window, degree, options) in enumerate(cases):
        selected = [r for r in rows if (r['run'],r['window'],r['degree']) == (tag,window,degree)]
        if i in (7, 8):
            selected = [r for r in selected if (r['H'] <= 4100) == (i == 7)]
        f, w = np.array([(r['f_MHz'], r['halfwidth_MHz']) for r in selected]).T
        fields = np.array([r["H"] for r in selected])
        draws = sample(fields, f, w, seed=47+i, steps=150000 if i == 0 else 30000, **options)
        if i == 0:
            main = draws
        low, med, high = np.quantile(draws[:, :, 0], [.025, .5, .975])
        rh, mc = diagnostics(draws[:, :, 0])
        summary.append(dict(case=name, fields=len(f), alpha_x1000=med, low=low, high=high,
                            w0_MHz=np.median(draws[:, :, 1]), rhat=rh, mcse=mc))
    save('alpha_checks.csv', summary)
    return main, summary


def grid_check(fields, f, w, order=80):
    """Интегрировать w₀ аналитически, σ и L квадратурой Гаусса, не используя цепи."""
    from scipy.special import ndtr, logsumexp
    # Для фиксированных α, L и σ правдоподобие по w₀ — усечённый гауссиан.
    a = np.linspace(0, 2, 1001)
    nodes, weights = np.polynomial.legendre.leggauss(order)
    sd = (nodes+1)[:, None]
    residual = w[:, None] - np.outer(f/1000, a)
    parts = []
    for length, mass in zip(250*(nodes+1), weights):
        corr = np.exp(-abs(fields[:, None]-fields)/length)
        chol = np.linalg.cholesky(corr)
        u = np.linalg.solve(chol, np.ones(len(w)))
        v = np.linalg.solve(chol, residual)
        mean = (u @ v)/(u @ u)
        scale = sd/np.linalg.norm(u)
        ss = ((v-u[:, None]*mean)**2).sum(0)
        norm = ndtr(mean/scale)-ndtr((mean-3)/scale)
        with np.errstate(divide='ignore'):
            log_density = (np.log(weights[:, None]*mass) - np.log(np.diag(chol)).sum()
                           - len(w)*np.log(sd) - ss/(2*sd**2) + np.log(scale*norm))
        parts.append(logsumexp(log_density, axis=0))
    log_mass = logsumexp(parts, axis=0)
    density = np.exp(log_mass-log_mass.max())
    density /= np.trapezoid(density, a)
    cdf = np.r_[0., np.cumsum(np.diff(a)*(density[:-1]+density[1:])/2)]
    return a, density, np.interp([.025,.5,.975], cdf, a)
