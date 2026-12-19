"""Спектр прямоугольных ячеек Ньюэлла. Разделение чётностей и сжатие матрицы."""

from dataclasses import dataclass
import numpy as np
from scipy.fft import rfft2, irfft2
from scipy.linalg import block_diag, svd, cholesky, eigh, solve_triangular
from scipy.interpolate import PchipInterpolator
from yig_disk_solver import DEFAULT_ALPHA, DiskSolver, poles


def parity_basis(disk, px, py, degree):
    """Ортонормировать низкие декартовы гармоники одной чётности внутри маски."""
    iy, ix = np.nonzero(disk.grid.mask)
    center = disk.grid_side//2
    x, y = ix-center, iy-center
    quarter = (x >= px) & (y >= py)
    weight = np.sqrt((1+(x[quarter]!=0).astype(int))*(1+(y[quarter]!=0).astype(int)))
    if degree is None:
        basis = np.eye(len(weight))
    else:
        p = np.arange(px, degree+1, 2)
        q = np.arange(py, degree+1, 2)
        a,b = np.nonzero(p[:,None]**2+q**2 <= degree**2)
        tx = np.cos(np.pi*(ix[quarter,None]+.5)*p[a]/disk.grid_side)
        ty = np.cos(np.pi*(iy[quarter,None]+.5)*q[b]/disk.grid_side)
        u,s,_ = svd((weight[:,None]*tx)*ty, full_matrices=False, check_finite=False)
        basis = u[:, s > s[0]*1.e-9]
    lookup = np.zeros_like(disk.grid.mask, dtype=int)
    lookup[iy[quarter], ix[quarter]] = np.arange(len(weight))
    index = lookup[abs(y)+center, abs(x)+center]
    signs = np.sign(x)**px * np.sign(y)**py
    return basis[index]*(signs / weight[index])[:,None]


def field_parts(disk, u, v, chunk=24):
    """Спроецировать на u поля Nxx, Nyy и на v перекрёстное поле Nxy."""
    n = disk.grid_side
    shape, kernels = disk._fft_kernels
    static = u.T @ ((1-disk._fft_static_sum)[:,None]*u)
    result = [static.copy(),static.copy(),np.zeros((v.shape[1],u.shape[1]))]
    for begin in range(0,u.shape[1],chunk):
        part = slice(begin,begin+chunk)
        grid = np.zeros((u[:,part].shape[1],n,n))
        grid[:,disk.grid.mask] = u[:,part].T
        power = rfft2(grid,s=shape)
        for j,test in enumerate((u,u,v)):
            field = irfft2(power*kernels[j],s=shape)[:,:n,:n][:,disk.grid.mask]
            result[j][:,part] += test.T @ field.T
    return result


def parity_blocks(disk, parity, degree):
    """В A компоненту x задаём через u, y через v. В JA оси меняются местами."""
    u = parity_basis(disk,parity,0,degree)
    v = parity_basis(disk,1-parity,1,degree)
    xx, yy, xy = field_parts(disk,u,v)
    xx2, yy2, _ = field_parts(disk,v,u)
    a = np.block([[xx,xy.T],[xy,yy2]])
    b = np.block([[yy,-xy.T],[-xy,xx2]])
    return u,v,a,b


def positive(blocks, bias, profiles=0, alpha=DEFAULT_ALPHA):
    """Найти положительные частоты и поляризацию, сохраняя обе компоненты при затухании."""
    u,v,a,b = blocks
    A, B = a.copy(),b.copy()
    A.flat[::len(A)+1] += bias
    B.flat[::len(B)+1] += bias
    if alpha != 0:
        # Вторая группа базисных векторов получена поворотом первой на 90°.
        k = block_diag(A, B)
        if not profiles:
            return poles(k, len(A), alpha).real
        z, vectors = poles(k, len(A), alpha, vectors=True)
        x, y = np.split(vectors[:, :profiles], 2)
        r = u.shape[1]
        out = np.stack((u@x[:r] - v@y[r:], v@x[r:] + u@y[:r]), axis=1)
        return z.real, out.reshape(-1, profiles)
    lower = cholesky(A, lower=True, check_finite=False)
    sym = lower.T @ (B @ lower)
    values = eigh(sym, eigvals_only=True, check_finite=False)
    if values[0] <= 0:
        raise ValueError('Нарушена устойчивость.')
    if not profiles:
        return np.sqrt(values)
    w, y = eigh(sym,subset_by_index=(0,profiles-1),check_finite=False)
    x = solve_triangular(lower.T,y,check_finite=False)
    quadrature = (A @ x)/np.sqrt(w)
    r = u.shape[1]
    out = np.empty((len(u),2,profiles),complex)
    out[:,0] = u@x[:r]-1j*(v@quadrature[r:])
    out[:,1] = v@x[r:]+1j*(u@quadrature[:r])
    return np.sqrt(values),out.reshape(-1,profiles)


@dataclass
class RectTable:
    """Частоты по двум секторам чётности и метки профилей в опорном узле."""
    bias: np.ndarray
    frequency: np.ndarray
    labels: np.ndarray
    shares: np.ndarray
    parity: np.ndarray
    alpha: float = 0.0  # Старые таблицы без этого поля рассчитаны при α = 0.

    def save(self,path):
        """Сохранить только массивы, без Python-объектов."""
        np.savez_compressed(path, **vars(self))

    @classmethod
    def load(cls,path):
        """Загрузить сохранённые результаты прямой задачи."""
        with np.load(path,allow_pickle=False) as data:
            return cls(**dict(data))

    def offsets(self,first,P,count=None):
        """Исключить однородное поле по условию первой линии и вернуть отстройки."""
        p = np.atleast_1d(P)[:,None]
        f = self.frequency[:, :count]
        curve = PchipInterpolator(f[:,0],f-f[:,:1],axis=0,extrapolate=False)
        out = p[:,:,None]*curve(np.atleast_1d(first)/p)
        if not np.isfinite(out).all():
            raise ValueError('Нужно расширить ось внутреннего поля.')
        return out[:,:,1:]


def build_table(side=129,degree=42,knots=14,identify=32,alpha=DEFAULT_ALPHA):
    """Получить частоты для всех уровней. Без degree решается полная система."""
    if side%2!=1:
        raise ValueError('Симметричная сетка требует нечётный размер.')
    disk = DiskSolver(grid_side=side,alpha=alpha)
    bias = np.unique(np.r_[np.geomspace(.12,3.3,knots),.28])
    frequencies, labels, shares, sectors = [], [], [], []
    for parity in (0,1):
        blocks = parity_blocks(disk,parity,degree)
        rows = []
        for b in bias:
            if b==.28:
                row, vectors = positive(blocks,b,identify,alpha)
                indices = [disk.classify(v) for v in vectors.T]
                labels.extend([(s.m, -1 if s.n is None else s.n) for s in indices])
                shares.extend([s.share for s in indices])
                labels.extend([(0,-1)]*(len(row)-identify))
                shares.extend([0.]*(len(row)-identify))
                sectors.extend([parity]*len(row))
            else:
                row = positive(blocks,b,alpha=alpha)
            rows.append(row)
        frequencies.append(np.array(rows))
        del blocks
    freq = np.column_stack(frequencies)
    order = freq[list(bias).index(.28)].argsort()
    return RectTable(bias,freq[:,order],np.asarray(labels)[order],
                     np.asarray(shares)[order],np.asarray(sectors)[order],alpha=alpha)


def direct_controls(side,magnetizations,number=24,alpha=DEFAULT_ALPHA):
    """Решить полную задачу DiskSolver при H=350 мТл в контрольных точках."""
    disk = DiskSolver(grid_side=side,gamma_over_2pi_Hz_T=24.e9,alpha=alpha)
    frequencies,labels = [],[]
    for M in magnetizations:
        spec = disk.solve(field_T=.35,magnetization_T=M/1000.,mode_count=number)
        frequencies.append(spec.frequencies_MHz)
        labels.append([(p.m,-1 if p.n is None else p.n)
                       for p in map(disk.classify,spec.profiles.T)])
    return dict(alpha=alpha,M=np.array(magnetizations),frequencies=np.array(frequencies),labels=np.array(labels))


def control_errors(table,controls):
    """Сопоставить две реализации расчёта по меткам там, где они однозначны."""
    if float(table.alpha) != float(controls.get("alpha", 0.0)):
        raise ValueError("Таблица и контрольные частоты рассчитаны с разным α.")
    results = []
    for M,freq,z in zip(controls['M'],controls['frequencies'],controls['labels']):
        delta = table.offsets([freq[0]],24.*M)[0,0]
        errors = []
        for f,label in zip(freq[1:],z[1:]):
            match = np.where(np.all(table.labels[1:]==label,axis=1))[0]
            if label[1]>=0 and len(match)==1:
                errors.append(delta[match[0]]-(f-freq[0]))
        results.append((M,len(errors),max(abs(np.asarray(errors)))))
    return results
