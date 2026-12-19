"""Дипольно-обменные моды насыщенного диска на нескольких слоях."""

from dataclasses import dataclass
from functools import cached_property
from itertools import product
from numbers import Integral

import numpy as np
from scipy.constants import mu_0
from scipy.fft import dct, irfftn, next_fast_len, rfftn
from scipy.linalg import cholesky, eigh, solve_triangular
from scipy.sparse import coo_matrix

from yig_disk_solver import DiskSolver, ModeSpectrum, _diagonal_primitive, _offdiagonal_primitive


def volume_kernel(side, layers, dz_over_step):
    """Тензор Ньюэлла для смещений z, y, x. Оси компонент xx, yy, xy, zz, xz, yz."""
    u = np.arange(1-side,side,dtype=np.longdouble)
    x,y = u[None,:], u[:,None]
    d = np.longdouble(dz_over_step)
    result = np.empty((6,2*layers-1,len(u),len(u)))
    weights = ((-1,1),(0,-2),(1,1))
    for j,k in enumerate(range(1-layers,layers)):
        terms = np.zeros((6,len(u),len(u)),dtype=np.longdouble)
        for (i,wi),(l,wl),(m,wm) in product(weights,repeat=3):
            xx, yy, zz = x+i,y+l,(k+m)*d
            terms += wi*wl*wm*np.stack((
                _diagonal_primitive(xx,yy,zz), _diagonal_primitive(yy,xx,zz),
                _offdiagonal_primitive(xx,yy,zz), _diagonal_primitive(zz,xx,yy),
                _offdiagonal_primitive(xx,zz,yy), _offdiagonal_primitive(yy,zz,xx),
            ))
        result[:,j] = -terms/(4*np.pi*d)
    return result


@dataclass(frozen=True)
class LayeredDiskSolver(DiskSolver):
    """Ячейки z,y,x, свободная граница обмена и равновесие вдоль нормали."""

    layers: int = 3
    exchange_J_m: float = 3.65e-12

    def __post_init__(self):
        """Проверить геометрию, затухание, число слоёв и константу обмена."""
        super().__post_init__()
        if not isinstance(self.layers,Integral) or self.layers<1:
            raise ValueError("Число слоёв должно быть положительным целым.")
        if not np.isfinite(self.exchange_J_m) or self.exchange_J_m<0:
            raise ValueError("Константа обмена должна быть конечной и неотрицательной.")

    @cached_property
    def dz_m(self):
        """Толщина одной ячейки в метрах."""
        return self.thickness_m/self.layers

    @cached_property
    def z_m(self):
        """Координаты центров слоёв относительно середины диска."""
        return (np.arange(self.layers)+.5)*self.dz_m-self.thickness_m/2

    @cached_property
    def mask_3d(self):
        """Маска ячеек диска в порядке z,y,x."""
        return np.broadcast_to(self.grid.mask,(self.layers,*self.grid.mask.shape))

    @cached_property
    def cell_count(self):
        """Количество магнитных ячеек во всех слоях."""
        return int(self.mask_3d.sum())

    @cached_property
    def _kernels(self):
        """Таблицы дипольного взаимодействия во всех направлениях."""
        return volume_kernel(self.grid_side,self.layers,self.dz_m/self.grid.step_m)

    @cached_property
    def dipolar_tensors(self):
        """Матрицы Ньюэлла для плотного решения на малой сетке."""
        shape = self.mask_3d.shape
        idx = np.array(np.nonzero(self.mask_3d))
        offsets = tuple(idx[:, :,None]-idx[:,None,:]+(np.array(shape)-1)[:,None,None])
        return tuple(kernel[offsets] for kernel in self._kernels[:4])

    @cached_property
    def _fft_kernels(self):
        """Подготовить открытые границы с помощью нулевого дополнения по трём осям."""
        size = self.mask_3d.shape
        shape = tuple(next_fast_len(2*n-1,real=True) for n in size)
        z,y,x = (np.arange(1-n,n)%k for n,k in zip(size,shape,strict=True))
        grid = np.zeros((6,*shape))
        grid[:,z[:,None,None],y[None,:,None],x[None,None,:]] = self._kernels
        return shape,rfftn(grid,axes=(-3,-2,-1)).real

    def _cells(self, transform):
        """Обрезать нулевое дополнение и вернуть значения в магнитных ячейках."""
        shape,_ = self._fft_kernels
        spatial = irfftn(transform,s=shape,axes=(-3,-2,-1))
        side = self.grid_side
        return spatial[...,:self.layers,:side,:side][...,self.mask_3d]

    @cached_property
    def static_demag(self):
        """Суммы Nxz, Nyz, Nzz для однородной намагниченности вдоль z."""
        shape,kernels = self._fft_kernels
        return self._cells(kernels[[4,5,3]]*rfftn(self.mask_3d,s=shape))

    @property
    def _fft_static_sum(self):
        """Вклад вдоль нормали для унаследованного расчёта статического поля."""
        return self.static_demag[2]

    @cached_property
    def exchange_laplacian(self):
        """Положительный -∇² с потоком только между магнитными соседями."""
        ids = np.full(self.mask_3d.shape,-1,dtype=int)
        ids[self.mask_3d] = np.arange(self.cell_count)
        rows,cols,data = [],[],[]
        for axis,step in enumerate((self.dz_m,self.grid.step_m,self.grid.step_m)):
            lines = np.moveaxis(ids,axis,0)
            a,b = lines[:-1],lines[1:]
            good = (a>=0)&(b>=0)
            i,j = a[good],b[good]
            rows.extend((i,j,i,j))
            cols.extend((i,j,j,i))
            data.extend((np.full(i.size,1/step**2),np.full(i.size,1/step**2),
                         np.full(i.size,-1/step**2),np.full(i.size,-1/step**2)))
        return coo_matrix((np.concatenate(data),(np.concatenate(rows),np.concatenate(cols))),
                          shape=(self.cell_count,self.cell_count)).tocsr()

    def _dense_blocks(self, internal_T, magnetization_T):
        """Собрать поперечные блоки восстанавливающего поля в теслах."""
        nxx,nyy,nxy,_ = self.dipolar_tensors
        diagonal = (2*mu_0*self.exchange_J_m/magnetization_T)*self.exchange_laplacian.toarray()
        diagonal[np.diag_indices_from(diagonal)] += internal_T
        return np.stack((magnetization_T*nxx+diagonal,magnetization_T*nxy,
                         magnetization_T*nxy,magnetization_T*nyy+diagonal),
                        axis=-1).reshape(self.cell_count,self.cell_count,2,2)

    def _solve_dense(self, internal_T, magnetization_T, mode_count, alpha):
        """Найти нижние частоты через плотную матрицу."""
        return self._dense_modes(self._dense_blocks(internal_T,magnetization_T),mode_count,alpha)

    def solve_window(self, *, field_T, magnetization_T, bounds_MHz):
        """Решить консервативную задачу в частотном окне на небольшой 3D-сетке."""
        _,internal = self.static_fields_T(field_T=field_T,magnetization_T=magnetization_T)
        if self.alpha:
            raise ValueError("Поиск по интервалу частот реализован для alpha=0.")
        if self.cell_count>3000:
            raise ValueError("Поиск по интервалу требует плотной матрицы. Уменьшите сетку.")
        n = self.cell_count
        b = self._dense_blocks(internal,magnetization_T).transpose(0,2,1,3).reshape(2*n,2*n)
        lower = cholesky(b,lower=True)
        # B=LL^T. Оператор iL^T J L эрмитов, его положительные числа дают f/g.
        rotated = lower.copy()
        rotated[::2],rotated[1::2] = -lower[1::2],lower[::2]
        symmetric = lower.T@rotated
        g = self.gamma_over_2pi_Hz_T/1e6
        numbers,v = eigh(1j*symmetric,subset_by_value=tuple(np.asarray(bounds_MHz)/g),driver="evr")
        profiles = solve_triangular(lower.T,v,lower=False)
        profiles /= np.linalg.norm(profiles,axis=0)
        actual = b@profiles
        expected = np.empty_like(profiles)
        expected[::2],expected[1::2] = -1j*profiles[1::2]*numbers,1j*profiles[::2]*numbers
        error = np.linalg.norm(actual-expected,axis=0)/np.linalg.norm(actual,axis=0)
        if np.any(error>1e-8):
            raise RuntimeError("Невязка собственной пары слишком велика.")
        return ModeSpectrum(numbers*g*1e6,n,profiles,-2j*np.pi*numbers*g*1e6,error)

    def _solve_fft(self, internal_T, magnetization_T, mode_count, alpha):
        """Найти нижние частоты, применяя БПФ и разреженный обмен."""
        shape,kernels = self._fft_kernels
        nxx,nyy,nxy = kernels[:3]
        exchange = (2*mu_0*self.exchange_J_m/magnetization_T)*self.exchange_laplacian

        def restoring(vector):
            """Применить динамический дипольный тензор и обмен к двум компонентам."""
            v = vector.reshape(2,self.cell_count)
            grid = np.zeros((2,*self.mask_3d.shape))
            grid[:,self.mask_3d] = v
            fx,fy = rfftn(grid,s=shape,axes=(-3,-2,-1))
            dipole = self._cells(np.stack((nxx*fx+nxy*fy,nxy*fx+nyy*fy)))
            return (v*internal_T+magnetization_T*dipole+(exchange@v.T).T).ravel()

        self_demag = self._kernels[0,self.layers-1,self.grid_side-1,self.grid_side-1]
        diagonal = np.tile(internal_T+magnetization_T*self_demag+exchange.diagonal(),2)
        return self._fft_modes(restoring,diagonal,internal_T.min(),mode_count,alpha)

    def thickness_weights(self, profile):
        """Доли нормы в дискретных косинусных гармониках p=0,1,… вдоль z."""
        layers = np.asarray(profile).reshape(self.layers,-1,2)
        coeff = dct(layers,type=2,axis=0,norm="ortho")
        power = np.sum(abs(coeff)**2,axis=(1,2))
        return power/power.sum()

    def classify(self, profile, order=0):
        """Классифицировать проекцию профиля на выбранную гармонику по толщине."""
        layers = np.asarray(profile).reshape(self.layers,-1,2)
        projection = dct(layers,type=2,axis=0,norm="ortho")[order]
        return super().classify(projection.ravel())

    def coupling(self, profile, attenuation_length_m=np.inf):
        """Прокси связи по z с однородным или односторонним полем возбуждения."""
        layer_vectors = np.asarray(profile).reshape(self.layers,-1,2)
        weights = np.exp(-(self.z_m-self.z_m.min())/attenuation_length_m)
        weights /= np.linalg.norm(weights)
        return np.sum(abs(weights@layer_vectors.reshape(self.layers,-1))**2)/np.sum(abs(layer_vectors)**2)
