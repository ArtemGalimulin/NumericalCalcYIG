"""Поле равномерно намагниченной прямоугольной подложки и спектр диска."""
from pathlib import Path
import numpy as np
from scipy.constants import mu_0
from scipy.linalg import block_diag
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.interpolate import RegularGridInterpolator
from yig_disk_solver import DiskSolver
from yig_rectangular_modes import parity_blocks, positive

ROOT = Path(__file__).parent
GAMMA = 2.802  # МГц/Э
MAG = 2495.  # μ0 Ms в единицах 10^-4 Тл
P0 = GAMMA*MAG
GEO = {'square':(4.,4.,.5),'photo':(4.,3.2,.5),'cut':(3.2,2.6,.5),
       'long':(4.,2.6,.5),'wide':(5.,5.,.5),'large':(6.,5.,.5),
       'thin':(4.,3.2,.3),'thick':(4.,3.2,.7)}

def prism(x,y,z,geo):
    """Вернуть H/M подложки в точках выше её верхней грани. Все длины в мм."""
    a,b,d=geo
    bx,by,bz=0.,0.,0.
    for depth,sign in ((z,1),(z+d,-1)):
        for i in (-1,1):
            for j in (-1,1):
                X,Y=x+i*a/2,y+j*b/2
                c=sign*i*j/(4*np.pi)
                bx-=c*np.arcsinh(Y/np.hypot(X,depth))
                by-=c*np.arcsinh(X/np.hypot(Y,depth))
                bz+=c*np.arctan(X*Y/(depth*np.sqrt(X*X+Y*Y+depth**2)))
    return np.array([bx,by,bz])

def shape_field(disk,geo):
    """Поле на средней плоскости слоя ЖИГ и коэффициент в центре."""
    _,coord,mask=disk.grid
    iy,ix=np.nonzero(mask)
    z=.00629+500*disk.thickness_m
    b=prism(coord[ix]*1e3,coord[iy]*1e3,z,geo)
    return b,prism(0.,0.,z,geo)[2]

def laplacian(disk):
    """Положительный -∇² в плоскости со свободным краем."""
    m=disk.grid.mask
    ids=np.full(m.shape,-1)
    ids[m]=np.arange(m.sum())
    edges=[]
    for grid in (ids,ids.T):
        i,j=grid[1:],grid[:-1]
        ok=(i>=0)&(j>=0)
        edges.extend([(i[ok],j[ok]),(j[ok],i[ok])])
    i,j=np.concatenate(edges,axis=1)
    n=m.sum()
    return coo_matrix((np.r_[np.ones(len(i)),-np.ones(len(i))],
                       (np.r_[i,i],np.r_[i,j])),shape=(n,n)).tocsr()/disk.grid.step_m**2

def make(side=97,degree=18,d=12.9,names=('base','exchange',*GEO),verify=False):
    """Табулировать спектр в среднем поле и амплитуде неоднородной части."""
    disk=DiskSolver(grid_side=side,thickness_m=d*1e-6,alpha=0)
    blocks=[parity_blocks(disk,p,degree) for p in (0,1)]
    b=np.array([.12,.155,.21,.27,.34,.43,.54,.67,.82,1.,1.24])
    if verify:
        b=np.array([.235,.46,.74])
    for name in names:
        print(side,degree,d,name,flush=True)
        amp=np.arange(0.,.241,.02) if name in GEO else np.array([0.])
        if verify and len(amp)>1:
            amp=np.array([.085,.115,.145])
        freq=[]
        if name in GEO:
            field,center=shape_field(disk,GEO[name])
            shape=field[2]/center-1
        for u,v,A,B in blocks:
            shift=0.
            if name in GEO:
                shift=block_diag(u.T@(shape[:,None]*u),v.T@(shape[:,None]*v))
            if name=='exchange':
                lap=laplacian(disk)
                ex=2*mu_0*3.65e-12/(MAG*1e-4)**2*block_diag(u.T@(lap@u),v.T@(lap@v))
                A,B=A+ex,B+ex
            freq.append([[positive((u,v,A+w*shift,B+w*shift),s)[:16] for s in b] for w in amp])
        values=np.concatenate(freq,axis=2)
        order=values[0,3].argsort()
        path=ROOT/'tables'/f'{name}_{side}_{degree}_{d}{"_test" if verify else ""}.npz'
        np.savez(path,f=values[:,:,order]-b[None,:,None],b=b,amp=amp,order=order)

class Spectrum:
    """Частоты в МГц по интерполяции рассчитанного дипольного вклада."""
    def __init__(self,name='base',side=97,degree=18,d=12.9):
        """Сохранить номера по чётности, чтобы не спутать пересекающиеся уровни."""
        t=np.load(ROOT/'tables'/f'{name}_{side}_{degree}_{d}.npz')
        ids=np.load(ROOT/'tables'/f'base_{side}_{degree}_{d}.npz')['order']
        self.ids=ids
        f=t['f'][:,:,np.argsort(t['order'])[ids]]
        self.flat=len(t['amp'])==1
        grid=(t['b'],) if self.flat else (t['amp'],t['b'])
        self.interp=RegularGridInterpolator(grid,f[0] if self.flat else f,method='cubic',solver=spsolve)

    def __call__(self,P,U,G=0.):
        """P = магнитный масштаб, U = однородное поле плюс центр ГГГ, G = центр ГГГ, МГц."""
        P,U,G=np.broadcast_arrays(P,U,G)
        b=U/P-1.
        args=(b,) if self.flat else (G/P,b)
        return U[...,None]-P[...,None]+P[...,None]*self.interp(np.stack(args,axis=-1)).reshape(b.shape+(-1,))

if __name__=='__main__':
    for n,d in ((97,18),(129,26)):
        make(n,d,names=['base','exchange','photo','large','long','wide'])
