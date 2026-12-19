"""Переменная геометрия. Вклад подложки в матрицу на вспомогательной сетке."""
import sys,time
import numpy as np
from inputs import ROOT,H,F,save
from disk_ggg import local_axes
from disk_ggg import DEFAULT_ALPHA,DiskSolver,prism
from disk_ggg import basis,frequencies
from disk_ggg import magnetic,stiffness
from scipy.interpolate import RegularGridInterpolator
from scipy.linalg import block_diag
from scipy.stats import qmc

# R в мм, d и буфер в мкм, D в мм, стороны и смещения ГГГ в единицах R.
NAMES=['R','d','buffer','Lx_R','Ly_R','D','dx_R','dy_R']
REF=np.array([1.,12.9,6.29,3.1088,2.681,.5,.03281,.10824])
LO=np.array([.98,12.,5.9,3.02,2.58,.3,-.009,.061])
HI=np.array([1.02,13.2,6.5,3.20,2.78,.7,.076,.154])
def disk(n,d):
    return DiskSolver(grid_side=n,thickness_m=d*1e-6)

def prepare(n,r=40):
    """Фиксированный ортонормированный базис. Интерполяция тензоров ЖИГ по d/R."""
    x,y,v,w=basis(n,32,r)[:4]
    W=np.ascontiguousarray(v+w)
    values=[]
    for d in [11.7,12.65,13.6]:
        obj=disk(n,d)
        field=np.zeros((3,len(x)))
        field[2]=1.
        E=np.broadcast_to(np.eye(3)[:,:2,None],(3,2,len(x)))
        k=stiffness(W,W,E,1-obj._fft_static_sum,lambda v:magnetic(obj,v),1.)
        values.append(k)
        print(n,d,flush=True)
    np.savez(ROOT/f'arrays/geom_basis_{n}.npz',W=W,K=values)

def solve(obj,W,g,u,b):
    """u=Hодн/Ms, b=MГГГ/Ms. Выход — матрица энергии и поле ГГГ в центре."""
    R,d,t,a,h,D,dx,dy=g
    z=(t+d/2)/1000/R
    dim=a,h,D/R
    iy,ix=np.nonzero(obj.grid.mask)
    coord=obj.grid.coord_m*1000
    field=prism(coord[ix]+dx,coord[iy]+dy,z,dim)*b
    center=prism(dx,dy,z,dim)[2]*b
    field[2]+=u
    op=lambda v:magnetic(obj,v)
    _,stat,E=local_axes(field,op)
    return stiffness(W,W,E,stat,op,1.),center

class Reduced:
    def __init__(self,n,coarse=33,r=36):
        f=np.load(ROOT/f'arrays/geom_basis_{n}.npz')
        m=f['W'].shape[1]//2
        k=(np.arange(4)[:,None]*m+np.arange(r)).ravel()
        self.W=f['W'][:,k[:2*r]]
        self.K=f['K'][:,k][:,:,k]
        self.n=n
        self.coarse=coarse
        if n!=coarse:
            src=disk(n,12.9).grid
            dest=disk(coarse,12.9).grid
            grid=np.zeros((n,n,2*r))
            grid[src.mask]=self.W
            xy=dest.coord_m
            iy,ix=np.nonzero(dest.mask)
            W=RegularGridInterpolator((src.coord_m,)*2,grid)((xy[iy],xy[ix]))*n/coarse
            self.low=np.ascontiguousarray(W)
            self.gram=block_diag(W.T@W,W.T@W)

    def geometry(self,g):
        t=g[1]/g[0]
        u=(t-12.65)/.95
        self.base=self.K[1]+u*.5*(self.K[2]-self.K[0]+u*(self.K[0]+self.K[2]-2*self.K[1]))
        self.g=g
        self.obj=disk(self.coarse,t)
        if self.coarse!=self.n:
            E=np.broadcast_to(np.eye(3)[:,:2,None],(3,2,len(self.low)))
            self.bare=stiffness(self.low,self.low,E,1-self.obj._fft_static_sum,lambda v:magnetic(self.obj,v),1.)

    def matrix(self,u,c):
        if self.coarse==self.n:return solve(self.obj,self.W,self.g,u,c*u)[0]
        k,center=solve(self.obj,self.low,self.g,u,c*u)
        a=self.base+(k-self.bare)-(u+center-1)*self.gram
        a.flat[::len(a)+1]+=u+center-1
        return a

if __name__=='__main__':prepare(int(sys.argv[1]))

def field_scale(g):
    """Отношение поля в центре к намагниченности подложки."""
    R,d,t,a,h,D,dx,dy=g
    return prism(dx,dy,(t+d/2)/1000/R,(a,h,D/R))[2]

def sample(n,seed=751,power=10,coarse=25,r=36):
    """Табулируем только изменение матрицы при добавлении подложки, без экспериментальных частот."""
    model=Reduced(n,coarse,r)
    q=qmc.Sobol(10,scramble=True,seed=seed).random_base2(power)
    ids=np.triu_indices(4*r)
    out=[]
    start=time.time()
    for i,point in enumerate(q):
        g=LO+(HI-LO)*point[:8]
        c=.54*point[8]
        v=.15*(.97/.15)**point[9]
        u=(1+v)/(1+c*field_scale(g))
        model.geometry(g)
        k=model.matrix(u,c)-model.base
        k.flat[::len(k)+1]-=v
        out.append(k[ids]/(c*u))
        if (i+1)%128==0:
            print(n,i+1,round(time.time()-start,1),flush=True)
            np.savez(ROOT/f'arrays/geom_sample_{n}.npz',q=q[:i+1],A=out,r=r,coarse=coarse)

