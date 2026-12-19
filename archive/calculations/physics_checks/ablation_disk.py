"""Матрицы Ньюэлла для разделения влияния ГГГ и наклона магнита."""
import sys
import os
import csv
import time
import numpy as np
from scipy.interpolate import BarycentricInterpolator
from field_angle import substrate,basis,DiskSolver,magnetic,stiffness,frequencies
from compare import ROOT,P0,prism
from ggg_surface import geometry

# Все поля внутри матриц измеряются в единицах M_s.
ALT=os.environ.get('YIG_ABLATION_GEOMETRY','mount')=='first'
COLD=os.environ.get('YIG_COLD_ONLY')=='1'
PREFIX='cold_' if COLD else ('first_' if ALT else '')
def dimensions():
    """В основной проверке контур по рис. 3a, в контроле по рис. 1b."""
    if COLD:return (3.10880009313,2.68101169431,.5,.03281187819,.10824064575)
    if not ALT:return geometry()
    with open(ROOT/'results'/'photo_thermal_selection.csv') as fp:
        r=next(r for r in csv.DictReader(fp) if r['case']=='first' and r['train']=='all')
    return tuple(float(r[k]) for k in ('Lx','Ly','D','dx','dy'))

a,b,d,dx,dy=dimensions()
CENTER=prism(dx,dy,.01274,(a,b,d))[2]
CONFIG={65:(16,32),97:(23,46),129:(30,60),193:(40,72)}
ANGLES={'z':(0.,0.),'my':(0.,-.5),'py':(0.,.5),'mx':(-.5,0.),'px':(.5,0.),
        'small':(0.,-.25),'large':(0.,-.75),'diagonal':(.5/np.sqrt(2),-.5/np.sqrt(2))}
def path(side,angle):
    """Файл с матрицами на сетке безразмерных полей."""
    return ROOT/'arrays'/f'{PREFIX}ablation_{side}_{angle}.npz'

def local_axes(field,N):
    """Ускоренное обнуление поперечного поля с контролем невязки на каждой ячейке."""
    s=np.zeros_like(field)
    s[2]=1.
    # Применяем двухшаговое ускорение к градиентным шагам на единичной сфере.
    prev=s.copy()
    for _ in range(250):
        total=field-N(s)
        parallel=(s*total).sum(axis=0)
        torque=total-s*parallel
        if np.max(abs(torque))<1.e-10:break
        lo=max(.035,parallel.min()*.85)
        hi=parallel.max()+1.
        rate=3.35/(np.sqrt(hi)+np.sqrt(lo))**2
        momentum=((np.sqrt(hi)-np.sqrt(lo))/(np.sqrt(hi)+np.sqrt(lo)))**2
        s,prev=s+rate*torque+momentum*(s-prev),s
        s/=np.linalg.norm(s,axis=0)
    else: raise ArithmeticError('Не найдено равновесие')
    E=np.eye(3)[:,:2,None]-(s+np.array([[0],[0],[1]]))[:,None]*s[None,:2]/(1+s[2])
    return s,parallel,E

def problem(side):
    """Общий базис и решение прямой задачи при произвольной паре полей."""
    disk=DiskSolver(grid_side=side,alpha=0)
    x,y,v,w=basis(side,*CONFIG[side])[:4]
    W=np.ascontiguousarray(v+w)
    np.testing.assert_allclose(W.T@W,np.eye(W.shape[1]),atol=2.e-8)
    val,demag=substrate(x,y,dimensions())
    def N(m):
        return magnetic(disk,m)
    def calc(u,m,angle,details=False,strain=None):
        """u — полное внешнее поле по z в центре с ГГГ, m — продольная M ГГГ."""
        z=u-CENTER*m
        ext=z*np.r_[np.tan(np.deg2rad(ANGLES[angle])),1.]
        moment=ext*m/(z+(demag-demag[2])*m)
        field=ext[:,None]+np.einsum('i,ijk->jk',moment,val)
        op=N
        if strain is not None:
            anis=strain[0]*(x*x-y*y)+2*strain[1]*x*y
            def op(v):
                h=N(v)
                h[2]-=v[2]*anis
                return h
        eq,static,E=local_axes(field,op)
        k=stiffness(W,W,E,static,op,1.)
        assert np.max(abs(k-k.T))<1.e-9
        return (k,E,eq,field) if details else k
    return disk,W,calc

def nodes(start,end,size):
    """Узлы Чебышёва с обоими концами отрезка."""
    return start+(end-start)*(1-np.cos(np.linspace(0,np.pi,size)))/2

def make(side,angles):
    """Табулировать всю матрицу, чтобы интерполяция не сортировала пересекающиеся уровни."""
    start=time.monotonic()
    disk,W,calc=problem(side)
    axis=nodes(np.log(.123),np.log(.965),7)
    mag=nodes(0.,1.09,6)
    for angle in angles:
        out=[]
        for i,l in enumerate(axis):
            u=1+np.exp(l)
            row=[]
            for m in mag:
                if angle=='z' and m==0 and i>0:k=out[0][0].copy()
                else:
                    k=calc(u,m,angle)
                    k.flat[::len(k)+1]-=u-1
                row.append(k)
            out.append(row)
            print(side,angle,i,round(time.monotonic()-start,1),flush=True)
        a,b=np.triu_indices(len(k))
        np.savez_compressed(path(side,angle),axis=axis,mag=mag,mat=np.array(out)[:,:,a,b],length=len(k))

class Table:
    """Интерполяция матрицы энергии и её диагонализация."""
    def __init__(self,side,angle):
        with np.load(path(side,angle)) as z:
            self.t=z['axis'];self.m=z['mag'];self.mat=z['mat'];self.n=int(z['length'])
        self.ids=np.triu_indices(self.n)
        self.w=[BarycentricInterpolator(v,np.eye(len(v)),rng=1) for v in (self.t,self.m)]
    def matrices(self,u,m):
        """Убрать известный диагональный сдвиг перед интерполяцией и вернуть его после."""
        u,m=np.broadcast_arrays(np.atleast_1d(u),m)
        l=np.log(u-1)
        if l.min()<self.t.min()-1e-8 or l.max()>self.t.max()+1e-8 or m.min()<0 or m.max()>self.m.max()+1e-8:
            raise ValueError((u.min(),u.max(),m.min(),m.max()))
        a,b=self.ids
        w=self.w[0](l)[:,:,None]*self.w[1](m)[:,None,:]
        v=w.reshape(len(u),-1)@self.mat.reshape(w.shape[1]*w.shape[2],-1)
        k=np.empty((len(u),self.n,self.n))
        k[:,a,b]=v;k[:,b,a]=v
        ii=np.arange(self.n)
        k[:,ii,ii]+=(u-1)[:,None]
        return k
    def solve(self,p,x,m,count=1):
        """Частоты в МГц для внешнего поля x и намагниченности подложки m в МГц."""
        k=self.matrices((x+CENTER*m)/p,m/p)
        return p*np.array([frequencies((a,0,None),0.,0.,count) for a in k])

if __name__=='__main__':make(int(sys.argv[1]),sys.argv[2:])
