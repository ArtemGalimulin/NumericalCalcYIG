"""Сходимость прямой задачи при общих P,c и опоре B1."""
import sys,time
import numpy as np
from cold_fit import F,H,ROOT,frequencies,CENTER,Table,direct
from ablation_disk import CONFIG,problem
from scipy.interpolate import RegularGridInterpolator
P,C=6280.,.41
def run(n,degree,r):
    """Одни и те же матрицы для вложенных подпространств. Пересчитать опору в каждом."""
    start=time.monotonic()
    CONFIG[n]=(degree,r)
    disk,W,calc=problem(n)
    print(n,degree,'basis',time.monotonic()-start,flush=True)
    ref=direct(Table(193,'z'),F/P,C)[1]
    knots=ref[[0,3,14,22,29]]
    out=[];frames=[]
    for x in knots:
        k,E,_,_=calc(x*(1+CENTER*C),C*x,'z',True)
        out.append(k)
        if x==knots[1]:axes=E
        print(n,x,time.monotonic()-start,flush=True)
    np.savez(ROOT/'arrays'/f'conv_matrix_{n}_{degree}.npz',k=out,x=knots)
    from scipy.interpolate import CubicSpline
    for size in [60,72,96,r]:
        if size>r or size==96 and r==96:continue
        idx=(np.arange(4)[:,None]*r+np.arange(size)).ravel()
        spline=CubicSpline(knots,np.array(out)[:,idx][:,:,idx])
        x=ref.copy()
        for _ in range(3):
            y=np.array([frequencies((spline(t),0,None),0.,0.,1)[0] for t in x])
            x+=(F/P-y)/(1+CENTER*C)
        val=np.array([frequencies((spline(t),0,None),0.,0.,41) for t in x])*P
        f,v=frequencies((spline(x[3]),0,None),0.,0.,31,True)
        a,b=np.split(v,2)
        u=W[:,idx[:2*size]]
        c=np.einsum('ain,inm->nma',axes[:2],np.stack([u@a,u@b]))
        grid=np.zeros((n,n,31),complex)
        grid[disk.grid.mask]=c[:,:,0]-1j*c[:,:,1]
        xy=np.linspace(-.995,.995,121)
        t=disk.grid.coord_m/disk.radius_m
        sample=RegularGridInterpolator((t,t),grid,bounds_error=False,fill_value=0)((xy[:,None],xy[None,:])).reshape(-1,31)
        sample/=np.linalg.norm(sample,axis=0)
        np.savez(ROOT/'arrays'/f'conv_{n}_{degree}_{size}.npz',d=val-val[:,:1],err=val[:,0]-F,v=sample)
        print(n,degree,size,abs(val[:,0]-F).max(),(val[3,[1,2,4,7,8,11,16,19,23]]-val[3,0]).round(3),flush=True)
if __name__=='__main__':run(*map(int,sys.argv[1:]))

