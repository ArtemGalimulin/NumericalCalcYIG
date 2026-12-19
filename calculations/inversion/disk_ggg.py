"""Поле ГГГ, равновесие, проекция на базис и решение с затуханием Гильберта."""
import numpy as np
from scipy.linalg import block_diag, cholesky, eigh, hessenberg, eigh_tridiagonal
from scipy.fft import rfft2,irfft2
from scipy.interpolate import RegularGridInterpolator
from yig_disk_solver import DEFAULT_ALPHA, DiskSolver, poles
from yig_rectangular_modes import parity_blocks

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

def magnetic(disk,v):
    """Действие полного демагнитного тензора в одном слое на один или несколько векторов."""
    shape,(xx,yy,xy,zz)=disk._fft_kernels
    n=disk.grid_side
    grid=np.zeros((*v.shape[:-1],n,n))
    grid[...,disk.grid.mask]=v
    x,y,z=rfft2(grid,s=shape)
    field=irfft2(np.stack([xx*x+xy*y,xy*x+yy*y,zz*z]),s=shape)
    return field[...,:n,:n][...,disk.grid.mask]

def stiffness(u,v,E,static,N,P):
    """Кривизна энергии в двух локальных поперечных осях для данных базисов."""
    D=block_diag(u.T@(static[:,None]*u),v.T@(static[:,None]*v))
    for basis,axis,offset in ((u,0,0),(v,1,u.shape[1])):
        for j in range(0,basis.shape[1],16):
            vectors=E[:,axis,None,:]*basis[:,j:j+16].T
            dip=P*N(vectors)
            left=np.einsum('ain,an->ni',dip,E[:,0])
            right=np.einsum('ain,an->ni',dip,E[:,1])
            D[:,offset+j:offset+j+left.shape[1]]+=np.vstack([u.T@left,v.T@right])
    return D

def basis(side,degree,r):
    """Сохранить общий базис для обоих направлений прецессии, включая обе чётности."""
    disk=DiskSolver(grid_side=side,thickness_m=12.9e-6)
    X,Y,A,B=[],[],[],[]
    for parity in [0,1]:
        u,v,a,b=parity_blocks(disk,parity,degree)
        Q=eigh(.5*(a+b),subset_by_index=(0,r-1))[1]
        A.append(Q.T@a@Q); B.append(Q.T@b@Q)
        X.append(u@Q[:u.shape[1]]); Y.append(v@Q[u.shape[1]:])
        del u,v,a,b
    iy,ix=np.nonzero(disk.grid.mask)
    coord=disk.grid.coord_m*1000
    return (coord[ix],coord[iy],np.column_stack(X),np.column_stack(Y),block_diag(*A),block_diag(*B))

def frequencies(op,b,w,n=20,vectors=False,alpha=DEFAULT_ALPHA):
    """Частоты прецессии и, по запросу, правые собственные векторы."""
    a,t,_=op
    k=a+w*t
    k.flat[::len(k)+1]+=b
    if alpha != 0:
        result=poles(k,n,alpha,vectors)
        return (result[0].real,result[1]) if vectors else result.real
    l=cholesky(k,lower=True,check_finite=False)
    m=len(l)//2
    z=l[m:].T@l[:m]
    if vectors:
        freq,vec=eigh(1j*(z-z.T),subset_by_index=(m,m+n-1))
        return freq,np.linalg.solve(l.T,vec)
    # Ортогональное приведение вещественной кососимметричной матрицы к трёхдиагональной.
    sub=np.diag(hessenberg(z-z.T,check_finite=False),-1)
    ev=eigh_tridiagonal(np.zeros(2*m),sub,eigvals_only=True,check_finite=False)
    return ev[m:m+n]

def decompose(disk,profile):
    """Доля каждой пары ±m, а также двух знаков m=1 для круговой компоненты."""
    grid=np.zeros(disk.grid.mask.shape,complex)
    x,y=profile.reshape(-1,2).T
    grid[disk.grid.mask]=x-1j*y
    rho=np.linspace(.01,.95,160)
    phi=np.arange(256)*(2*np.pi/256)
    r=disk.radius_m*rho[:,None]
    interp=RegularGridInterpolator((disk.grid.coord_m,)*2,grid)
    c=np.fft.fft(interp((r*np.sin(phi),r*np.cos(phi))),axis=1)
    w=np.trapezoid(abs(c)**2*rho[:,None],rho,axis=0)
    w/=w.sum()
    fam=np.r_[w[0],w[1:12]+w[-1:-12:-1]]
    peak=np.argmax(fam)
    z=peak if w[peak]>w[-peak] else -peak
    v=c[:,z]/c[np.argmax(abs(c[:,z])),z]
    signs=np.sign(v.real[abs(v)>.02])
    return dict(order=int(peak),share=fam[peak],negative=w[-1],positive=w[1],
                nodes=np.count_nonzero(np.diff(signs)),imaginary=np.max(abs(v.imag))),grid
