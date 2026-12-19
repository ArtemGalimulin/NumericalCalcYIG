"""Проверка положения равновесия и его влияния на моды. Поля в МГц."""
import numpy as np
from scipy.fft import rfft2,irfft2
from scipy.linalg import block_diag
from geometry import GEO
from compare import H,FOLDS,P0,predict,save,rms
from prism import DiskSolver,shape_field,positive,parity_blocks

def magnetic(disk,v):
    """Действие полного демагнитного тензора в одном слое на один или несколько векторов."""
    shape,(xx,yy,xy,zz)=disk._fft_kernels
    n=disk.grid_side
    grid=np.zeros((*v.shape[:-1],n,n))
    grid[...,disk.grid.mask]=v
    x,y,z=rfft2(grid,s=shape)
    field=irfft2(np.stack([xx*x+xy*y,xy*x+yy*y,zz*z]),s=shape)
    return field[...,:n,:n][...,disk.grid.mask]

def relax(field,N,P):
    """Итерировать уравнение равновесия с контролем невязки поперечного поля."""
    s=np.zeros_like(field)
    s[2]=1.
    for _ in range(500):
        total=field-P*N(s)
        parallel=(s*total).sum(axis=0)
        torque=total-s*parallel
        if np.max(abs(torque))<1.e-7:
            break
        s+=torque/(P+np.max(parallel))
        s/=np.linalg.norm(s,axis=0)
    else:
        raise RuntimeError('Не найдено равновесие')
    # Поворот e_z в s без дополнительного поворота вокруг s.
    first=np.eye(3)[:,:2,None]-(s+np.array([[0],[0],[1]]))[:,None]*s[None,:2]/(1+s[2])
    return s,parallel,first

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

def tilted(disk,blocks,name,p,u,g,profiles=0):
    """Сравнить вертикальное и самосогласованное состояния на одном базисе."""
    field,c=shape_field(disk,GEO[name])
    field*=g/c
    field[2]+=u-g
    def N(x):
        """Прямое действие тензора Ньюэлла."""
        return magnetic(disk,x)
    s,static,E=relax(field,N,p)
    tilts=np.rad2deg(np.arccos(np.clip(s[2],-1.,1.)))
    base,rot,vec=[],[],[]
    for x,y,a,b in blocks:
        shape=field[2]-u
        T=block_diag(x.T@(shape[:,None]*x),y.T@(shape[:,None]*y))
        base.append(positive((x,y,p*a+T,p*b+T),u-p)[:16])
        A=stiffness(x,y,E,static,N,p)
        B=stiffness(x,y,np.stack((E[:,1],-E[:,0]),axis=1),static,N,p)
        out=positive((x,y,A,B),0.,profiles)
        if profiles:
            vec.append(out[1])
            out=out[0]
        rot.append(out[:16])
    return np.concatenate(base),np.concatenate(rot),tilts,vec

def test():
    """Проверить несколько полей при одном и том же масштабе."""
    rows=[]
    for side,degree in [(65,14),(97,18)]:
        disk=DiskSolver(grid_side=side,alpha=0)
        blocks=[parity_blocks(disk,j,degree) for j in (0,1)]
        for name in ['photo','g34_30','g42_36','g38_34']:
            f,p,u,g=predict(name,FOLDS['all'])
            for h in [3350,3500,4000,5000]:
                if side==97 and h not in [3500,5000]:continue
                i=list(H).index(h)
                b,t,a,_=tilted(disk,blocks,name,P0,u[0,i],g[0,i])
                shift=t-b
                print(side,name,h,a.max(),shift[[0,16,17]],flush=True)
                rows.append(dict(side=side,model=name,H=h,angle_max=a.max(),angle_rms=rms(a),
                                 b1_shift=shift[0],split_change=shift[17]-shift[16],
                                 low_change=shift[16]-shift[0],high_change=shift[17]-shift[0],
                                 max_offset_change=np.max(abs(shift[np.r_[0:6,16:22]]-shift[0]))))
    save('tilt.csv',rows)
if __name__=='__main__':
    test()
