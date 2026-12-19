"""Проверка двух компонент поля анизотропии с релаксацией и на других полях."""
import numpy as np
from scipy.optimize import least_squares
from field_angle import substrate,basis,DiskSolver,magnetic,relax,stiffness,frequencies
from response_test import (P0,H,Y,F,F10,HOT,TEMP,read,calibrated,table,WARM,save,rms,
                           ROOT,SCAN,line,N,GT,mggg)
from strain_transfer import folds
from scipy.linalg import block_diag

def study(side,degree,r,angle):
    """На старте каждого расчёта заново решаем равновесие. Для подбора используем проекцию."""
    x,y,X,uy=basis(side,degree,r)[:4]
    disk=DiskSolver(grid_side=side,thickness_m=12.9e-6,alpha=0)
    W=X+uy
    val,demag=substrate(x,y)
    planes=[x*x-y*y,2*x*y]
    rotations=[]
    for z in planes:
        a=W.T@(z[:,None]*W)
        rotations.append(block_diag(a,a))
    rotations=np.array(rotations)
    direction=np.array([0,np.tan(np.deg2rad(angle)),1])
    def K(p,v,g,q=0,s=0):
        """Пересчитать равновесие и матрицу движения при данном поле."""
        c=g/(v-N*g)
        u=v*direction
        m=u*c/(1+demag*c)
        field=u[:,None]+np.einsum('i,ijk->jk',m,val)
        anis=q*planes[0]+s*planes[1]
        def apply(vec):
            out=magnetic(disk,vec)
            out[2]-=vec[2]*anis/p
            return out
        eq,static,E=relax(field,apply,p)
        return stiffness(W,W,E,static,apply,p)
    def freq(k):
        return frequencies((k,0,None),0,0,3)
    def calibrate(q=0,s=0):
        """Поле по B1. Вспомогательные переменные — X и g·μ0 M(ГГГ) в МГц."""
        us=[];gs=[]
        for i in range(len(H)):
            v=F10[i]+P0-180
            for j in range(10):
                m=GT*mggg(v/GT,10,N)
                err=F10[i]-freq(K(P0*WARM[-1],v,m,q,s))[0]
                if abs(err)<.01:break
                if j: slope=(err-last)/(prev-v)
                prev,last=v,err
                v+=err/slope if j else err
            assert abs(err)<.01
            g=m+(F[i]-F10[i])/.135
            for j in range(10):
                err=F[i]-freq(K(P0,v,g,q,s))[0]
                if abs(err)<.01:break
                if j:slope=(err-last)/(prev-g)
                prev,last=g,err
                g+=err/slope if j else err/.135
            assert abs(err)<.01
            us.append(v);gs.append(g)
            if i%10==0:print(side,angle,'calibration',i,q,s,flush=True)
        return np.array(us),np.array(gs)
    def tasks(u,g,tr):
        U=line(u[None],tr)[0]
        G=line(g[None],tr)[0]
        cases=[(.0205,P0,U,G,Y[:,:2])]
        for j,t in enumerate(TEMP):
            cases.append((t,P0*WARM[j],u,GT*mggg(u/GT,t,N),HOT[j]))
        for t,p,xx,gg,obs in cases:
            for i in np.flatnonzero(np.isfinite(obs[:,0])):
                yield i,t,(p,xx[i],gg[i]),obs[i]
    u,g=calibrate()
    out=[]
    for key in ['left','right']:
        tr=folds()[key]
        train=[(K(*args),obs[1]-obs[0]) for i,t,args,obs in tasks(u,g,tr) if tr[i] and t in (.0205,10)]
        def objective(v):
            extra=np.einsum('i,ijk->jk',v,rotations)
            return [np.diff(freq(a+extra))[1]-gap for a,gap in train]
        fits=[least_squares(objective,[25.,s],bounds=(-60,60),diff_step=.0001,ftol=1.e-6)
              for s in (-18.,18.)]
        best=min(fits,key=lambda z:z.cost)
        print(side,angle,key,best.x,flush=True)
        for tag,z in [('plain',np.zeros(2)),('rotated',best.x)]:
            v,m=(u,g) if tag=='plain' else calibrate(*z)
            for i,t,args,obs in tasks(v,m,tr):
                if tr[i]:continue
                f=freq(K(*args,*z))
                out.append(dict(side=side,angle=angle,train=key,model=tag,q=z[0],s=z[1],
                        H=H[i],T=t,lo=f[1]-f[0],hi=f[2]-f[0],gap=f[2]-f[1],
                        obslo=obs[0],obshi=obs[1]))
            save('relaxed_'+str(angle)+'.csv',out)
    return out

if __name__=='__main__':
    import sys
    study(51,12,18,float(sys.argv[1]))
