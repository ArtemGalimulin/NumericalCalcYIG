"""Независимые проверки пространственного поля анизотропии."""
import numpy as np
from field_angle import substrate,basis,DiskSolver,magnetic,relax,stiffness,frequencies
from profiles import decompose
from response_test import (P0,H,Y,HOT,TEMP,read,calibrated,table,WARM,save,rms,
                           ROOT,SCAN,response,line,N,score)
from strain_transfer import folds

def parameters(key):
    """Фиксировать параметры, оценённые по интервалам при 20 мК и 10 К."""
    arr=np.genfromtxt(ROOT/'results'/'strain_transfer.csv',names=True,dtype=None,encoding='utf-8',delimiter=',')
    z=arr[(arr['side']==193)&(arr['train']==key)&(arr['case']=='uniform')&(arr['num']==2)][0]
    return np.array([0,z['quad'],z['skew']])

def expansion(key):
    """Для сравнения с предыдущим исследованием использовать прежние два блока полей."""
    d=read(193)
    rows,_=score(d,'uniform',193,stress=parameters(key),tag='orientation_'+key)
    return rows

def audit(side,degree,r,fieldlist,angles):
    """Учесть статический наклон и вариацию локального анизотропного поля при прецессии."""
    x,y,X,uy=basis(side,degree,r)[:4]
    disk=DiskSolver(grid_side=side,thickness_m=12.9e-6,alpha=0)
    W=X+uy
    val,demag=substrate(x,y)
    rows=[]
    for h in fieldlist:
        i=list(H).index(h)
        key='right' if h<=3600 else 'left'
        coef=parameters(key)
        U,cold,chi,_=calibrated(table(read(129),'uniform',stress=coef))
        tr=folds()[key]
        u=line(U[None],tr)[0,i]
        g=line((U*cold/(1+N*cold))[None],tr)[0,i]
        anis=coef[1]*(x*x-y*y)+coef[2]*(2*x*y)
        for t,p,c,v,obs in [(.0205,P0,g/(u-N*g),u,Y[i,:2]),(2,P0*WARM[0],chi[0,i],U[i],HOT[0,i]),
                             (10,P0*WARM[-1],chi[-1,i],U[i],HOT[-1,i])]:
            for ax,angle in angles:
                ext=np.array([0.,0.,v])
                ext['xy'.index(ax)]=v*np.tan(np.deg2rad(angle))
                m=ext*c/(1+demag*c)
                field=ext[:,None]+np.einsum('i,ijk->jk',m,val)
                def apply(q):
                    out=magnetic(disk,q)
                    out[2]-=q[2]*anis/p
                    return out
                eq,static,E=relax(field,apply,p)
                k=stiffness(W,W,E,static,apply,p)
                f=frequencies((k,0,None),0,0,3)
                rows.append(dict(side=side,H=h,T=t,axis=ax,angle=angle,gap=f[2]-f[1],
                       lo=f[1]-f[0],hi=f[2]-f[0],obs=obs[1]-obs[0]))
            print(side,h,t,flush=True)
    return rows

def classification():
    """Проверить угловой состав, ориентацию и погрешность кубической интерполяции."""
    d=read(129)
    x,y,X,Y=basis(129,28,36)[:4]
    disk=DiskSolver(grid_side=129,alpha=0)
    coef=parameters('right')
    U,cold,chi,_=calibrated(table(d,'uniform',stress=coef))
    i=3
    tr=folds()['right']
    u=line(U[None],tr)[0,i]
    g=line((U*cold/(1+N*cold))[None],tr)[0,i]
    rows=[];maps={}
    for t,p,c,v in [(.0205,P0,g/(u-N*g),u)]+[(t,P0*WARM[j],chi[j,i],U[i]) for j,t in enumerate(TEMP)]:
        A,V=response(d,'uniform',c)
        op=p*A+v*V+coef[1]*d['quad']+coef[2]*d['skew']
        f,eig=frequencies((op,0,None),v-p,0,3,True)
        q,j=np.split(eig,2)
        vec=np.stack((X@q-Y@j,Y@q+X@j),axis=1)
        for k in [1,2]:
            info,grid=decompose(disk,vec[:,:,k])
            power=abs(grid[disk.grid.mask])**2
            azimuth=np.rad2deg(np.angle((power*(x+1j*y)**2).sum()))/2
            rows.append(dict(T=t,k=k,offset=f[k]-f[0],axis=azimuth,**info))
            if t in [.0205,2,10]:
                maps[f't{t}_{k}']=abs(grid)/abs(grid).max()
    np.savez_compressed(ROOT/'arrays'/'strain_modes.npz',**maps)
    return rows

if __name__=='__main__':
    save('strain_modes.csv',classification())
    save('strain_higher.csv',[z for key in ['left','right','all'] for z in expansion(key)])
    rows=audit(65,14,24,[3400,3500,3550,3900,4100,4700],[('x',0),('x',-.5),('y',-.5)])
    save('strain_tilt.csv',rows)
    rows+=audit(97,20,40,[3500],[('x',0),('x',-.5),('y',-.5)])
    save('strain_tilt.csv',rows)
