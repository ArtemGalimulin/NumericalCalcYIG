"""Один диск со смещением относительно краёв ГГГ. Чётность мод не предполагается."""
from pathlib import Path
import numpy as np
from scipy.linalg import block_diag, cholesky, eigh, hessenberg, eigh_tridiagonal
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse.linalg import spsolve
from prism import DiskSolver, parity_blocks, prism, ROOT, P0, GAMMA
from compare import H,F,Y,F10,FOLDS,nz,mggg,rms,warm,save,line,match
from csv import DictReader

def basis(side,degree,r):
    """Сохранить общий базис для обоих направлений прецессии, включая обе чётности."""
    disk=DiskSolver(grid_side=side,thickness_m=12.9e-6,alpha=0)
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

def operator(bas,geo,dx,dy):
    """Спроецировать профиль ΔH/H(0) на весь базис (q, Jq), сохранив смешивание."""
    x,y,X,Y,A,B=bas
    c=prism(dx,dy,.01274,geo)[2]
    h=prism(x+dx,y+dy,.01274,geo)[2]/c-1
    return project_field(bas,h,c)

def project_field(bas,h,c):
    """Добавить поле произвольной формы в матрицу движения."""
    x,y,X,Y,A,B=bas
    t=X.T@(h[:,None]*X)+Y.T@(h[:,None]*Y)
    m=Y.T@(h[:,None]*X)
    cross=m-m.T
    return block_diag(A,B),np.block([[t,cross],[cross.T,t]]),c

def frequencies(op,b,w,n=20,vectors=False):
    """Собственные частоты i J K через подобие i Lᵀ J L при K = LLᵀ."""
    a,t,_=op
    k=a+w*t
    k.flat[::len(k)+1]+=b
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

def geometries():
    """Задать стороны и смещение только по изображению. Толщину проверять отдельно."""
    with open(ROOT/'results'/'photo_geometry.csv') as fp:
        coords={(r['panel'],r['method']):[float(r[k]) for k in ('Lx','Ly','dx','dy')] for r in DictReader(fp)}
    a,b,x,y=coords['3a','affine']
    shapes={'mount':(a,b,x,y),'center':(a,b,0.,0.),'project':coords['3a','projective'],
            'first':coords['1b','affine'],'square':(np.sqrt(a*b),np.sqrt(a*b),0.,0.),
            'narrow':(a+.09,b-.09,x,y),'wide':(a-.09,b+.09,x,y),
            'more_shift':(a,b,.075,.153),'less_shift':(a,b,.009,.062),
            'large':(10.,10.,0.,0.),'control':(4.2,3.6,0.,0.)}
    for key,(a,b,x,y) in shapes.items():
        for d in ([.6] if key=='control' else [.3,.4,.5,.6,.7] if key in ['mount','center','project','first'] else [.5]):
            yield key,(a,b,d),x,y

def table(op):
    """Интерполяция низших упорядоченных уровней, частоты в МГц."""
    bs=np.array([.11,.16,.22,.295,.39,.51,.66,.82,1.,1.16])
    ws=np.array([0.,.018,.036,.054,.072,.09,.108,.126,.144,.162])
    values=np.array([[frequencies(op,b,w)-b for b in bs] for w in ws])
    interp=RegularGridInterpolator((ws,bs),values,method='cubic',solver=spsolve)
    def f(P,U,G):
        P,U,G=np.broadcast_arrays(P,U,G)
        return (U-P)[...,None]+P[...,None]*interp(np.stack([G/P,U/P-1],axis=-1))
    return f

def thermal(s,geo,c):
    """При 10 K получить поле из B1. При 2–9 K прогнозировать по закону Бриллюэна."""
    # В формуле warm_field для смещённого диска нужен коэффициент именно в центре ЖИГ.
    x=F10+P0-160
    out=[]
    for temp in (10,*range(2,10)):
        p=P0*(1-23.e-6*temp**1.5-1.08e-7*temp**2.5)
        for _ in range(8 if temp==10 else 1):
            g=c*GAMMA*1.e4*mggg(x/(GAMMA*1.e4),temp,nz(geo))
            f=s(p,x+g,g)
            if temp==10: x=x+F10-f[:,0]
        real=warm['first'][abs(warm['temp']-temp).argmin()]
        out.append((temp,real,f,g))
    return x,out

def test(bas,key,geo,dx,dy,config,op=None):
    """Оценить единое поле только по B1. Сравнить первую пару без переназначения."""
    if op is None: op=operator(bas,geo,dx,dy)
    c=op[2]
    s=table(op)
    x,ts=thermal(s,geo,c)
    temp_error=np.array([f[:,0]-real for T,real,f,_ in ts if T<10])
    g0=F-F10+ts[0][3]
    for _ in range(9):g0+=F-s(P0,x+g0,g0)[:,0]
    assert np.max(abs(F-s(P0,x+g0,g0)[:,0]))<.001
    common=dict(config=config,case=key,Lx=geo[0],Ly=geo[1],D=geo[2],dx=dx,dy=dy,c=c)
    rows=[]; point=[]
    for fold,tr in FOLDS.items():
        val=~tr if fold!='all' else tr
        u=line(x[None,:],tr)[0]
        g=line(g0[None,:],tr)[0]
        f=s(P0,u+g,g)
        pred=f[:,1:3]-f[:,:1]
        err=pred-Y[:,:2]
        split=f[:,2]-f[:,1]
        # Зарезервированы 0,1,2. Остальные три ранга выбираются только на обучении.
        other=match(np.column_stack([f[:,0],f[:,3:]])[None],tr,Y[:,2:])[0][0]+2
        e=np.c_[err,f[:,other]-f[:,:1]-Y[:,2:]]
        i=3
        exact=P0*frequencies(op,(u[i]+g[i])/P0-1,g[i]/P0)
        rows.append(dict(**common,train=fold,Ttrain=rms(temp_error[:,tr]),Ttest=rms(temp_error[:,val]),
             B1=rms((f[:,0]-F)[val]),pair=rms(err[val]),gap=rms(np.diff(err[val],axis=1)),
             rest=rms(e[val,2:]),offsets=rms(e[val]),ranks=' '.join(map(str,other)),
             lower3500=pred[i,0],upper3500=pred[i,1],gap3500=split[i],
             gap2K=ts[1][2][i,2]-ts[1][2][i,1],gap10K=ts[0][2][i,2]-ts[0][2][i,1],
             g3500=g[i],x3500=u[i],M_mT=g[i]/(c*GAMMA*10),interp=np.max(abs(f[i,:3]-exact[:3]))))
        for j in np.flatnonzero(val):
            point.append(dict(**common,train=fold,H=H[j],T=.0205,first=f[j,0],obs=F[j],
                     lo=pred[j,0],hi=pred[j,1],gap=split[j],lo_obs=Y[j,0],hi_obs=Y[j,1]))
    for T,real,f,G in ts:
        for j in range(len(H)):
            point.append(dict(**common,train='T',H=H[j],T=T,first=f[j,0],obs=real[j],
                         lo=f[j,1]-f[j,0],hi=f[j,2]-f[j,0],gap=f[j,2]-f[j,1],lo_obs=np.nan,hi_obs=np.nan))
    return rows,point

def run(tag,side,degree,r):
    """Рассчитать предложенные по фото варианты и повторить главные при сгущении."""
    bas=basis(side,degree,r)
    print('basis',tag,flush=True)
    records=[]; data=[]
    for key,geo,dx,dy in geometries():
        if tag!='main' and (key not in ('mount','center','control') or geo[2] not in (.4,.5,.6)):continue
        rows,points=test(bas,key,geo,dx,dy,tag)
        print(key,geo[2],*[round(rows[-1][k],3) for k in ('gap3500','gap2K','gap10K','Ttrain','interp')],flush=True)
        records.extend(rows);data.extend(points)
        save('photo_checks_'+tag+'.csv',records)
    save('photo_fields_'+tag+'.csv',data)

if __name__=='__main__':
    run('main',193,40,48)
    run('dense',257,48,80)

