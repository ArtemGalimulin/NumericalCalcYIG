"""Проверки геометрии при 3500 Э. Наклон равновесия и отдельный контроль по B1(T)."""
from photo_modes import (basis,operator,frequencies,table,thermal,geometries,
                         ROOT, P0, H,F,F10,warm,save,prism,DiskSolver,GAMMA)
from profiles import decompose
from tilt import magnetic,relax,stiffness
import numpy as np
from scipy.linalg import eigvals
from csv import DictReader

def check_exact():
    """На малой сетке сопоставить два независимых способа сборки L для сдвинутой подложки."""
    disk=DiskSolver(grid_side=11,alpha=0)
    n=disk.cell_count
    # Для теста берём полный базис каждой чётности без усечения.
    from yig_rectangular_modes import parity_blocks
    u,v,A,B=zip(*(parity_blocks(disk,i,None) for i in [0,1]))
    from scipy.linalg import block_diag as diag
    X=np.column_stack([np.column_stack([a, np.zeros_like(b)]) for a,b in zip(u,v)])
    Y=np.column_stack([np.column_stack([np.zeros_like(a),b]) for a,b in zip(u,v)])
    iy,ix=np.nonzero(disk.grid.mask)
    x,y=disk.grid.coord_m[ix]*1000,disk.grid.coord_m[iy]*1000
    _,geo,dx,dy=next(geometries())
    op=operator((x,y,X,Y,diag(*A),diag(*B)),geo,dx,dy)
    w,b=.09,.24
    f=frequencies(op,b,w,n)
    xx,yy,xy,zz=disk.dipolar_tensors
    bias=np.diag(1+b+w*(prism(x+dx,y+dy,.01274,geo)[2]/op[2]-1)-zz.sum(1))
    direct=eigvals(np.block([[-xy,-yy-bias],[xx+bias,xy]])).imag
    err=np.max(abs(f-np.sort(direct[direct>0])))*P0
    assert err<1.e-6
    print('full matrix check MHz',err,flush=True)
    return err

def check(side,degree,r):
    """Рассчитать и сравнить равновесие по двум поперечным направлениям в каждой ячейке."""
    disk=DiskSolver(grid_side=side,alpha=0)
    bas=basis(side,degree,r)
    x,y,X,Y=bas[:4]
    W=X+Y
    np.testing.assert_allclose(W.T@W,np.eye(W.shape[1]),atol=2.e-8)
    def N(m):
        return magnetic(disk,m)
    with open(ROOT/'results'/'photo_checks_main.csv') as fp:
        cold={(z['case'],float(z['D'])):z for z in DictReader(fp) if z['train']=='all'}
    with open(ROOT/'results'/'photo_scan.csv') as fp:
        extra=min((z for z in DictReader(fp) if z['case']=='mount' and z['train']=='all'),key=lambda a:float(a['Ttrain']))
    cold['mount_fit',float(extra['D'])]=extra
    cases=[(k,geo,x,y) for k,geo,x,y in geometries() if k in ('mount','center','wide','narrow','first') and geo[2]==.5]
    cases.append(('mount_fit',tuple(float(extra[t]) for t in ('Lx','Ly','D')),float(extra['dx']),float(extra['dy'])))
    rows=[]
    for key,geo,dx,dy in cases:
        op=operator(bas,geo,dx,dy)
        a=op[2]
        s=table(op)
        u,ts=thermal(s,geo,a)
        coldrow=cold[key,geo[2]]
        for temp in [.0205,2,10]:
            if temp==.0205:
                p,xx,gg,real=P0,float(coldrow['x3500']),float(coldrow['g3500']),F[3]
            else:
                p=P0*(1-23.e-6*temp**1.5-1.08e-7*temp**2.5)
                _,obs,_,g=next(t for t in ts if t[0]==temp)
                xx,gg,real=u[3],g[3],obs[3]
            g1=gg
            for _ in range(6):
                f0=p*frequencies(op,(xx+g1)/p-1,g1/p,3)
                g1+=real-f0[0]
            fm,v=frequencies(op,(xx+gg)/p-1,gg/p,3,True)
            f=p*fm
            assert np.max(abs(f-p*frequencies(op,(xx+gg)/p-1,gg/p,3)))<1e-6
            q,j=np.split(v,2)
            vec=np.stack((X@q-Y@j,Y@q+X@j),axis=1)
            info=[decompose(disk,vec[:,:,i])[0] for i in (1,2)]
            field=prism(x+dx,y+dy,.01274,geo)*(gg/a)
            field[2]+=xx
            eq,static,E=relax(field,N,p)
            k=stiffness(W,W,E,static,N,p)
            ftilt=frequencies((k,0,None),0,0,3)
            tilt=np.rad2deg(np.arccos(np.clip(eq[2],-1,1)))
            rows.append(dict(case=key,D=geo[2],side=side,T=temp,alpha_max=tilt.max(),f1err=f[0]-real,
               f1shift=ftilt[0]-f[0],B1exact_gap=f0[2]-f0[1],vertical=f[2]-f[1],
               tilted=ftilt[2]-ftilt[1],lo=ftilt[1]-ftilt[0],hi=ftilt[2]-ftilt[0],
               lo_family=info[0]['order'],lo_share=info[0]['share'],
               hi_family=info[1]['order'],hi_share=info[1]['share'],
               min_mT=(field[2].min()-xx)/(10*GAMMA),max_mT=(field[2].max()-xx)/(10*GAMMA)))
            print(side,key,temp,'tilt',tilt.max(),'split',f[2]-f[1],ftilt[2]-ftilt[1],flush=True)
    return rows

if __name__=='__main__':
    check_exact()
    rows=[]
    for args in [(65,14,24),(97,20,40)]:
        rows.extend(check(*args))
        save('photo_tilt.csv',rows)

