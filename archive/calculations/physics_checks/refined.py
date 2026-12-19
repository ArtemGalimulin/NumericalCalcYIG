"""Уточнение поля на густой сетке с сокращением базиса по низшим модам."""
import numpy as np
from scipy.linalg import block_diag, eigh
from prism import DiskSolver, parity_blocks, positive, GEO, shape_field, ROOT, MAG, mu_0, laplacian

def reduce_grid(side,degree,d=12.9,r=84,names=('base','exchange',*GEO)):
    """Сохранить низшие векторы (A+B)/2 отдельно для двух чётностей."""
    disk=DiskSolver(grid_side=side,thickness_m=d*1e-6,alpha=0)
    b=np.array([.12,.155,.21,.27,.34,.43,.54,.67,.82,1.,1.24])
    ids=[.21,.43,.82]
    values={name:[] for name in names}
    for par in (0,1):
        u,v,A,B=parity_blocks(disk,par,degree)
        Q=eigh(.5*(A+B),subset_by_index=(0,r-1))[1]
        a,c=Q.T@A@Q,Q.T@B@Q
        qu,qv=Q[:u.shape[1]],Q[u.shape[1]:]
        X,Y=u@qu,v@qv
        print('basis',side,degree,par,Q.shape,flush=True)
        for name in names:
            amp=np.arange(0.,.241,.02) if name in GEO else np.array([0.])
            shift=0.
            ex=0.
            if name in GEO:
                field,center=shape_field(disk,GEO[name])
                shape=field[2]/center-1
                shift=X.T@(shape[:,None]*X)+Y.T@(shape[:,None]*Y)
            if name=='exchange':
                lap=laplacian(disk)
                ex=2*mu_0*3.65e-12/(MAG*1e-4)**2*(X.T@(lap@X)+Y.T@(lap@Y))
            sub=np.array([[positive((None,None,a+ex+w*shift,c+ex+w*shift),s)[:16] for s in b] for w in amp])
            values[name].append(sub)
            if name in ('base','photo','large','long'):
                for s in ids:
                    w=.12 if name!='base' else 0
                    T=0. if not w else block_diag(u.T@(shape[:,None]*u),v.T@(shape[:,None]*v))*w
                    exact=positive((None,None,A+T,B+T),s)[:10]
                    err=sub[np.argmin(abs(amp-w)),list(b).index(s),:10]-exact
                    print('test',par,name,s, np.max(abs(err))*7000,flush=True)
            print(name,par,flush=True)
        del u,v,X,Y
    for name in names:
        amp=np.arange(0.,.241,.02) if name in GEO else np.array([0.])
        arr=np.concatenate(values[name],axis=2)
        order=arr[0,3].argsort()
        np.savez(ROOT/'tables'/f'{name}_{side}_{degree}_{d}.npz',f=arr[:,:,order]-b[None,:,None],b=b,amp=amp,order=order)

if __name__=='__main__':
    reduce_grid(193,40,r=140)
    reduce_grid(193,40,d=12.,r=140,names=['base','photo','large'])
