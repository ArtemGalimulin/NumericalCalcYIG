"""Полная проверка равновесия и толщинных мод на небольших трёхмерных сетках."""
import numpy as np
from scipy.sparse import csr_matrix, kron, eye
from scipy.linalg import eigh,cholesky,solve_triangular
from scipy.optimize import linear_sum_assignment
from yig_layered_disk import LayeredDiskSolver
from yig_rectangular_modes import parity_basis
from tilt import relax
from prism import mu_0, MAG, P0, GEO,prism
from compare import predict, FOLDS, H, save

def operators(n,k):
    """Собрать 3×3 тензоры и свободный обмен. Для сравнения сетка в плоскости одна."""
    d=LayeredDiskSolver(grid_side=n,layers=k,alpha=0)
    idx=np.array(np.nonzero(d.mask_3d))
    offsets=tuple(idx[:,:,None]-idx[:,None,:]+np.array([k-1,n-1,n-1])[:,None,None])
    xx,yy,xy,zz,xz,yz=[a[offsets] for a in d._kernels]
    ex=2*mu_0*d.exchange_J_m/(MAG*1e-4)**2*d.exchange_laplacian.toarray()
    N=np.block([[xx+ex,xy,xz],[xy,yy+ex,yz],[xz,yz,zz+ex]])
    bases=[(kron(eye(k),csr_matrix(parity_basis(d,p,0,None)),format='csr'),
            kron(eye(k),csr_matrix(parity_basis(d,1-p,1,None)),format='csr')) for p in (0,1)]
    return d,N,bases

def run(ops,name,u,g,tilt):
    """Линеаризовать в локальных касательных плоскостях и вернуть все профили."""
    d,N,bases=ops
    n=d.cell_count
    iz,iy,ix=np.nonzero(d.mask_3d)
    x=d.grid.coord_m[ix]*1000
    y=d.grid.coord_m[iy]*1000
    z=.01274+d.z_m[iz]*1000
    geo=GEO.get(name,GEO['photo'])
    field=g*prism(x,y,z,geo)/prism(0.,0.,.01274,geo)[2]
    field[2]+=u-g
    def demag(m):
        """Применить тензор и обмен."""
        return (N@m.ravel()).reshape(3,n)
    if tilt:
        s,B,E=relax(field,demag,P0)
    else:
        s=np.zeros((3,n))
        s[2]=1.
        B=field[2]-P0*demag(s)[2]
        E=np.repeat(np.eye(3)[:,:2,None],n,axis=2)
    def project(x,y):
        """Проекция второй вариации энергии с учётом длины спина."""
        return sum(x[a,:,None]*N[a*n:(a+1)*n,b*n:(b+1)*n]*y[b,None,:]
                   for a in range(3) for b in range(3))*P0
    xx=project(E[:,0],E[:,0])+np.diag(B)
    yy=project(E[:,1],E[:,1])+np.diag(B)
    xy=project(E[:,0],E[:,1])
    freq,profiles=[],[]
    for U,V in bases:
        cross=U.T@xy@V
        A=np.block([[U.T@xx@U,cross],[cross.T,V.T@yy@V]])
        cross=-U.T@xy.T@V
        C=np.block([[U.T@yy@U,cross],[cross.T,V.T@xx@V]])
        L=cholesky(A,lower=True)
        w,Z=eigh(L.T@(C@L))
        f=np.sqrt(w)
        X=solve_triangular(L.T,Z)
        Y=A@X/f
        r=U.shape[1]
        vx=U@X[:r]-1j*(V@Y[r:])
        vy=V@X[r:]+1j*(U@Y[:r])
        v=(E[:,0,:,None]*vx+E[:,1,:,None]*vy).reshape(3,d.layers,-1,len(w))
        v/=np.linalg.norm(v.reshape(-1,len(w)),axis=0)
        freq.append(f)
        profiles.append(v)
    order=np.argsort(np.concatenate(freq))
    return np.concatenate(freq)[order],np.concatenate(profiles,axis=-1)[...,order],np.rad2deg(np.arccos(s[2])).max()

def main():
    """Связать моды по перекрытию с однослойным профилем, не по рангу частоты."""
    rows=[]
    for n,ks in [(11,[1,2,3,5]),(17,[1,2,3]),(21,[1,2,3])]:
        ref={}
        for k in ks:
            ops=operators(n,k)
            for name in ['base','photo']:
                _,_,u,G=predict(name,FOLDS['all'])
                for h in ([3500,4000,5000] if n<21 else [3500]):
                    i=list(H).index(h)
                    for tilt in (False,True):
                        f,V,angle=run(ops,name,u[0,i],G[0,i],tilt)
                        mean=V.sum(axis=1).reshape(-1,len(f))/np.sqrt(k)
                        eta=(abs(mean)**2).sum(axis=0)
                        key=(name,h,tilt)
                        if k==1:
                            ref[key]=f[:15],mean[:,:15]
                        f0,W=ref[key]
                        O=abs(W.conj().T@mean)**2
                        z=linear_sum_assignment(-O)[1]
                        shifts=(f[z]-f[z[0]])-(f0-f0[0])
                        window=(f-f[z[0]]>=-15)&(f-f[z[0]]<=216)
                        weak=window&(eta<.5)
                        rows.append(dict(n=n,k=k,name=name,H=h,tilt=tilt,angle=angle,
                                first_shift=f[z[0]]-f0[0],change1=shifts[1],change2=shifts[2],
                                split_change=shifts[2]-shifts[1],max_first6=max(abs(shifts[:6])),
                                min_overlap6=O[np.arange(6),z[:6]].min(),min_eta6=eta[z[:6]].min(),
                                total=window.sum(),thickness=weak.sum(),median_eta=np.median(eta[weak]) if weak.any() else 0.,
                                max_eta=eta[weak].max(initial=0.),within_B2=(weak&(abs(f-f[z[0]]-46)<5)).sum()))
            save('layers.csv',rows)
            print(n,k,rows[-1],flush=True)

if __name__=='__main__':
    main()
