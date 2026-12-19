"""Разложение собственных векторов по углу и проверка частот вне узлов."""
from joint_check import GEO
from compare import np,H,FOLDS,P0,predict,save,ROOT
from prism import DiskSolver,shape_field,parity_blocks,positive
from scipy.interpolate import RegularGridInterpolator
from scipy.linalg import block_diag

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

def main():
    """Проверить классификацию в нескольких полях, включая нарушение осевой симметрии."""
    disk=DiskSolver(grid_side=193,alpha=0)
    rows=[]
    for parity in [1,0]:
        x,y,a,b=parity_blocks(disk,parity,40)
        for name in ['base','photo','g34_30','g42_36','g38_34','g46_40','g46_38','g42_36_6','g46_38_7']:
            s,p,u,g=predict(name,FOLDS['all'])
            if name=='base':
                T=0.
            else:
                bh,center=shape_field(disk,GEO[name])
                field=bh[2]/center-1
                T=block_diag(x.T@(field[:,None]*x),y.T@(field[:,None]*y))
            prev=None
            idx=[1,2,6,7,8,9] if parity else [0,3,4,5,10,11]
            for h in (3350,3500,4000,5000):
                i=list(H).index(h)
                f,V=positive((x,y,P0*a+g[0,i]*T,P0*b+g[0,i]*T),u[0,i]-P0,6)
                V=V/np.linalg.norm(V,axis=0)
                for j,z in enumerate(idx):
                    info,grid=decompose(disk,V[:,j])
                    ov=abs(prev[:,j].conj()@V[:,j])**2 if prev is not None else 1.
                    rows.append(dict(name=name,H=h,z=z,freq=f[j],error=s[0,i,z]-f[j],
                                     overlap=ov,**info))
                    if h==3500 and z in (1,2) and name in ('base','g42_36','g34_30','g42_36_6','g46_38_7'):
                        np.savez(ROOT/"arrays"/f'profile_{name}_{z}.npz',c=grid)
                prev=V
            print(name,parity,flush=True)
        save('profiles.csv',rows)
        del x,y
if __name__=='__main__':
    main()
