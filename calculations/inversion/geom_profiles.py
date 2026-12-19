"""Проверка гармоник кандидатов девяти ветвей при 3500 Э в разных геометриях."""
from geom_report import read
from geom_catalog import *
from disk_ggg import decompose, poles
from disk_ggg import local_axes
from disk_ggg import magnetic

def run(n=321, record=None, rj=False, numbers=(0,1,2,4,7,9,12,17,20,23), sample_count=32, with_nodes=False):
    """Взять наборы из цепи или из исходной инверсии с прямым суммированием."""
    if rj:
        with np.load(ROOT/'arrays/rj_geom_0.8.npz') as data:
            check_alpha(data)
            hist=np.bincount(data['node'].ravel(),minlength=len(data['q'])*len(data['axis']))
            a={'p0.8':hist.reshape(len(data['q']),-1),'axis':data['axis'],'q':data['q']}
    else:
        a=read(n,64)
    cat=Catalog(n)
    solver=Reduced(n,33)
    rng=np.random.default_rng(445)
    result=[]
    for s in ['0.8']:
        w=a['p'+s].ravel()
        ids=np.searchsorted(np.cumsum(w/w.sum()),(rng.random()+np.arange(sample_count))/sample_count)
        iq,ip=np.unravel_index(ids,a['p'+s].shape)
        q=a['q'][iq]
        for j,(pt,spec,p) in enumerate(zip(q,cat.compute(q),a['axis'][ip])):
            if with_nodes and j%8==0: print(j,flush=True)
            g=LO+(HI-LO)*pt[:8]
            c=.54*pt[8]
            v=CubicSpline(spec[:,0],.15*(.97/.15)**np.linspace(0,1,len(spec)))(F[3]/p)
            solver.geometry(g)
            u=(v+1)/(1+c*field_scale(g))
            k=solver.matrix(u,c)
            pole,V=poles(k,max(numbers)+1,vectors=True)
            f=pole.real
            # Уточнить локальные оси на вспомогательной сетке и перенести в магнитные ячейки.
            R,d,t,l,h,D,dx,dy=g
            obj=solver.obj
            iy,ix=np.nonzero(obj.grid.mask)
            xy=obj.grid.coord_m*1000
            field=prism(xy[ix]+dx,xy[iy]+dy,(t+d/2)/1000/R,(l,h,D/R))*c*u
            field[2]+=u
            E=local_axes(field,lambda x:magnetic(obj,x))[2][:2]
            target=disk(n,d/R)
            yy,xx=np.nonzero(target.grid.mask)
            grid=np.broadcast_to(np.eye(2),(obj.grid_side,obj.grid_side,2,2)).copy()
            grid[obj.grid.mask]=E.transpose(2,0,1)
            coord=target.grid.coord_m*1000
            axes=RegularGridInterpolator((xy,xy),grid,bounds_error=False,fill_value=None)((coord[yy],coord[xx]))
            for z in numbers:
                b1,b2=np.split(V[:,z],2)
                profile=np.einsum('nab,nb->na',axes,solver.W@np.column_stack([b1,b2]))
                info,_=decompose(target,profile)
                if record is not None:record(j,z,target,profile,g,p,c)
                result.append(dict(sigma=s,sample=j,z=z,P=p,c=c,offset=p*(f[z]-f[0]),
                                   alpha=DEFAULT_ALPHA,f_MHz=p*f[z],
                                   tau_ns=-1000/(2*np.pi*p*pole[z].imag) if DEFAULT_ALPHA else np.inf,
                                   linewidth_MHz=-2*p*pole[z].imag if DEFAULT_ALPHA else 0.,**info))
    if with_nodes:
        return ids,result
    save('rj_profiles.csv' if rj else 'geom_profiles.csv',result)
if __name__=='__main__':run()
