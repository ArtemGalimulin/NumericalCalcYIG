"""Проверка гармоник двух низших возбуждённых мод при 3500 Э в разных геометриях."""
from geom_report import read
from geom_catalog import *
from profiles import decompose
from ablation_disk import local_axes
from tilt import magnetic

def run(n=321):
    a=read(n,64)
    cat=Catalog(n)
    solver=Reduced(n,33)
    rng=np.random.default_rng(445)
    result=[]
    for s in ['0.8','1.6']:
        w=a['p'+s].ravel()
        ids=np.searchsorted(np.cumsum(w/w.sum()),(rng.random()+np.arange(32))/32)
        iq,ip=np.unravel_index(ids,a['p'+s].shape)
        q=a['q'][iq]
        for j,(pt,spec,p) in enumerate(zip(q,cat.compute(q),a['axis'][ip])):
            g=LO+(HI-LO)*pt[:8]
            c=.54*pt[8]
            v=CubicSpline(spec[:,0],.15*(.97/.15)**np.linspace(0,1,len(spec)))(F[3]/p)
            solver.geometry(g)
            u=(v+1)/(1+c*field_scale(g))
            k=solver.matrix(u,c)
            f,V=frequencies((k,0,None),0.,0.,3,True)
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
            for z in [1,2]:
                b1,b2=np.split(V[:,z],2)
                profile=np.einsum('nab,nb->na',axes,solver.W@np.column_stack([b1,b2]))
                info,_=decompose(target,profile)
                result.append(dict(sigma=s,sample=j,z=z,P=p,c=c,offset=p*(f[z]-f[0]),**info))
    save('geom_pair.csv',result)
if __name__=='__main__':run()
