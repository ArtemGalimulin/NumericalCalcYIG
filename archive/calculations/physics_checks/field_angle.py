"""Малый перекос магнита относительно диска и поля трёх пар граней ГГГ."""
import numpy as np
from compare import H,F,P0,prism,nz,save
from photo_modes import DiskSolver,basis,frequencies
from tilt import magnetic,relax,stiffness
from ggg_surface import geometry

def substrate(x,y,geom=None):
    """Три столбца поля призмы и средние коэффициенты размагничивания."""
    a,b,d,dx,dy=geometry() if geom is None else geom
    x,y,z=x+dx,y+dy,d/2+.01274+np.zeros_like(x)
    terms=np.array([prism(y,z,x-a/2,(b,d,a))[[2,0,1]],
                    prism(z,x,y-b/2,(d,a,b))[[1,2,0]],
                    prism(x,y,z-d/2,(a,b,d))])
    np.testing.assert_allclose(terms,terms.swapaxes(0,1),atol=2e-14)
    demag=np.array([nz((b,d,a)),nz((d,a,b)),nz((a,b,d))])
    np.testing.assert_allclose(demag.sum(),1.,atol=1.e-10)
    return terms,demag

def study(side,degree,r,fields,angles):
    """При заданном продольном поле повернуть внешнее поле в сторону x или y."""
    from response_test import read,table,calibrated,TEMP,HOT,Y,WARM
    disk=DiskSolver(grid_side=side,thickness_m=12.9e-6,alpha=0)
    x,y,X,uy=basis(side,degree,r)[:4]
    W=X+uy
    val,demag=substrate(x,y)
    ext,cold,chi,_=calibrated(table(read(129),'uniform'))
    rows=[]
    for h in fields:
        i=list(H).index(h)
        for t,p,c,observed in [(.0205,P0,cold[i],Y[i,:2]),(2,P0*WARM[0],chi[0,i],HOT[0,i]),
                              (10,P0*WARM[-1],chi[-1,i],HOT[-1,i])]:
            for ax,angle in [('x',0)]+[(s,a) for s in 'xy' for a in angles]:
                u=np.array([0.,0.,ext[i]])
                u['xy'.index(ax)]=ext[i]*np.tan(np.deg2rad(angle))
                m=u*c/(1+demag*c)
                field=u[:,None]+np.einsum('i,ijk->jk',m,val)
                def apply(v):
                    return magnetic(disk,v)
                eq,static,E=relax(field,apply,p)
                k=stiffness(W,W,E,static,apply,p)
                f=frequencies((k,0,None),0,0,3)
                if angle==0: normal=f.copy()
                rows.append(dict(side=side,H=h,T=t,axis=ax,angle=angle,max_tilt=np.rad2deg(
                    np.arccos(np.clip(eq[2].min(),-1,1))),shift=f[0]-normal[0],
                    lo=f[1]-f[0],hi=f[2]-f[0],gap=f[2]-f[1],meas=observed[1]-observed[0]))
            print(side,h,t,flush=True)
    return rows

if __name__=='__main__':
    rows=study(65,14,24,[3400,3500,3600,3900,4100,4700],[-2,-1,-.5,.5,1,2])
    save('field_angle.csv',rows)
    rows+=study(97,20,40,[3500],[-2,-1,1,2])
    save('field_angle.csv',rows)
