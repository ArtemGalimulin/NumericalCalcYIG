"""Проверка влияния эллиптичности края при неизменной площади диска."""
from functools import cached_property
from scipy.linalg import block_diag
from yig_disk_solver import _diagonal_primitive as F, _offdiagonal_primitive as G
from geometry import GEO
from prism import DiskSolver,prism,parity_blocks,positive
from compare import np,P0,H,save,predict,FOLDS,warm_field,solver,CONFIG,WARM

class Ellipse(DiskSolver):
    """Маска в нормированных координатах остаётся круглой, шаги x,y различны."""
    @cached_property
    def _kernels(self):
        """Суммы Ньюэлла для прямоугольных ячеек, шаги s и 1/s."""
        s=np.longdouble(self.stretch)
        d=np.longdouble(self.thickness_m/self.grid.step_m)
        v=np.arange(1-self.grid_side,self.grid_side,dtype=np.longdouble)
        arr=np.zeros((4,len(v),len(v)),np.longdouble)
        for i,k in ((-1,1),(0,-2),(1,1)):
            for j,l in ((-1,1),(0,-2),(1,1)):
                x,y=(v[None,:]+i)*s,(v[:,None]+j)/s
                arr+=k*l*np.stack((F(x,y,d)-F(x,y,0),F(y,x,d)-F(y,x,0),
                                     G(x,y,d)-G(x,y,0),F(d,x,y)-F(0,x,y)))
        return tuple(np.asarray(-arr/(2*np.pi*d),float))

def scan():
    """Сравнить расщепления при 3500 Э. Общие поля такие же, как у круглого диска."""
    rows=[]
    for stretch in [1.,1.01,1.03,1.06,1.10]:
        disk=Ellipse(grid_side=97,alpha=0)
        disk.stretch=stretch
        blocks=parity_blocks(disk,1,18)
        x,y,a,b=blocks
        iy,ix=np.nonzero(disk.grid.mask)
        for name in ['base','photo','g34_30','g42_36','g38_34','square']:
            geo=GEO.get(name,GEO['photo'])
            _,_,u,g=predict(name,FOLDS['all'])
            ext,gw=warm_field(solver(name,CONFIG),np.array([[P0]]),geo)
            if name=='base':
                ext=ext+gw
                gw=gw*0
            for sign in ([1,-1] if stretch!=1 and name!='base' else [1]):
                tx=disk.grid.coord_m[ix]*stretch*1e3
                ty=disk.grid.coord_m[iy]/stretch*1e3
                dims=geo if sign==1 else (geo[1],geo[0],geo[2])
                rel=prism(tx,ty,.01274,dims)[2]/prism(0.,0.,.01274,dims)[2]-1
                A=block_diag(x.T@(rel[:,None]*x),y.T@(rel[:,None]*y))
                splits=[]
                for p,U,gg in [(P0,u,g),(P0*WARM,ext+gw,gw)]:
                    f=positive((x,y,p*a+gg[0,3]*A,p*b+gg[0,3]*A),U[0,3]-p)
                    splits.append(f[1]-f[0])
                rows.append(dict(name=name,stretch=stretch**sign,axis_ratio=stretch**(2*sign),
                             cold=splits[0],warm=splits[1]))
        save('ellipse.csv',rows)
if __name__=='__main__':
    scan()
