"""Вне табличной модели. Полная сетка для поля ГГГ и равновесия, тот же базис движения."""
from geom_catalog import *
import csv

def audit(n):
    solver=Reduced(n,n,36)
    model=Catalog(n)
    out=[]
    rows=list(csv.DictReader(open(ROOT/f'results/geom_fit_{n}_1.csv')))
    for fold,h in [(0,3500),(7,4000),(8,4850)]:
        row=rows[fold]
        p,c=float(row['P']),float(row['c'])
        g=np.array([float(row[k]) for k in NAMES])
        solver.geometry(g)
        i=list(H).index(h)
        q=np.r_[(g-LO)/(HI-LO),c/.54]
        s=model.compute(q[None,:])[0]
        uknots=1+.15*(.97/.15)**np.linspace(0,1,len(s))
        u=CubicSpline(s[:,0],uknots)(F[i]/p)/(1+c*field_scale(g))
        fast=predict(s[None,:,:],np.array([p]))[0,0,i]
        f=frequencies((solver.matrix(u,c),0,None),0.,0.,41)*p
        err=f[1:26]-f[0]-fast[:25]
        out.append(dict(n=n,fold=fold,H=h,anchor=f[0]-F[i],rms=np.mean(err**2)**.5,
                        max_abs=abs(err).max(),**{f'num{j+1}':v for j,v in enumerate(err)}))
        print(n,fold,h,f[0]-F[i],np.mean(err**2)**.5,abs(err).max(),flush=True)
        save(f'geom_audit_{n}.csv',out)
if __name__=='__main__':audit(int(sys.argv[1]))
