"""Сопоставить девять ветвей на обучении, перенести параметры и номера на другие поля."""
import numpy as np
from geom_invert import *
import csv
from scipy.optimize import minimize
fields=np.arange(30)
windows=[np.array([],int),*np.split(fields,[5,10,16,21,26]),fields[:16],fields[16:]]
train=[~np.isin(fields,r) for r in windows]
# Для прогноза по верхней половине нет наблюдений B4−. Оцениваем только общие ветви.
groups=[np.flatnonzero(np.any(np.isfinite(obs[m]),0)) for m in train]
def common(n):
    q=np.tile((REF-LO)/(HI-LO),(109,1))
    q=np.c_[q,np.linspace(0,1,109)]
    return q,Catalog(n).compute(q)

def predict_block(f,p):
    return predict(f,p).reshape(-1,len(F),40)

def scan(n,variable,drop=False):
    """Поиск минимума на дискретных узлах с последующим непрерывным уточнением."""
    p=np.arange(5800.,8201.,40.)
    best=[np.inf]*len(train)
    points=[None]*len(train)
    for i in range(64 if variable else 1):
        if variable:
            data=np.load(ROOT/f'arrays/geos_{n}_861_{i}.npz')
            check_alpha(data)
            q,f=data['q'],data['f']
        else:q,f=common(n)
        d=predict_block(f,p)
        # Суммы квадратов по шести непересекающимся диапазонам.
        cost=[]
        for win in windows[1:7]:
            ok=np.isfinite(obs[win]).T.astype(float)
            y=np.nan_to_num(obs[win]).T
            u=d[:,win]
            cost.append(ok@(u*u)-2*y@u+(y*y).sum(1)[None,:,None])
        full=sum(cost)
        for j,m in enumerate(train):
            c=full if j==0 else full-cost[j-1] if j<=6 else sum(cost[3:]) if j==7 else sum(cost[:3])
            if drop and j not in (0,7,8):continue
            live=groups[j][2:] if drop else groups[j]
            lower=c[:,live].min(2).sum(1)
            for t in np.argsort(lower):
                if lower[t]>=best[j]:break
                u=c[t,live]
                rows,z=linear_sum_assignment(u)
                score=u[rows,z].sum()
                if score<best[j]:
                    best[j]=score
                    points[j]=np.r_[q[t//len(p)],(p[t%len(p)]-5800)/2400]
        if i%8==0:print(n,variable,i,np.round(best,1),flush=True)
    if drop:return points
    np.save(ROOT/f'arrays/geobest_{n}_{int(variable)}.npy',points)
    return points

def result(n,variable,points):
    rows=[];tests=[]
    model=Catalog(n)
    for j,(pt,mask,live) in enumerate(zip(points,train,groups)):
        def solve(x):
            q=pt.copy()
            q[-len(x):]=x
            p=5800+2400*q[-1]
            d=predict(model.compute(q[None,:9]),np.array([p]))[0,0]
            y=obs[:,live]
            cost=np.nansum((d[mask,None,:]-y[mask,:,None])**2,axis=0)
            _,z=linear_sum_assignment(cost)
            e=d[:,z]-y
            return np.nansum(e[mask]**2),z,e,q,d
        start=pt if variable else pt[-2:]
        val,z,e,q,d=solve(start)
        # Уточнение только масштабов P и c при каждом выбранном контуре.
        def objective(x):
            return solve(x)[0]
        fit=minimize(objective,pt[-2:],method='L-BFGS-B',bounds=[(0,1)]*2,options={'maxiter':18})
        if fit.fun<val:val,z,e,q,d=solve(fit.x)
        test=~mask if j else mask
        row=dict(n=n,free=int(variable),fold=j,train=np.nanmean(e[mask]**2)**.5,
                 test=np.nanmean(e[test]**2)**.5,ids=' '.join(map(str,z+1)),
                 P=5800+2400*q[-1],c=q[-2]*.54,**dict(zip(NAMES,LO+(HI-LO)*q[:8])))
        rows.append(row)
        for t in np.flatnonzero(test):
            for b,k in enumerate(live):
                if np.isfinite(e[t,b]):
                    tests.append(dict(free=int(variable),fold=j,H=H[t],line=labels[k],z=z[b]+1,err=e[t,b]))
        print(row,flush=True)
    save(f'geom_fit_{n}_{int(variable)}.csv',rows)
    save(f'geom_test_{n}_{int(variable)}.csv',tests)
if __name__=='__main__':
    n=int(sys.argv[1])
    for variable in (False,True):
        result(n,variable,scan(n,variable))

