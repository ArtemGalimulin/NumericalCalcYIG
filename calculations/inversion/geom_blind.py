"""Полностью убрать B2 из выбора параметров и оценить две первые моды на других полях."""
from geom_check import *

def blind(n):
    """Проверить прогноз отстроек и сохранить точки вне обучающего диапазона."""
    rows=[]
    predictions=[]
    cat=Catalog(n)
    for free in [False,True]:
        points=scan(n,free,True)
        for j in [0,7,8]:
            pt=points[j]
            mask=train[j]
            live=groups[j][2:]
            def test(x):
                q=np.r_[pt[:-2],x]
                p=5800+x[-1]*2400
                d=predict(cat.compute(q[None,:9]),np.array([p]))[0,0]
                cost=np.nansum((d[mask,None,:]-obs[mask][:,live,None])**2,axis=0)
                return cost[linear_sum_assignment(cost)].sum(),d
            fit=minimize(lambda x:test(x)[0],pt[-2:],method='L-BFGS-B',bounds=[(0,1)]*2)
            _,d=test(fit.x)
            valid=(~mask if j else mask)&np.isfinite(obs[:,0])
            if j:
                for i in np.flatnonzero(valid):
                    predictions.append(dict(free=int(free), field=H[i], lower=d[i,0], upper=d[i,1]))
            errors=d[valid,:2]-obs[valid,:2]
            nearest=np.argmin(abs(d[valid,None,:]-obs[valid,:2,None]),axis=2)
            rows.append(dict(free=int(free),test=['all','low','high'][j-6 if j else 0],N=len(errors),
                         lo=np.mean(errors[:,0]**2)**.5,hi=np.mean(errors[:,1]**2)**.5,
                         gap=np.mean(np.diff(errors,axis=1)**2)**.5,first=sum(nearest[:,0]==0),
                         second=sum(nearest[:,1]==1)))
            print(rows[-1],flush=True)
    save(f'geom_blind_{n}.csv',rows)
    save(f'geom_blind_fields_{n}.csv',predictions)
if __name__=='__main__':blind(321)
