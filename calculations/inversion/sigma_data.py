"""Оценка ошибок по повтору, отложенным полям и полному правдоподобию."""
import csv
import numpy as np
from scipy.optimize import minimize
from geom_invert import LINE_COV, H,obs,ROOT,save,library,prior,predict
from geom_rj import LINES

def read(name):
    with open(ROOT/'tables'/name) as f:return list(csv.DictReader(f))

def rms(x):
    return np.sqrt(np.mean(np.square(x)))

def estimates():
    """Вычесть измерительную дисперсию из среднеквадратичной ошибки прогноза."""
    repeat=read('sigma_repeat.csv')
    tests=read('geom_test_321_1.csv')
    groups={};rows=[]
    for j,key in enumerate(LINES):
        diff=np.array([float(r['diff']) for r in repeat if r['line']==key])
        name=key if j<6 else ['L176','L188','L206'][j-6]
        noise=rms(diff)/np.sqrt(2)
        row=dict(line=key,pairs=len(diff),noise=noise,robust=np.median(abs(diff))/.67449/np.sqrt(2))
        for lo,hi,label in [(1,6,'short'),(7,8,'long')]:
            err=[]
            for fold in range(lo,hi+1):
                a=np.array([[float(r['H']),float(r['err'])] for r in tests if int(r['fold'])==fold and r['line']==name])
                if len(a):
                    err.extend(a[:,1])
                    groups[j,fold]=a
            row[label]=rms(err) if err else np.nan
            row['model_'+label]=np.sqrt(max(row[label]**2-noise**2,0))
        rows.append(row)
    save('sigma_estimates.csv',rows)
    return rows,groups

def cov(h,s,l,t):
    return t*t*np.eye(len(h))+s*s*np.exp(-abs(h[:,None]-h)/l)

def score(groups,t,subset,split):
    """Совместная гауссова оценка внутри каждого проверочного блока."""
    blocks=[(a[:,0],a[:,1],t[j]) for (j,k),a in groups.items() if j in subset and (k<=6)==split]
    def loss(x):
        s,l=np.exp(x)
        total=0.
        for h,e,u in blocks:
            c=cov(h,s,l,u)
            total+=.5*(np.linalg.slogdet(c)[1]+e@np.linalg.solve(c,e))
        return total
    fit=minimize(loss,np.log([1,300]),bounds=np.log([[.01,10],[1,1e5]]))
    return np.exp(fit.x)

def evidence(d,t,s,l):
    """Интегрировать назначения с полной нормировкой, включая вес всех пропусков."""
    wh=np.zeros((9,30,30));alt=np.zeros(9);base=0
    for j,col in enumerate(obs.T):
        ok=np.isfinite(col)
        h,y=H[ok],col[ok]
        c=cov(h,s,l,t[j])
        X=np.c_[np.ones(len(h)),h]
        null=c+X@LINE_COV@X.T
        b=(y-115)@np.linalg.solve(null,y-115)+np.linalg.slogdet(null)[1]
        base-=.5*(b+len(y)*np.log(2*np.pi))
        alt[j]=.5*(b-np.linalg.slogdet(c)[1])
        wh[j][np.ix_(ok,ok)]=np.linalg.inv(np.linalg.cholesky(c))
    y=np.ascontiguousarray(np.nan_to_num(obs.T))
    w=np.zeros((len(d),9,40))
    library().scores(len(d),d.ctypes.data,y.ctypes.data,wh.ctypes.data,alt.ctypes.data,w.ctypes.data)
    out=np.zeros((len(d),361))
    library().compute(len(d),w.ctypes.data,prior.ctypes.data,out.ctypes.data)
    a=out.sum(0)
    assert np.isfinite(a).all()
    return base+np.log(a[0]/len(d)),a[1:].reshape(9,40)/a[0]

def sample(blocks,step):
    data=[]
    for i in blocks:
        with np.load(ROOT/f'arrays/geos_321_861_{i}.npz') as b:
            data.append(predict(b['f'],np.arange(5800.,8201.,step)))
    return np.ascontiguousarray(np.vstack(data).reshape(-1,30,40),dtype=float)

if __name__=='__main__':
    rows,groups=estimates()
    for r in rows:print(r['line'],np.round(list(r.values())[1:],3))
    for mode in ('noise','robust','constant'):
        t=np.array([r.get(mode,.1) for r in rows])
        for js in (range(9),range(6),range(2)):
            for split in (True,False):
                a=[(e,t[j]) for (j,k),v in groups.items() if j in js and (k<=6)==split for e in v[:,1]]
                e,u=np.array(a).T
                print(mode,len(js),split,len(e),round(rms(e),3),round(np.sqrt(np.mean(e**2-u**2)),3),score(groups,t,js,split).round(2),flush=True)
    data=sample(range(2),40)
    grid=[]
    for mode in ('noise',):
        t=np.array([r.get(mode,.1) for r in rows])
        for l in [10,25,50,100,200,400,800,1600]:
            block=[]
            for s in [.2,.35,.5,.65,.8,1.,1.2,1.4]:
                ll,m=evidence(data,t,s,l)
                block.append(dict(mode=mode,length=l,sigma=s,loglike=ll,lower=m[0,0],upper=m[1,1]))
            grid.extend(block)
            print(max(block,key=lambda r:r['loglike']),flush=True)
        save('sigma_pilot.csv',grid)
    t=np.array([r['noise'] for r in rows])
    for i in range(1,7):
        print('Без блока',i,score({k:v for k,v in groups.items() if k[1]!=i},t,range(9),True))
