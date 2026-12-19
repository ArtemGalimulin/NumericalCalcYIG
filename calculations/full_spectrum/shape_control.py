"""Сравнить на повторе старое число компонент и новую модель, проверяя роль асимметрии."""
import numpy as np
from scipy.optimize import least_squares
from validate import compare,rmse
from diagnostics import load

def fit_shape(x,y,start,asymmetric):
    """Фиксировать число линий, заново оценить параметры по A. На B не подгоняем."""
    n=len(start)
    def model(f,b):
        raw=b[2:].reshape(-1,n)
        c,w,a=raw[:3]
        t=(f[:,None]-c)/w
        D=raw[3] if asymmetric else 0
        return b[0]+b[1]*f+((-a+D*t)/(1+t*t)).sum(1)
    lo,hi=start-3,start+3
    lo[0]=hi[0]=0
    lo[0]-=1e-8;hi[0]+=1e-8
    middle=(start[1:]+start[:-1])/2
    lo[1:]=np.maximum(lo[1:],middle)
    hi[:-1]=np.minimum(hi[:-1],middle)
    lower=np.r_[-np.inf,-np.inf,lo,np.full(n,.6),np.zeros(n)]
    upper=np.r_[np.inf,np.inf,hi,np.full(n,6.),1.,np.full(n-1,.5)]
    if asymmetric:
        lower=np.r_[lower,np.full(n,-.2)]
        upper=np.r_[upper,np.full(n,.2)]
    def fit(w):
        p=np.r_[0.,0.,start,np.full(n,w),.64,np.full(n-1,.06)]
        if asymmetric:p=np.r_[p,np.zeros(n)]
        return least_squares(lambda p:model(x,p)-y,p,bounds=(lower,upper),max_nfev=500)
    best=min(map(fit,[1.5,3.]),key=lambda r:r.cost)
    assert best.success
    return lambda f:model(f,best.x)

def control(name='pt'):
    """Проверить несколько объяснений тех же провалов без переоценки на второй записи."""
    from geom_invert import H,obs
    (_,x,y,_,_),(_,u,v,base,rj)=list(compare(name=name))
    original=np.r_[0,obs[list(H).index(3500)]]
    scores={'9, симм.':base,'9, асимм.':fit_shape(x,y,original,True)(u),'RJMCMC':rj}
    for centers in [[79.2],[125.5],[151.3,156.],[156.]]:
        fs=np.sort(np.r_[original,centers])
        scores['+ '+', '.join(map(str,centers))]=fit_shape(x,y,fs,True)(u)
    return u,v,scores

if __name__=='__main__':
    u,v,scores=control()
    for key,p in scores.items():
        print(key,[round(1000*rmse((v-p)[(u>=l)&(u<r)]),3) for l,r in [(-12,230),(15,230),(73,88),(110,132),(140,162),(170,220)]])
