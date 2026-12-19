"""Прогноз второй холодной записи и проверка численного состояния цепей."""
import numpy as np
from scipy.optimize import least_squares
from diagnostics import load,ROOT
from scipy.optimize import lsq_linear

def spectrum(x,sample):
    """Восстановить передачу в дБ из одной записи цепи."""
    c,w,a=sample[8:].reshape(-1,4)[:,1:].T
    return sample[2]+sample[3]*x-np.nansum(a/(1+((x[:,None]-c)/w)**2),axis=1)

def compare(tag='A3500',name='pt'):
    """Сравнить прогноз по первой записи с независимой записью при том же поле."""
    from geom_invert import obs,H
    a,l,x,y,_=load(tag,name)
    assert tag[0]=='A'
    with np.load(ROOT/'inputs'/('B'+tag[1:]+'.npz')) as b:
        u,v=b['x'],b['y']
    # Прежние отстройки задают старт ТОЛЬКО для контроля с фиксированным числом.
    base=obs[list(H).index(int(tag[1:]))]
    assert np.isfinite(base).all()
    def model(f,b):
        centers=np.r_[0.,b[2:11]]
        widths,amps=b[11:].reshape(2,10)
        return b[0]+b[1]*f-(amps/(1+((f[:,None]-centers)/widths)**2)).sum(1)
    bounds=(np.r_[-np.inf,-np.inf,base-3,np.full(10,.6),np.zeros(10)],
            np.r_[np.inf,np.inf,base+3,np.full(10,6.),1.,np.full(9,.5)])
    def fit(w):
        p=np.r_[0.,0.,base,np.full(10,w),.64,np.full(9,.06)]
        return least_squares(lambda p:model(x,p)-y,p,bounds=bounds,max_nfev=500)
    best=min(map(fit,[1.,2.,4.]),key=lambda r:r.cost)
    assert best.success
    draws=a[:,::16].reshape(-1,a.shape[-1])
    err=np.array([np.sum((spectrum(x,r)-y)**2)-r[4] for r in draws[::20]])
    assert abs(err).max()<1e-8
    for side,f,raw in [('fit',x,y),('repeat',u,v)]:
        fixed=model(f,best.x)
        pred=np.mean([spectrum(f,r) for r in draws],axis=0)
        yield side,f,raw,fixed,pred

def rmse(e):
    return np.sqrt(np.mean(e**2))

if __name__=='__main__':
    for side,f,raw,fixed,pred in compare():
        for left,right in [(-12,230),(15,230),(73,88),(110,132),(140,162),(170,220)]:
            use=(f>=left)&(f<=right)
            print(side,left,right,*[round(rmse((raw-y)[use]),6) for y in (fixed,pred)])
