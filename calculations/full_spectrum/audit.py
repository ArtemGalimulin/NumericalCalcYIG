"""Проверки правил прыжков и согласованности сохранённых состояний."""
import numpy as np
from diagnostics import load, ROOT
from experiment import run
from validate import spectrum

def verify_files():
    """Проверить ограничения в каждом состоянии, выборочно пересчитать остатки с нуля."""
    for f in (ROOT/'chains').glob('*.npz'):
        tag,name=f.stem.split('_')
        a,l,x,y,_=load(tag,name)
        with np.load(f) as raw:
            cap=int(raw['cap'])
            free=raw['tau']==0
            maximum=float(raw['amax'])
        z,c,w,d=l.transpose(3,0,1,2)
        assert np.all(z[:,:,0]==0) and np.all(c[:,:,0]==0)
        assert np.all(np.sum(z>0,axis=2)==a[:,:,1]) and a[:,:,1].max()<=cap
        assert not np.any(np.diff(np.sort(z,axis=2),axis=2)==0)
        assert np.nanmin(w)>=.6 and np.nanmax(w)<=6 and np.nanmin(d)>=0
        assert np.nanmax(d[:,:,1:])<=maximum and np.nanmax(d[:,:,0])<=1
        assert np.nanmin(c[:,:,1:])>=5 and np.nanmax(c)<=230
        if not free:
            catalog=np.load(ROOT/'inputs'/f'{tag}.npz')['pred']
            i,j,k=np.where(z>0)
            ref=catalog[a[i,j,0].astype(int),z[i,j,k].astype(int)-1]
            assert (ref<=230).all() and (ref>=5).all()
        for row in a[:,::100].reshape(-1,a.shape[-1]):
            assert abs(np.sum((spectrum(x,row)-y)**2)-row[4])<1e-8
        print('OK',f.name)

def check_prior():
    """При почти нулевых глубинах дополнительных линий их число должно иметь плоское распределение."""
    a=run(name='prior',cap=10,noise=.005,amax=.0000001,burn=5000,steps=100000,thin=10,m=1)
    p=np.bincount(a[:,:,1].astype(int).ravel(),minlength=11)/(4*a.shape[1])
    print('K',p)
    assert np.max(abs(p-1/11))<.015

if __name__=='__main__':
    check_prior()
    verify_files()
