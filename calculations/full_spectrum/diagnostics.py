"""Вероятность присутствия по состояниям всех цепей. Никаких окон в правдоподобии."""
import numpy as np
from pathlib import Path
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d
from scipy.stats import rankdata,norm

ROOT=Path(__file__).resolve().parent

def load(tag='A3500',name='main'):
    """Загрузить исходный спектр и сохранённые состояния."""
    with np.load(ROOT/'inputs'/f'{tag}.npz') as raw,np.load(ROOT/'chains'/f'{tag}_{name}.npz') as result:
        if float(raw['alpha']) != float(result['alpha']):
            raise ValueError('У каталога и цепи разные коэффициенты Гильберта.')
        a=result['samples']
        lines=a[:,:,8:].reshape(*a.shape[:2],-1,4)
        return a,lines,raw['x'],raw['y'],raw['q'][a[:,:,0].astype(int)]

def rhat(t):
    """Ранговая split R-hat с дополнительным сравнением разбросов."""
    def measure(v):
        w=norm.ppf((rankdata(v)-.375)/(v.size+.25)).reshape(2*len(t),-1)
        n=w.shape[1];var=w.var(1,ddof=1).mean()
        return np.sqrt(1-1/n+w.mean(1).var(ddof=1)/var) if var>0 else np.nan
    return max(measure(t),measure(abs(t-np.median(t))))

def candidates(lines):
    """Найти максимумы плотности центров после расчёта, ширина сглаживания 0,45 МГц."""
    counts,edges=np.histogram(lines[:,:,1:,1],bins=np.arange(5,230.1,.1))
    density=gaussian_filter1d(counts/np.prod(lines.shape[:2])/.1,4.5)
    peaks=find_peaks(density,prominence=.035,distance=28)[0]
    return edges[peaks]+.05

def events(lines,centers,delta=1.35):
    """Посчитать событие наличия линии в каждом интервале и номер ближайшей к его центру."""
    z,c,w,a=np.moveaxis(lines[:,:,1:],-1,0)
    for center in centers:
        dist=np.nan_to_num(abs(c-center),nan=np.inf)
        hit=(dist<=delta).any(axis=2)
        def select(v):
            return np.take_along_axis(v,dist.argmin(2)[:,:,None],axis=2)[:,:,0][hit]
        if not hit.any():continue
        freq=np.bincount(select(z).astype(int))
        yield dict(center=center,p=hit.mean(),minp=hit.mean(1).min(),maxp=hit.mean(1).max(),
                   multiple=((dist<=delta).sum(2)>1).mean(),z=freq.argmax(),joint=freq.max()/hit.size,
                   median=np.median(select(c)),depth=np.median(select(a)),width=np.median(select(w)))

if __name__=='__main__':
    for file in sorted((ROOT/'chains').glob('*.npz')):
        t,name=file.stem.split('_')
        a,l,x,y,q=load(t,name)
        print(file.stem,np.mean(a[:,:,1]),np.round([rhat(v) for v in [a[:,:,1],a[:,:,4],q[:,:,-1],q[:,:,8]]] ,3))
        if t=='A3500' and name=='main':
            for row in events(l,candidates(l)):
                print(' '.join(f'{v:.3f}' for v in row.values()))
