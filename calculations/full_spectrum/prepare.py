"""Читаем две записи 20,5 мК без таблиц ветвей. Строим каталог отстроек."""
from yig_disk_solver import DEFAULT_ALPHA
from pathlib import Path
from tempfile import TemporaryDirectory
from shutil import copyfileobj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.stats import qmc
from scipy.optimize import least_squares
from yig_measurements import (COLD_TEST,COLD_TRAIN,ARCHIVE_PARTS,DATA_DIR,
                              extract_rar,field_index,load_run)

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'inputs'
FIELDS = [3450,3500,3550]
LOW,HIGH=5.,230.

def spectrum(run,h):
    """Опора — сильнейший провал, уточнённый одной лоренцевой линией."""
    i=field_index(run,h)
    f,y=run['frequency'][i],run['normalized'][i]
    f0=f[y.argmin()]
    keep=abs(f-f0)<7
    u=f[keep]-f0
    def error(p):
        b,s,c,w,a=p
        return b+s*u-a/(1+((u-c)/w)**2)-y[keep]
    b,s,c,w,a=least_squares(error,[0,0,0,1.5,.6],bounds=([-1,-1,-2,.2,0],[1,1,2,8,2])).x
    x=f-f0-c
    ok=(x>=-12)&(x<=HIGH)
    return x[ok],y[ok],f0+c

def catalog(first,n):
    """Независимые от прежней инверсии узлы геометрии, отклика и масштаба P."""
    # Порядок готовых узлов геометрии берём из архива прямого расчёта.
    blocks=ROOT.parent/'inversion'/'arrays'
    points=[]; freqs=[]
    scales=np.random.default_rng(572).uniform(5800,8200,n)
    for k in range(n//128):
        with np.load(blocks/f'geos_321_861_{k}.npz') as data:
            if float(data['alpha']) != DEFAULT_ALPHA:
                raise ValueError('Пересчитайте входные частоты с текущим α.')
            points.extend(data['q'])
            for a in data['f']:
                p=scales[len(freqs)]
                v=first/p
                assert a[0,0]<v<a[-1,0]
                freqs.append(p*CubicSpline(np.log(a[:,0]),a[:,1:]-a[:,:1])(np.log(v)))
    return np.array(freqs),np.column_stack([points,scales])

if __name__=='__main__':
    DATA.mkdir(exist_ok=True)
    with TemporaryDirectory() as d:
        path=Path(d)/'data.rar'
        with path.open('wb') as fp:
            for part in ARCHIVE_PARTS:
                with (DATA_DIR/part).open('rb') as f:copyfileobj(f,fp)
        extract_rar(path,d)
        for tag,name in zip('AB',[COLD_TRAIN,COLD_TEST]):
            run=load_run(Path(d)/name)
            for h in FIELDS:
                x,y,first=spectrum(run,h)
                pred,q=catalog(first,4096)
                sizes=((pred>=LOW)&(pred<=HIGH)).sum(1)
                print(tag,h,first,len(x),sizes.min(),sizes.max(),flush=True)
                np.savez_compressed(DATA/f'{tag}{h}.npz',alpha=DEFAULT_ALPHA,x=x,y=y,first=first,pred=pred,q=q)
