"""Маргинализация по P и взаимно однозначным назначениям для каждой геометрии."""
from geom_catalog import *
from inputs import tracks,Y,labels
from math import comb,perm
from ctypes import CDLL,c_int,c_void_p
from scipy.optimize import linear_sum_assignment
import os
from functools import lru_cache
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path

@lru_cache(maxsize=1)
def library():
    """В терминале используем библиотеку скрипта, в ноутбуке собираем её при первом расчёте."""
    if 'YIG_SUM' in os.environ:
        dll=CDLL(os.environ['YIG_SUM'])
    else:
        with TemporaryDirectory() as folder:
            so=Path(folder)/'scores.so'
            subprocess.run(['g++','-O3','-fPIC','-shared',ROOT/'geom_sum.cpp','-o',so],check=True)
            dll=CDLL(str(so))
    dll.scores.argtypes=[c_int]+5*[c_void_p]
    dll.compute.argtypes=[c_int]+3*[c_void_p]
    dll.scores.restype=dll.compute.restype=None
    return dll

a=np.load(ROOT/'arrays/weak_spectra.npz')
obs=np.c_[Y[:,:6],tracks(a['f'],a['y'],.015)]
prior=np.array([1/(10*comb(9,k)*perm(40,k)) for k in range(10)])

# Прямая b0 + b1 H. Независимы её значение при 3500 Э и наклон.
LINE_COV=np.diag([75.**2,0.])+0.015**2*np.outer([-3500.,1.],[-3500.,1.])

def line_scores(d,sigma,mask=H>0):
    """Вернуть логарифмы отношений правдоподобия до суммирования по назначениям."""
    d=np.ascontiguousarray(d,dtype=float)
    w=np.zeros((len(d),9,40))
    response=np.ascontiguousarray(np.nan_to_num(obs.T))
    wh=np.zeros((9,30,30))
    alt=np.zeros(9)
    for j,col in enumerate(obs.T):
        ok=np.isfinite(col)&mask
        h,y=H[ok],col[ok]
        if not len(h):alt[j]=-100;continue
        cov=.1**2*np.eye(len(h))+sigma**2*np.exp(-abs(h[:,None]-h)/200)
        X=np.c_[np.ones(len(h)),h]
        null=cov+X@LINE_COV@X.T
        alt[j]=.5*((y-115)@np.linalg.solve(null,y-115)+np.linalg.slogdet(null)[1]-np.linalg.slogdet(cov)[1])
        wh[j][np.ix_(ok,ok)]=np.linalg.inv(np.linalg.cholesky(cov))
    library().scores(len(d),d.ctypes.data,response.ctypes.data,wh.ctypes.data,alt.ctypes.data,w.ctypes.data)
    return w

def evaluate(d,sigma,mask=H>0):
    """Интегрировать по неповторяющимся номерам при известном наборе параметров."""
    w=line_scores(d,sigma,mask)
    out=np.zeros((len(d),361))
    library().compute(len(d),w.ctypes.data,prior.ctypes.data,out.ctypes.data)
    assert np.isfinite(out).all() and out[:,0].min()>0
    return out

def integrate(q,f,step=20):
    """Равные веса узлов P, тот же приор, что в таблице nine_lines."""
    p=np.arange(5800.,8201.,step)
    data=predict(f,p)
    results={}
    for s in [.8,1.6]:
        a=evaluate(data.reshape(-1,30,40),s).reshape(len(q),len(p),361)
        results[str(s)]=a.sum(1)/len(p)
        results['p'+str(s)]=a[:,:,0]/len(p)
    return dict(q=q,axis=p,**results)

def compute(n,seed=861,num=64):
    start=time.time()
    for i in range(num):
        file=ROOT/f'arrays/geos_{n}_{seed}_{i}.npz'
        dst=ROOT/f'arrays/geow_{n}_{seed}_{i}.npz'
        while not file.exists():time.sleep(2)
        with np.load(file) as s:
            check_alpha(s)
            res=integrate(s['q'],s['f'])
        np.savez(dst,**res)
        if i%4==0:print(n,i,time.time()-start,flush=True)
if __name__=='__main__':compute(*map(int,sys.argv[1:]))
