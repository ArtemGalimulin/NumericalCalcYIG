"""Независимые цепи для одного спектра с произвольным числом линий."""
from yig_disk_solver import DEFAULT_ALPHA
import ctypes as ct
from pathlib import Path
import tempfile, subprocess
import numpy as np
from concurrent.futures import ThreadPoolExecutor

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'chains'
OUT.mkdir(exist_ok=True)
_lib=None

def compile_sampler():
    """Собрать численное ядро во временной папке."""
    global _lib
    with tempfile.TemporaryDirectory() as tmp:
        so=Path(tmp)/'rj.so'
        subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared',ROOT/'sampler.cpp','-o',so],check=True)
        _lib=ct.CDLL(str(so))
    _lib.chain.argtypes=[ct.c_int]*3+[ct.c_void_p]*3+[ct.c_double]*3+[ct.c_int]*6+[ct.c_void_p]*2
    _lib.chain.restype=None

def run(tag='A3500',name='main',noise=.005,tau=1.02,cap=18,burn=60000,steps=160000,thin=50,amax=.5,m=4096,replicas=1):
    """Запустить четыре цепи с разными числами начальных линий."""
    if _lib is None:compile_sampler()
    with np.load(ROOT/'inputs'/f'{tag}.npz') as raw:
        if float(raw['alpha']) != DEFAULT_ALPHA:
            raise ValueError('Пересчитайте входные частоты с текущим α.')
        x,y,pred=map(np.ascontiguousarray,(raw['x'],raw['y'],raw['pred'][:m]))
    assert steps%thin==0 and 0<cap<=40 and 0<m<=len(pred) and noise>0 and tau>=0
    assert np.all(np.diff(pred,axis=1)>=0) and pred.min()>5
    swaps=np.zeros((4,replicas-1,2))
    def single(i):
        a=np.full((steps//thin,8+4*(cap+1)),np.nan)
        _lib.chain(len(x),m,cap,x.ctypes.data,y.ctypes.data,pred.ctypes.data,noise,tau,amax,3577+991*i,[0,4,10,18][i],burn,steps,thin,replicas,a.ctypes.data,swaps[i].ctypes.data)
        return a
    with ThreadPoolExecutor(4) as pool:
        a=np.stack(list(pool.map(single,range(4))))
    z=a[:,:,8:].reshape(4,len(a[0]),-1,4)
    for t,b in zip(a,z):
        print(tag,name,t[:,1].mean().round(2),np.sqrt(t[:,4].mean()/len(x)).round(5),t[-1,5:8],np.sort(b[-1,:,1][np.isfinite(b[-1,:,1])]).round(2),flush=True)
    np.savez_compressed(OUT/f'{tag}_{name}.npz',alpha=DEFAULT_ALPHA,samples=a,swaps=swaps,noise=noise,tau=tau,cap=cap,burn=burn,steps=steps,thin=thin,amax=amax,m=m)
    return a

if __name__=='__main__':run()
