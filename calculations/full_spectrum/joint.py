"""Совместная проверка 30 полей одного прохода. Один образец, разные наборы линий."""
from yig_disk_solver import DEFAULT_ALPHA
import ctypes as ct
from experiment import ROOT, np, ThreadPoolExecutor, tempfile, subprocess, Path

def run_all(burn=40000,steps=100000,thin=200,cap=18,block=False):
    """Запустить четыре независимые цепи для произведения правдоподобий по полям."""
    with np.load(ROOT/'inputs/all.npz') as data:
        if float(data['alpha']) != DEFAULT_ALPHA:
            raise ValueError('Пересчитайте входные частоты с текущим α.')
        offsets,x,y,pred,fields,q=[np.ascontiguousarray(data[t]) for t in ('offsets','x','y','pred','fields','q')]
    assert np.all(np.diff(pred,axis=2)>=0) and pred.min()>5
    with tempfile.TemporaryDirectory() as tmp:
        so=Path(tmp)/'many.so'
        subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared',ROOT/'joint.cpp','-o',so],check=True)
        lib=ct.CDLL(str(so))
    I,D,V=ct.c_int,ct.c_double,ct.c_void_p
    lib.multi.argtypes=[I,V,I,I,V,V,V,D,D,I,I,I,I,I,I,V]
    lib.multi.restype=None
    def one(i):
        a=np.full((steps//thin,len(fields),8+4*(cap+1)),np.nan)
        lib.multi(len(fields),offsets.ctypes.data,len(q),cap,x.ctypes.data,y.ctypes.data,pred.ctypes.data,
                  .005,1.02,5871+308*i,[0,4,10,18][i],burn,steps,thin,int(block),a.ctypes.data)
        assert np.all(a[:,:,0]==a[:,:1,0])
        print(i,len(np.unique(a[:,:,0])),a[-1,0,7],np.round(a[:,:,1].mean(0),1),flush=True)
        return a
    with ThreadPoolExecutor(4) as pool:
        a=np.stack(list(pool.map(one,range(4))))
    out=ROOT/'joint'
    out.mkdir(exist_ok=True)
    np.savez_compressed(out/('block.npz' if block else 'states.npz'),alpha=DEFAULT_ALPHA,samples=a,fields=fields,burn=burn,steps=steps,thin=thin,cap=cap)
if __name__=='__main__':
    run_all()
    run_all(block=True)
