"""Проверка относительно расчёта без ускорения, на тех же параметрах."""
from geom_catalog import *
from cold_fit import direct,Table

def check(n):
    cat=Catalog(n)
    q=np.tile((REF-LO)/(HI-LO),(5,1))
    q=np.c_[q,np.array([.08,.22,.33,.41,.5])/.54]
    f=cat.compute(q)
    d=predict(f,np.array([6280.]))[:,0]
    if n==193:
        real=np.array([direct(Table(n,'z'),F/6280,c*.54)[0]*6280 for c in q[:,-1]])
    else:
        real=np.load(ROOT/f'arrays/conv_{n}_40_72.npz')['d'][None,:,1:]
        d=d[3:4]
    diff=d[:,:,:25]-real[:,:,:25]
    print(n,'reference rms, max',np.mean(diff**2)**.5,abs(diff).max(),flush=True)
    print('3500',diff[:,3,[0,1,3,6,7,10,15,18,22]].round(3))
if __name__=='__main__':check(int(sys.argv[1]))
