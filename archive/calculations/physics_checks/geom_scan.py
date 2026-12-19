"""Сохранять точки Соболя блоками, чтобы проверять накопление выборки."""
from geom_catalog import *

def scan(n,seed=861,power=12):
    cat=Catalog(n)
    q=qmc.Sobol(9,scramble=True,seed=seed).random_base2(power)
    start=time.time()
    for i,points in enumerate(np.split(q,len(q)//128)):
        file=ROOT/f'arrays/geos_{n}_{seed}_{i}.npz'
        if file.exists():continue
        f=cat.compute(points)
        np.savez(file,q=points,f=f)
        if i%4==0:print(n,i,round(time.time()-start,1),flush=True)

if __name__=='__main__':scan(*map(int,sys.argv[1:]))
