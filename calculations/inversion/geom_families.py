"""Оценить вероятности ведущих пар по совместным состояниям цепей при 3500 Э."""
from collections import defaultdict
import numpy as np
from geom_profiles import run
from geom_rj import LINES, ROOT, save

def families(count=64):
    """По узлам распределения параметров усреднить условные частоты назначений."""
    with np.load(ROOT/'arrays/rj_geom_0.8.npz') as data:
        nodes=data['node'].ravel()
        z=data['z'].reshape(-1,9)
    numbers=np.unique(z[z>0])
    ids,profiles=run(rj=True,numbers=numbers,sample_count=count,with_nodes=True)
    mass=defaultdict(float)
    order=nodes.argsort()
    for i,node in enumerate(ids):
        ix=order[np.searchsorted(nodes,node,sorter=order):np.searchsorted(nodes,node,side='right',sorter=order)]
        labels={p['z']:(p['order'],p['nodes']) for p in profiles if p['sample']==i}
        for name,col in zip(LINES,z[ix].T):
            for k,n in enumerate(np.bincount(col)):
                if n:
                    m,r=labels[k] if k else (-1,-1)
                    mass[name,m,r]+=n/len(ix)/count
    calibrate(mass,z)

def calibrate(mass,z):
    """Сохранить полную вероятность пропуска и оценить состав назначенной части."""
    rows=[]
    for j,name in enumerate(LINES):
        skip=np.mean(z[:,j]==0)
        factor=(1-skip)/(1-mass[name,-1,-1])
        for key in list(mass):
            if key[0]==name:
                mass[key]=skip if key[1]==-1 else mass[key]*factor
        group=[dict(line=j,m=m,n=r,prob=p) for (j,m,r),p in mass.items() if j==name]
        assert np.isclose(sum(row['prob'] for row in group),1)
        rows.extend(sorted(group,key=lambda a:-a['prob']))
    save('rj_families.csv',rows)

if __name__=='__main__':
    families()
