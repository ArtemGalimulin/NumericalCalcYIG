"""Проверка собственных векторов при выбранных по холодному проходу параметрах."""
import sys,csv
import numpy as np
from cold_fit import F,H,ROOT,Table,CENTER,fast_first,frequencies,save,PREFIX
from ablation_disk import problem
from profiles import decompose
from scipy.optimize import linear_sum_assignment

def run(side):
    """Сравнить каталог и прямую диагонализацию, отследить профиль при изменении поля."""
    disk,W,calc=problem(side)
    tab=Table(side,'z')
    first=fast_first(tab)
    with open(ROOT/'results'/f'{PREFIX}mono_{side}.csv') as fp:
        rows=[r for r in csv.DictReader(fp) if r['excluded']=='all']
    results=[];pics={}
    for row in rows:
        block=row['block']
        p,c=float(row['p']),float(row['c'])
        v=F/p
        x=(1+v)/(1+CENTER*c)
        for _ in range(7):x+=(v-first(1.,x,c*x))/(1+CENTER*c)
        prev=None;overlap=[]
        for i,k in enumerate(tab.matrices(x*(1+CENTER*c),c*x)):
            f,vec=frequencies((k,0,None),0.,0.,40,True)
            vec/=np.linalg.norm(vec,axis=0)
            if prev is not None:overlap.append(abs(np.sum(prev.conj()*vec,axis=0))**2)
            prev=vec
        for i in [3]:
            k,E,eq,field=calc(x[i]*(1+CENTER*c),c*x[i],'z',True)
            f,V=frequencies((k,0,None),0.,0.,40,True)
            for j in range(1,28):
                q,b=np.split(V[:,j],2)
                profile=np.einsum('ain,in->na',E[:2],np.stack([W@q,W@b]))
                info,grid=decompose(disk,profile)
                results.append(dict(block=block,rank=j,offset=p*(f[j]-f[0]),overlap=min(np.array(overlap)[:,j]),**info))
                if block=='all':pics[str(j)]=grid
        print(block,flush=True)
    save(f'{PREFIX}mono_modes_{side}.csv',results)
    np.savez_compressed(ROOT/'arrays'/f'{PREFIX}coldpics_{side}.npz',**pics)
if __name__=='__main__':run(int(sys.argv[1]))
