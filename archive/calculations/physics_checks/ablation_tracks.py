"""Калибровка только по B1 и прослеживание двадцати различных решений по вектору."""
import sys
import time
import numpy as np
from scipy.optimize import linear_sum_assignment
from ablation_disk import Table,CENTER,ROOT,frequencies,ANGLES
from compare import H,F,F10,line,FOLDS,P0,mggg,nz,GAMMA,rms
from ablation_disk import dimensions,PREFIX

N=nz(dimensions()[:3])
WARM=1-23.e-6*10**1.5-1.08e-7*10**2.5
GT=GAMMA*1e4
ANCHOR=list(H).index(3500)
COUNT=21
# Два значения насыщения по краям для проверки переноса параметров.
CONSTANTS={'nom':(P0,GT),'M-':(.98*P0,GT),'M+':(1.02*P0,GT),
           'g-':(.2495*27500.,27500.),'g+':(.2495*29300.,29300.),
           'min':(6400.,GT),'max':(7600.,GT)}

def name(ggg,angle):
    """Название каждого из четырёх вариантов."""
    return ('ggg' if ggg else 'bare')+('_'+angle if angle!='z' else '')

def trackfile(side,angle):
    return ROOT/'arrays'/f'{PREFIX}branches_{side}_{angle}.npz'

def fast_first(tab):
    """Интерполяция только для калибровки. Проверяется диагонализацией вне узлов."""
    l,m=np.meshgrid(tab.t,tab.m,indexing='ij')
    a=1+np.exp(l)
    fields=tab.matrices(a.ravel(),m.ravel())
    f=np.array([frequencies((k,0,None),0.,0.,1)[0] for k in fields])
    delta=f.reshape(a.shape)-a+1
    def function(p,x,g):
        t=(x+CENTER*g)/p-1
        b=g/p
        assert t.min()>.12299 and t.max()<.966 and b.min()>=0 and b.max()<=1.09,(t.min(),t.max(),b.min(),b.max())
        return p*(t+np.einsum('ij,jk,ik->i',tab.w[0](np.log(t)),delta,tab.w[1](b)))
    return function

def calibrate(first,P,gt,ggg):
    """Для каждого поля восстановить однородное поле X и момент ГГГ G из первых линий."""
    zeros=np.zeros_like(F)
    if not ggg:
        x=F+P
        for _ in range(10):
            x=x+F-first(P,x,zeros)
        assert np.max(abs(F-first(P,x,zeros)))<.001
        return x,zeros,zeros
    x=F10+P*WARM-150.
    for _ in range(12):
        warm=mggg(x/gt,10,N)*gt
        x=x+F10-first(P*WARM,x,warm)
    assert np.max(abs(F10-first(P*WARM,x,warm)))<.001
    g=warm+(F-F10)/CENTER
    for _ in range(14):
        g=g+(F-first(P,x,g))/CENTER
    assert np.max(abs(F-first(P,x,g)))<.001
    assert np.min(x-N*g)>0
    return x,g,warm

def follow(k,p,ref=None):
    """В 3500 Э нумеруем по частоте. Дальше максимизируем сумму перекрытий соседних профилей."""
    count=COUNT+5
    ranks=np.zeros((len(H),count),int)
    values=np.empty_like(ranks,float)
    overlap=np.ones_like(values)
    anchor=None
    for direction in (1,-1):
        previous=ref if direction==1 else anchor
        start=ANCHOR if direction==1 else ANCHOR-1
        for i in range(start,len(H) if direction==1 else -1,direction):
            f,v=frequencies((k[i],0,None),0.,0.,count,True)
            v=v/np.linalg.norm(v,axis=0)
            if previous is None:
                ids=np.arange(count)
            else:
                mass=abs(previous.conj().T@v)**2
                ids=linear_sum_assignment(-mass)[1]
                overlap[i]=mass[np.arange(count),ids]
            values[i]=p*f[ids]
            ranks[i]=ids
            previous=v[:,ids]
            if i==ANCHOR:anchor=previous
    assert (ranks[:,0]==0).all()
    return values[:,:COUNT],ranks[:,:COUNT],overlap[:,:COUNT],anchor

def solve_cases(side,angle,keys):
    """Заново провести калибровку при каждом изменении магнитных параметров."""
    tab=Table(side,angle)
    first=fast_first(tab)
    result={};start=time.monotonic()
    for ggg in [False,True]:
        ref=None
        for key in keys:
            p,gt=CONSTANTS[key]
            x,g,w=calibrate(first,p,gt,ggg)
            prefix=str(int(ggg))+'_'+key
            result[prefix+'_raw']=np.array([x,g,w])
            for block in ['all','low','high']:
                tr=FOLDS[block]
                xx,gg=line(np.array([x,g]),tr)
                matrices=tab.matrices((xx+CENTER*gg)/p,gg/p)
                f,order,overlap,v=follow(matrices,p,ref)
                if ref is None:ref=v
                label=prefix+'_'+block
                for item,arr in [('f',f),('order',order),('overlap',overlap),
                                  ('vec',v[:,:COUNT]),('field',np.array([xx,gg]))]:
                    result[label+'_'+item]=arr
            print(side,angle,ggg,key,round(time.monotonic()-start,1),np.round((f[3]-f[3,0])[:11],1),flush=True)
            np.savez_compressed(trackfile(side,angle),**result)

if __name__=='__main__':
    side=int(sys.argv[1])
    solve_cases(side,sys.argv[2],list(CONSTANTS) if len(sys.argv)>3 else ['nom'])
