"""Одно измерение температуры. Момент ГГГ пропорционален полю в рабочем диапазоне."""
import os,sys
os.environ["YIG_COLD_ONLY"]="1"
import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import linear_sum_assignment
from ablation_disk import Table,CENTER,ROOT,PREFIX,frequencies
from ablation_tracks import fast_first
from compare import save,rms
data=np.load(ROOT/'arrays/one_cold.npz')
H,F,Y,raw,labels=(data[k] for k in ('H','F','Y','raw','labels'))
core=[0,1,2,4,5]
def direct(tab,v,c):
    """Фиксировать ν0=F, найти X/P и G/P=c X/P без тёплой опоры."""
    first=fast_first(tab)
    x=(1+v)/(1+CENTER*c)
    for _ in range(6):x+=(v-first(1.,x,c*x))/(1+CENTER*c)
    f=tab.solve(1.,x,c*x,41)
    return f[:,1:]-f[:,:1],x

def prepare(side):
    """Получить каталог по двум безразмерным параметрам. Номера по частоте."""
    tab=Table(side,'z')
    v=np.linspace(.18,.96,17)
    cs=np.linspace(0,.54,28)
    d=np.array([direct(tab,v,c)[0] for c in cs])
    np.savez(ROOT/'arrays'/f'{PREFIX}mono_{side}.npz',v=v,c=cs,d=d)

def catalog(side,anchor=F):
    """Интерполировать отстройки по c и частоте опоры."""
    a=np.load(ROOT/'arrays'/f'{PREFIX}mono_{side}.npz')
    p,c=np.meshgrid(np.arange(5800.,8201.,20.),np.arange(0.,.541,.005))
    p,c=p.ravel(),c.ravel()
    v=anchor[None,:]/p[:,None]
    cc=c[:,None]+0*v
    ic=cc.max(axis=1)<=a['c'][-1]+1.e-10
    p,c,v,cc=p[ic],c[ic],v[ic],cc[ic]
    pred=np.empty((*v.shape,40))
    for j,d in enumerate(a['d'].transpose(2,0,1)):
        spline=RectBivariateSpline(a['c'],a['v'],d)
        pred[:,:,j]=spline.ev(cc,v)*p[:,None]
    return p,c,pred

def fit(side):
    """Определить P и c по пяти ветвям. Также исключать каждую группу целиком."""
    p,c,pred=catalog(side)
    out=[];pt=[]
    for block,tr in [('low',H<=4100),('high',H>=4350),('all',H>0)]:
        cost=np.stack([np.nansum((pred[:,tr]-Y[None,tr,j,None])**2,axis=1) for j in core],axis=1)
        for group,drop in [('all',[]),('B2',[0,1]),('B3',[2]),('B4',[4]),('B5',[5]),('disk',[])]:
            use=[core.index(j) for j in core if j not in drop]
            ids=np.flatnonzero(c==0) if group=='disk' else np.arange(len(c))
            def value(i):
                t=cost[i,use]
                return t[linear_sum_assignment(t)].sum()
            i=min(ids,key=value)
            z=linear_sum_assignment(cost[i])[1]
            test=(~tr if block!='all' else tr)
            err=pred[i][:,z]-Y[:,core]
            result=dict(block=block,excluded=group,p=p[i],c=c[i],ids=' '.join(map(str,z+1)),
                        rmse=rms(err[test]),train=rms(err[tr][:,use]),gap=rms(np.diff(err[test,:2])),
                        limit=pred[i,:,-1].min())
            out.append(result)
            print(block,group,p[i],c[i],z+1,round(result['rmse'],2),flush=True)
            for j in range(len(labels)):
                ok=test&np.isfinite(Y[:,j])
                if not ok.any():continue
                errors=pred[i,ok]-Y[ok,j,None]
                scores=np.sqrt(np.mean(errors**2,axis=0))
                best,second=scores.argsort()[:2]
                for h in np.flatnonzero(ok):
                    pt.append(dict(block=block,excluded=group,j=j,line=labels[j],H=H[h],obs=Y[h,j],
                        best=best+1,second=second+1,e=scores[best],runner=scores[second],pred=pred[i,h,best],
                        other=pred[i,h,second],nearest=abs(pred[i,h]-Y[h,j]).argmin()+1))
    save(f'{PREFIX}mono_{side}.csv',out)
    save(f'{PREFIX}mono_points_{side}.csv',pt)

if __name__=='__main__':
    side=int(sys.argv[1])
    if len(sys.argv)<3:prepare(side)
    fit(side)
