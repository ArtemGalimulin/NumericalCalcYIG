"""Разделить независимое квадратичное поле и ГГГ. Обучение только по расстоянию в B₂."""
from copy import copy
import sys
import numpy as np
from scipy.optimize import least_squares
from ablation_disk import Table,CENTER,ROOT,frequencies,PREFIX
from ablation_tracks import (trackfile,fast_first,calibrate,name,GT,P0,ANCHOR,H,F,line,
                             FOLDS,WARM,F10,follow,CONSTANTS)
from ablation_inference import run
from compare import save,Y,rms
from response_test import HOT

def reduced(k,proj,n=24):
    """Для поиска двух параметров оставить первые n пар сопряжённых решений."""
    f,v=frequencies((k,0,None),0.,0.,n,True)
    y=v*np.sqrt(2*f)
    b=np.c_[y.real,y.imag]
    a=b.T@k@b
    np.testing.assert_allclose(a,np.diag(np.tile(f,2)),atol=2e-7)
    return a,b.T@proj@b

def estimates(data,tab,proj,ggg):
    """Сравнить интервалы холодных и тёплых пар при неизменных осях неоднородности."""
    base=f'{int(ggg)}_nom'
    x,g,w=data[base+'_raw']
    x10=x.copy()
    if not ggg:
        first=fast_first(tab)
        x10=F10+P0*WARM
        for _ in range(10):x10+=F10-first(P0*WARM,x10,w)
    warm=tab.matrices((x10+CENTER*w)/(P0*WARM),w/(P0*WARM))*(P0*WARM)
    cen={}
    for i in np.flatnonzero(np.isfinite(HOT[-1,:,0])):
        cen[i]=reduced(warm[i],proj)
    for block,tr in FOLDS.items():
        xx,gg=data[base+'_'+block+'_field']
        cold=tab.matrices((xx+CENTER*gg)/P0,gg/P0)*P0
        tasks=[(*cen[i],np.diff(HOT[-1,i])[0]) for i in cen if tr[i]]
        tasks+=[(*reduced(cold[i],proj),np.diff(Y[i,:2])[0])
                for i in np.flatnonzero(tr&np.isfinite(Y[:,0]))]
        def errors(v):
            c,s=v if ggg else (v[0],0.)
            return [np.diff(frequencies((a+c*r[0]+s*r[1],0,None),0.,0.,3)[1:])[0]-gap
                    for a,r,gap in tasks]
        # При осевой симметрии начало отсчёта угла произвольно.
        starts=([25.,-18.],[25.,18.]) if ggg else ([20.],)
        fitted=[least_squares(errors,start,bounds=(-60,60),diff_step=1.e-4,
                              ftol=1.e-7,max_nfev=32) for start in starts]
        best=min(fitted,key=lambda fit:fit.cost)
        coeff=best.x if ggg else np.r_[best.x,0.]
        yield block,coeff,rms(best.fun),len(tasks),fitted

def calculate(side,keys):
    """Добавить одно и то же поле для всех мод, заново определить B₁ и все назначения."""
    tab=Table(side,'z')
    proj=np.load(ROOT/'arrays'/f'quadratic_{side}.npy')
    with np.load(trackfile(side,'z')) as file:base=dict(file)
    out={};rows=[]
    for ggg in [False,True]:
        model=name(ggg,'stress')
        coeffs={}
        for block,coeff,cost,n,options in estimates(base,tab,proj,ggg):
            coeffs[block]=coeff
            print(side,model,block,coeff,cost,n,flush=True)
            for fit in options:
                a,b=fit.x if ggg else (fit.x[0],0.)
                rows.append(dict(model=model,train=block,c=a,s=b,RMSE=rms(fit.fun),count=n,
                                 used=int(np.allclose([a,b],coeff))))
        save(f'{PREFIX}ablation_{side}_coefficients.csv',rows)
        ref=None
        for key in keys:
            p,gt=CONSTANTS[key]
            pre=f'{int(ggg)}_{key}'
            for block in ['all','low','high']:
                label=pre+'_'+block
                coeff=coeffs[block]
                k=coeff[0]*proj[0]+coeff[1]*proj[1]
                extra=k[tab.ids]
                modified=copy(tab)
                modified.mat=tab.mat+extra/p
                first=fast_first(modified)
                if ggg:
                    hot=copy(tab)
                    hot.mat=tab.mat+extra/(p*WARM)
                    warm=fast_first(hot)
                    def cal(v,x,g):
                        return (first if v==p else warm)(v,x,g)
                else:cal=first
                x,g,w=calibrate(cal,p,gt,ggg)
                if block=='all':out[pre+'_raw']=np.array([x,g,w])
                xx,gg=line(np.array([x,g]),FOLDS[block])
                matrices=modified.matrices((xx+CENTER*gg)/p,gg/p)
                f,order,overlap,v=follow(matrices,p,ref)
                if ref is None:ref=v
                for item,arr in [('f',f),('order',order),('overlap',overlap),
                                  ('field',np.array([xx,gg])),('coeff',coeff)]:
                    out[label+'_'+item]=arr
            print(side,model,key,flush=True)
            np.savez_compressed(trackfile(side,'stress'),**out)
    run(side,['stress'],tag='_stress')

if __name__=='__main__':
    calculate(int(sys.argv[1]),list(CONSTANTS) if len(sys.argv)>2 else ['nom'])
