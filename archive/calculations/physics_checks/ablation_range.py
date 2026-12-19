"""Проверка влияния границ P. Это проверка чувствительности, не измерение Ms."""
import numpy as np
from copy import copy
from scipy.interpolate import CubicSpline
from ablation_disk import Table,CENTER,ROOT,PREFIX
from ablation_tracks import trackfile,GT,P0,fast_first,calibrate,follow,H,FOLDS,WARM,line
from ablation_inference import posterior,forced
from ablation_summary import MODELS,save

def sweep(side=193,upper=False):
    """Расширить сетку P до 5,7–7,8 ГГц. Сохранять моду по перекрытию с основным расчётом."""
    tag='upper' if upper else 'wide'
    proj=np.load(ROOT/'arrays'/f'quadratic_{side}.npy')
    validation=[];trials=[];results=[];probabilities=[];masses=[];meta=[];points=[]
    for model in MODELS:
        if upper and model.startswith("ggg"):continue
        if PREFIX and (not model.startswith("ggg") or "stress" in model):continue
        ang=model.split('_')[-1] if '_' in model else 'z'
        a='z' if ang=='stress' else ang
        tab=Table(side,a)
        default=fast_first(tab)
        ggg=model.startswith('ggg')
        prefix=str(int(ggg))+'_'
        with np.load(trackfile(side,ang)) as data:
            x,g=data[prefix+'nom_all_field']
            k=tab.matrices((x+CENTER*g)/P0,g/P0)
            if ang=='stress':
                coef=data[prefix+'nom_all_coeff']
                k+=np.einsum('a,aij->ij',coef,proj)/P0
            ref=follow(k,P0)[3]
            for block,tr in FOLDS.items():
                values={p:data[prefix+key+'_'+block+'_f'] for p,key in
                        [(6400,'min'),(.98*P0,'M-'),(P0,'nom'),(1.02*P0,'M+'),(7600,'max')]}
                for p in ((7800,8050,8400,8700,9000) if upper else (5700,6000,6200,7800)):
                    extra=copy(tab)
                    first=default
                    if ang=='stress':
                        coeff=data[prefix+'nom_'+block+'_coeff']
                        m=np.einsum('a,aij->ij',coeff,proj)[tab.ids]
                        extra.mat=tab.mat+m/p
                        f1=fast_first(extra)
                        if ggg:
                            hot=copy(tab)
                            hot.mat=tab.mat+m/(p*WARM)
                            fw=fast_first(hot)
                            def first(v,x,g):
                                return (f1 if v==p else fw)(v,x,g)
                        else:first=f1
                    x,g,w=calibrate(first,p,GT,ggg)
                    xx,gg=line(np.array([x,g]),tr)
                    k=extra.matrices((xx+CENTER*gg)/p,gg/p)
                    f,order,overlap,_=follow(k,p,ref)
                    values[p]=f
                    meta.append(dict(model=model,train=block,P=p,first15=overlap[:,:15].min()))
                ps=sorted(values)
                axis=np.arange(ps[0],ps[-1]+1,10.)
                f=CubicSpline(ps,np.stack([values[p] for p in ps]))(axis)
                sel=dict(side=side,model=model,key=tag,train=block)
                r,pt=forced(f,axis,block,sel)
                results.append(r);points+=pt
                if upper:
                    print(model,block,r['P'],round(r['err'],2),r['indices'],flush=True)
                    continue
                post,mass,check=posterior(f[:,:,1:]-f[:,:,:1],axis,block,sel,
                                       [(.8,0),(1.6,0),(.8,200),(1.6,200)],block=='all')
                if block!='all':
                    test='high' if block=='low' else 'low'
                    pick=axis==r['P']
                    held,_,_=posterior(f[pick,:,1:]-f[pick,:,:1],axis[pick],test,sel,
                                       [(.8,0),(1.6,0),(.8,200),(1.6,200)],False)
                    validation+=held
                trials+=check
                probabilities+=post;masses+=mass
                print(model,block,r['P'],round(r['err'],2),r['indices'],flush=True)
        for item,rows in [('errors',results),('points',points),('posterior',probabilities),
                         ('mass',masses),('validation',validation),('rj',trials),('continuity',meta)]:
            if rows:save(f'{PREFIX}ablation_{side}_{tag}_{item}.csv',rows)
if __name__=='__main__':
    import sys
    sweep(int(sys.argv[1]) if len(sys.argv)>1 else 193,upper=len(sys.argv)>2 and sys.argv[2]=="upper")
