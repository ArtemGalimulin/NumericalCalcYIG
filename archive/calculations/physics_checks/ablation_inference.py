"""Качество предсказаний на двух блоках и точные вероятности назначений с пропусками."""
import sys
from ablation_disk import PREFIX
from math import comb,perm
import numpy as np
from scipy.special import logsumexp
from scipy.interpolate import CubicSpline
from scipy.optimize import linear_sum_assignment
from ablation_tracks import H,F,P0,FOLDS,trackfile,CONSTANTS,ANCHOR,name,ANGLES
from compare import Y,BR,ROOT,rms,save
from yig_branch_posterior import masks_for
from chains import draw,ratios

def evidence(logw,full=False):
    """Сумма по назначениям и маргинальные вероятности. Не повторять моды."""
    n,b,m=logw.shape
    links,sizes=masks_for(b)
    prior=np.array([-np.log((b+1)*comb(b,int(k))*perm(m,int(k))) for k in sizes])
    if full:prior[sizes<b]=-np.inf
    f=np.full((n,len(sizes)),-np.inf)
    f[:,0]=0
    history=[]
    for z in range(m):
        history.append(f)
        nxt=f.copy()
        for j,(empty,taken) in enumerate(links):
            nxt[:,taken]=np.logaddexp(nxt[:,taken],f[:,empty]+logw[:,j,z,None])
        f=nxt
    norm=logsumexp(f+prior)
    bynode=np.exp(logsumexp(f+prior,axis=1)-norm)
    bycount=np.array([np.exp(logsumexp((f+prior)[:,sizes==k])-norm) for k in range(b+1)])
    marg=np.zeros((b,m))
    g=np.broadcast_to(prior,f.shape)
    for z in range(m-1,-1,-1):
        nxt=g.copy()
        for j,(empty,taken) in enumerate(links):
            term=g[:,taken]+logw[:,j,z,None]
            marg[j,z]=np.exp(logsumexp(history[z][:,empty]+term)-norm)
            nxt[:,empty]=np.logaddexp(nxt[:,empty],term)
        g=nxt
    assert np.max(marg.sum(axis=0))<1.0000001 and np.max(marg.sum(axis=1))<1.0000001
    np.testing.assert_allclose(marg.sum(),bycount@np.arange(b+1),atol=1.e-7)
    return marg,bycount,bynode,norm

def joint(logw,norm):
    """Обе линии B2 объяснены конкретной парой первых двух решений в порядке частот."""
    from exact import sum_log
    return np.exp(logsumexp(sum_log(logw,True))-norm)

def score(d,tr,sigma,corr):
    """Отношения правдоподобий относительно внешней альтернативы из chains.py."""
    if not corr:return ratios(d,tr,sigma,log=True)
    out=[]
    for j,y in enumerate(Y.T):
        ok=tr&np.isfinite(y)
        X=np.c_[np.ones(ok.sum()),(H[ok]-3500)/100]
        cov=.1**2*np.eye(ok.sum())+sigma**2*np.exp(-abs(H[ok,None]-H[ok])/corr)
        null=cov+(X*[75**2,1.5**2])@X.T
        r=y[ok]-115
        diff=d[:,ok]-y[None,ok,None]
        cost=np.einsum('phz,hi,piz->pz',diff,np.linalg.inv(cov),diff,optimize=True)
        out.append(.5*(r@np.linalg.solve(null,r)+np.linalg.slogdet(null)[1]-np.linalg.slogdet(cov)[1]-cost))
    return np.stack(out,axis=1)

def get_grid(data,ggg,key,block):
    """Интерполяция по единому P с сохранением индексов по перекрытиям профилей."""
    def freq(k):return data[f'{int(ggg)}_{k}_{block}_f']
    if key=='scan':
        nodes=['min','M-','nom','M+','max']
        values=np.array([CONSTANTS[k][0] for k in nodes])
        axis=np.arange(6400.,7601.,10.)
        return axis,CubicSpline(values,np.stack([freq(k) for k in nodes]))(axis)
    return np.array([CONSTANTS[key][0]]),freq(key)[None]

def forced(f,p,block,common):
    """Одна мода на каждую ветвь. Зафиксировать на обучении и сравнить только на проверке."""
    tr=FOLDS[block]
    val=~tr if block!='all' else tr
    d=f[:,:,1:]-f[:,:,:1]
    cost=np.nansum((d[:,tr,None,:]-Y[None,tr,:,None])**2,axis=1)
    ids=np.array([linear_sum_assignment(c)[1] for c in cost])
    scores=np.take_along_axis(cost,ids[:,:,None],axis=-1).sum(axis=(1,2))
    i=scores.argmin()
    z=ids[i]+1
    pred=f[i][:,z]
    first=f[i,:,0]
    yhat=pred-first[:,None]
    e=(yhat-Y)[val]
    e0=(first-F)[val]
    out=dict(**common,P=p[i],first=rms(e0),err=rms(e),absolute=rms(e+e0[:,None]),
        mae=np.nanmean(abs(e)),pair=rms(e[:,:2]),gap=rms(e[:,1]-e[:,0]),center=rms(e[:,:2].mean(1)),
        other=rms(e[:,2:]),count=np.isfinite(e).sum(),indices=' '.join(map(str,z)))
    points=[]
    for j,line in enumerate(BR):
        out[line]=rms(e[:,j])
        for h in np.flatnonzero(val&np.isfinite(Y[:,j])):
            points.append(dict(**common,H=H[h],line=line,mode=z[j],prediction=yhat[h,j],
                         measured=Y[h,j],residual=yhat[h,j]-Y[h,j],first_error=first[h]-F[h]))
    return out,points

def posterior(d,p,block,common,settings,rj):
    """Сравнить свободное число назначений и принудительное объяснение всех пяти ветвей."""
    rows=[];probabilities=[];trials=[]
    for sigma,corr in settings:
        logw=score(d,FOLDS[block],sigma,corr)
        for full in [False,True]:
            marg,count,mass,norm=evidence(logw,full=full)
            p0=np.maximum(0.,1-marg.sum(1))
            pars=dict(**common,sigma=sigma,corr=corr,full=int(full))
            r=dict(**pars,K=marg.sum(),P_all=count[-1],both=joint(logw,norm) if not full else np.nan,
                   Pmean=p@mass,Pmap=p[mass.argmax()],over90=(marg.max(1)>=.90).sum())
            for j,line in enumerate(BR):
                ids=np.argsort(-marg[j])
                top=ids[0]
                r[line+'_top']=top+1 if marg[j,top]>0 else 0
                r[line+'_pr']=marg[j,top]
                r[line+'_out']=p0[j]
                probabilities.append(dict(**pars,line=line,null=p0[j],**{f'z{k+1}':v for k,v in enumerate(marg[j])}))
            rows.append(r)
            if rj and not full and not corr:
                edge=np.exp(logw)
                for seed in range(41,45):
                    index,labels,acc=draw(edge,seed)
                    freq=np.array([np.bincount(a,minlength=21)[1:]/len(a) for a in labels.T])
                    trials.append(dict(**pars,seed=seed,accept=acc,max_deviation=abs(freq-marg).max(),
                             visits_nonempty=np.sum(labels.any(1)),K=(labels>0).sum(axis=1).mean(),
                             both=((labels[:,0]==1)&(labels[:,1]==2)).mean()))
    return rows,probabilities,trials

def run(side,angles,tag=''):
    """Сводки по всем вариантам. Диапазон ошибок фиксирован до выбора назначения."""
    tests=[];points=[];probs=[];allz=[];checks=[];continuity=[]
    for angle in angles:
        with np.load(trackfile(side,angle)) as fp:data=dict(fp)
        for ggg in [False,True]:
            keys=['nom'] if '1_min_all_f' not in data else [*CONSTANTS,'scan']
            for key in keys:
                for block in FOLDS:
                    common=dict(side=side,model=name(ggg,angle),key=key,train=block)
                    p,f=get_grid(data,ggg,key,block)
                    r,z=forced(f,p,block,common)
                    tests.append(r);points.extend(z)
                    if key!='scan':
                        pref=f'{int(ggg)}_{key}_{block}'
                        for j in range(21):
                            overlap=data[pref+'_overlap'][:,j]
                            ranks=data[pref+'_order'][:,j]
                            continuity.append(dict(**common,z=j,min_overlap=min(overlap),min_rank=min(ranks),max_rank=max(ranks)))
                    if side==65 and block!='all':continue
                    settings=[(.8,0),(1.6,0)]
                    if key in ['nom','scan'] and block=='all' and side>=129:
                        settings+=[(.4,0),(.8,200),(1.6,200),(3.2,0)]
                    a,b,c=posterior(f[:,:,1:]-f[:,:,:1],p,block,common,settings,
                                    side>=129 and block=='all' and key in ['nom','scan'])
                    probs+=a;allz+=b;checks+=c
            print(side,angle,ggg,'ok',flush=True)
    for what,records in [('errors',tests),('points',points),('posterior',probs),('mass',allz),
                         ('rj',checks),('continuity',continuity)]:
        if records:save(f'{PREFIX}ablation_{side}{tag}_{what}.csv',records)

if __name__=='__main__':
    side=int(sys.argv[1])
    run(side,list(ANGLES) if side==65 else ['z','my'])
