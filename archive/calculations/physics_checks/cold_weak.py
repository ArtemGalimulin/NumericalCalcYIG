"""Один холодный проход. Уточнить центры лоренцевых линий без маски второго прохода."""
from pathlib import Path
from tempfile import TemporaryDirectory
from shutil import copyfileobj
import numpy as np
from yig_measurements import COLD_TRAIN,ARCHIVE_PARTS,DATA_DIR,extract_rar,load_run
from yig_branch_posterior import extract_tracks,NAMES
from check_lorentz_profiles import refit_pass

def extract():
    """Взять S21 и собственную опорную запись только из 0,02 К."""
    with TemporaryDirectory() as d:
        path=Path(d)/'data.rar'
        with path.open('wb') as fp:
            for part in ARCHIVE_PARTS:
                with (DATA_DIR/part).open('rb') as f:copyfileobj(f,fp)
        extract_rar(path,d)
        run=load_run(Path(d)/COLD_TRAIN)
    from cold_fit import F,H,Y
    from yig_measurements import field_index,dips
    rows=[field_index(run,h) for h in H]
    f=run['frequency'][rows]-F[:,None]
    y=run['normalized'][rows]
    return f,y

import sys
from math import comb,perm
from cold_fit import H,Y,labels,catalog,save,ROOT
from check_lorentz_profiles import fit_local
from yig_measurements import dips
from scipy.special import logsumexp
from scipy.optimize import linear_sum_assignment


def tracks(f,y,threshold):
    """Искать по расстоянию от B5. Удалять одиночные точки и неустойчивые центры."""
    a=np.full((len(H),3),np.nan)
    for i,(x,s,b) in enumerate(zip(f,y,Y[:,5])):
        peaks=dips(x,s,threshold,2.,.65)
        for j,(lo,hi) in enumerate([(25,35),(35,49),(55,68)]):
            opts=peaks[(peaks[:,0]>=b+lo)&(peaks[:,0]<b+hi)]
            if not len(opts):continue
            center=opts[opts[:,1].argmax(),0]
            w=fit_local(x,s,np.array([center]))[0]
            if abs(w-center)<2.9 and lo<=w-b<hi:a[i,j]=w
    diff=np.abs(a[:,None,:]-a[None,:,:])
    near=(abs(H[:,None]-H)==50)[:,:,None]
    return np.where(np.any(near&(diff<=3),axis=1),a,np.nan)


def posterior(w):
    """Суммировать все разные назначения по маскам занятых ветвей, с нормировкой по строкам."""
    n,b,m=w.shape
    scale=np.maximum(0,w.max(2))
    peak=scale.sum(1)
    ids=np.flatnonzero(peak>peak.max()-100)
    idx=np.arange(1<<b)
    prior=np.array([1/((b+1)*comb(b,k)*perm(m,k)) for k in range(b+1)])
    end=prior[[i.bit_count() for i in range(1<<b)]]
    mass=np.zeros((b,m))
    total=0.
    for block in np.array_split(ids,1+len(ids)//300):
        s=scale[block]
        q=np.exp(w[block]-s[:,:,None])
        empty=np.exp(-s)
        base=np.exp(peak[block]-peak.max())
        a=np.zeros((len(block),len(idx)))
        a[:,0]=base
        hist=[]
        for z in range(m):
            prev=a
            a=a.copy()
            active=[]
            for j in np.flatnonzero(q[:,:,z].max(0)>1e-52):
                i=np.flatnonzero(q[:,j,z]>1e-52)
                u=idx[(idx&(1<<j))==0]
                left=np.ix_(i,u)
                right=np.ix_(i,u+(1<<j))
                a[right]+=prev[left]*q[i,j,z,None]
                active.append((j,left,right,i))
            hist.append((prev,active))
        g=np.broadcast_to(end,a.shape).copy()
        for j in range(b):g[:,(idx&(1<<j))==0]*=empty[:,j,None]
        total+=np.sum(a*g)
        for z in reversed(range(m)):
            prev,active=hist[z]
            old=g.copy()
            for j,l,r,i in active:
                term=old[r]*q[i,j,z,None]
                mass[j,z]+=np.sum(prev[l]*term)
                g[l]+=term
    assert total>1e-22 and mass.sum(0).max()<=total*1.000001
    return mass/total


def weights(d,obs,sigma,length):
    """Вес назначения относительно свободной прямой для каждой линии."""
    weights=[]
    for col in obs.T:
        ok=np.isfinite(col)
        h,y=H[ok],col[ok]
        cov=sigma**2*np.eye(len(h))
        if length:cov=.1**2*np.eye(len(h))+sigma**2*np.exp(-abs(h[:,None]-h)/length)
        X=np.c_[np.ones(len(h)),(h-3500)/100]
        alt=cov+(X*[75**2,1.5**2])@X.T
        null=(y-115)@np.linalg.solve(alt,y-115)+np.linalg.slogdet(alt)[1]
        white=np.linalg.inv(np.linalg.cholesky(cov))@(d[:,ok,:]-y[None,:,None])
        weights.append(.5*(null-np.linalg.slogdet(cov)[1]-np.sum(white**2,axis=1)))
    return np.stack(weights,axis=1)


def run(side,f,y):
    """Совместное назначение, контроль без слабых ветвей и по двум диапазонам."""
    p,c,d=catalog(side)
    out=[];tests=[]
    for threshold in [.015,.020]:
        a=tracks(f,y,threshold)
        obs=np.c_[Y[:,:6],a]
        print(side,threshold,np.isfinite(a).sum(0),flush=True)
        for sigma,length in [(.8,200),(1.6,200),(.8,0),(1.6,0)]:
            w=weights(d,obs,sigma,length)
            mass=posterior(w)
            print(sigma,length,mass.argmax(1)+1,mass.max(1).round(3),flush=True)
            for name,r in zip(labels,mass):
                best,second=r.argsort()[-2:][::-1]
                out.append(dict(threshold=threshold,sigma=sigma,length=length,line=name,z=best+1,
                   prob=r[best],second=second+1,prob2=r[second],outside=1-r.sum()))
        save(f'weak_probs_{side}.csv',out)
        for tr,block in [(H>0,'all'),(H<=4100,'low'),(H>=4350,'high')]:
            for count in [6,9]:
                use=np.flatnonzero(np.isfinite(obs[tr,:count]).any(0))
                cost=np.stack([np.nansum((d[:,tr]-obs[None,tr,j,None])**2,1) for j in use],1)
                i=min(range(len(p)),key=lambda k:cost[k][linear_sum_assignment(cost[k])].sum())
                for j,col in enumerate(a.T):
                    for tag,mask in [('fit',tr),('test',~tr)]:
                        good=mask&np.isfinite(col)
                        if not good.any():continue
                        score=np.mean((d[i,good,:]-col[good,None])**2,0)**.5
                        best,second=score.argsort()[:2]
                        tests.append(dict(threshold=threshold,block=block,count=count,P=p[i],ratio=c[i],
                            name=labels[6+j],tag=tag,N=good.sum(),z=best+1,rmse=score[best],
                            runner=second+1,rmse2=score[second]))
    save(f'weak_tests_{side}.csv',tests)


if __name__=='__main__':
    f,y=extract()
    np.savez(ROOT/'arrays/weak_spectra.npz',f=f,y=y)
    for side in [193,129]:run(side,f,y)
