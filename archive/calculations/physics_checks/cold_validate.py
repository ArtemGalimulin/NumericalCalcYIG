"""Проверки на блоках и точная сумма вероятностей для одного холодного прохода."""
from cold_fit import *
from ablation_inference import evidence
from scipy.special import logsumexp

def run(side):
    """Проверить предсказания без переназначения и независимо посчитать вес каждой моды."""
    p,c,d=catalog(side)
    checks=[];scores=[];test=[]
    for field in [np.arange(30),np.arange(16),np.arange(16,30),*np.split(np.arange(30),[5,10,16,21,26])]:
        main=len(field)>=14
        mask=np.isin(np.arange(30),field)
        tr=mask if main else ~mask
        block=f'{H[field[0]]}-{H[field[-1]]}'
        val=~tr if not tr.all() else tr
        cost=[]
        alt=[]
        for j in core:
            ok=tr&np.isfinite(Y[:,j])
            cost.append(np.sum((d[:,ok]-Y[None,ok,j,None])**2,axis=1))
            alt.append((Y[ok,j]-115,np.c_[np.ones(ok.sum()),(H[ok]-3500)/100]))
        cost=np.stack(cost,axis=1)
        if main:
            for sigma in [.8,1.6]:
                w=-.5*cost/sigma**2
                for j,(r,X) in enumerate(alt):
                    cov=sigma**2*np.eye(len(r))+(X*[75**2,1.5**2])@X.T
                    w[:,j]+=.5*(r@np.linalg.solve(cov,r)+np.linalg.slogdet(cov)[1]-2*len(r)*np.log(sigma))
                # Верхняя граница полной массы узла. Проверяем предел потери массы ниже.
                upper=np.maximum(w.max(axis=2),0).sum(axis=1)
                cut=upper.max()-150
                size=len(w)
                w=w[upper>=cut]
                parts=[evidence(part) for part in np.array_split(w,8)]
                weights=np.array([part[3] for part in parts])
                assert cut+np.log(size)<logsumexp(weights)-30
                weights=np.exp(weights-logsumexp(weights))
                mass=sum(a*part[0] for a,part in zip(weights,parts))
                pk=sum(a*part[1] for a,part in zip(weights,parts))
                for j,b in enumerate(core):
                    i=mass[j].argmax()
                    scores.append(dict(block=block,sigma=sigma,line=labels[b],z=i+1,
                          probability=mass[j,i],outside=1-mass[j].sum(),all5=pk[-1],
                          **{f'z{k+1}':v for k,v in enumerate(mass[j])}))
                print(block,sigma,mass.argmax(1)+1,mass.max(1).round(3),flush=True)
        for disk in [True,False]:
            ix=np.flatnonzero(c==0) if disk else np.arange(len(c))
            # Если отдельные минимумы строк различны, нижняя граница достигается.
            bound=cost[ix].min(axis=2).sum(axis=1)
            best=np.inf
            for t in bound.argsort():
                if bound[t]>=best:break
                k=ix[t];ii,zz=linear_sum_assignment(cost[k])
                if cost[k,ii,zz].sum()<best:best=cost[k,ii,zz].sum();i=k;z=zz
            a,x=direct(Table(side,'z'),F/p[i],c[i])
            direct_d=p[i]*a
            diff=np.max(abs(direct_d[:,:22]-d[i,:,:22]))
            r=direct_d[:,z]-Y[:,core]
            checks.append(dict(block=block,train=int(main),disk=int(disk),P=p[i],ratio=c[i],
                         ids=' '.join(map(str,z+1)),rmse=rms(r[val]),interp=diff))
            for j,b in enumerate(core):
                for h in np.flatnonzero(val&np.isfinite(Y[:,b])):
                    test.append(dict(block=block,train=int(main),disk=int(disk),line=labels[b],z=z[j]+1,
                            H=H[h],obs=Y[h,b],pred=direct_d[h,z[j]],error=r[h,j]))
    for key,rows in [('folds',checks),('posterior',scores),('held',test)]:
        save(f'{PREFIX}mono_{key}_{side}.csv',rows)
if __name__=='__main__':run(int(sys.argv[1]))
