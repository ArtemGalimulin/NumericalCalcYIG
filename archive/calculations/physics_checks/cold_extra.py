"""Проверка шестой ветви B4−, чувствительности к форме линии и закону ГГГ."""
from cold_fit import *
from scipy.interpolate import RectBivariateSpline
from ablation_inference import evidence

def check(side):
    """Проверить допущения одной и той же моделью при разных входных данных."""
    a=np.load(ROOT/'arrays'/f'{PREFIX}mono_{side}.npz')
    rows=[];post=[]
    for case in ['constant','complex','six']:
        if case=='constant':
            tab=Table(side,'z')
            first=fast_first(tab)
            grid=np.linspace(0,.8,21)
            vals=[]
            for g in grid:
                u=1+a['v']
                m=np.full_like(u,g)
                for _ in range(6):u+=a['v']-first(1.,u-CENTER*m,m)
                f=tab.solve(1.,u-CENTER*m,m,41)
                vals.append(f[:,1:]-f[:,:1])
            p,c=np.meshgrid(np.arange(5800.,8201.,20.),np.arange(0.,.801,.01))
            p,c=p.ravel(),c.ravel()
            v=F[None,:]/p[:,None]
            d=np.empty((*v.shape,40))
            for j,s in enumerate(np.array(vals).transpose(2,0,1)):
                d[:,:,j]=RectBivariateSpline(grid,a['v'],s).ev(c[:,None]+0*v,v)*p[:,None]
        elif case=='complex':
            p,c,d=catalog(side,data['rawfirst'])
        else:p,c,d=catalog(side)
        y=raw if case=='complex' else Y
        for block,tr in [('low',H<=4100),('high',H>=4350),('all',H>0)]:
            use=core if case!='six' or block=='high' else list(range(6))
            cost=np.stack([np.nansum((d[:,tr]-y[None,tr,j,None])**2,axis=1) for j in use],axis=1)
            lower=cost.min(axis=2).sum(axis=1)
            best=np.inf
            for i in lower.argsort():
                if lower[i]>=best:break
                ii,zz=linear_sum_assignment(cost[i])
                if cost[i,ii,zz].sum()<best:best=cost[i,ii,zz].sum();k=i;z=zz
            val=tr if tr.all() else ~tr
            err=d[k][:,z]-y[:,use]
            rows.append(dict(case=case,block=block,P=p[k],ratio=c[k],lines=' '.join(labels[use]),
                         ids=' '.join(map(str,z+1)),rmse=rms(err[val])))
            print(rows[-1],flush=True)
            if case=='six' and block=='all':
                for sigma in (.8,1.6):
                    logw=-.5*cost/sigma**2
                    for j in use:
                        ok=np.isfinite(y[:,j])
                        r=y[ok,j]-115
                        X=np.c_[np.ones(ok.sum()),(H[ok]-3500)/100]
                        cov=sigma**2*np.eye(len(r))+(X*[75**2,1.5**2])@X.T
                        logw[:,j]+=.5*(r@np.linalg.solve(cov,r)+np.linalg.slogdet(cov)[1]-2*len(r)*np.log(sigma))
                    # Шесть ветвей. При интегрировании по узлам отбрасываем лишь узлы с доказуемо малым суммарным весом.
                    upper=np.maximum(logw.max(axis=2),0).sum(axis=1)
                    cut=upper.max()-150
                    m,kp,_,norm=evidence(logw[upper>=cut])
                    assert cut+np.log(len(upper))<norm-30
                    for j in use:
                        post.append(dict(line=labels[j],sigma=sigma,z=m[j].argmax()+1,prob=m[j].max(),
                                    outside=1-m[j].sum(),all6=kp[-1]))
        save(f'{PREFIX}extra_{side}.csv',rows)
    save(f'{PREFIX}extra_mass_{side}.csv',post)
if __name__=='__main__':check(int(sys.argv[1]))
