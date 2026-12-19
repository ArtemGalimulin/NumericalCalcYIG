"""Дискретные дальние прыжки для ветвей и проверка по исходной форме спектров."""
from geometry import SHAPES
from compare import (np,H,F,Y,BR,FOLDS,P0,predict,rms,save,ROOT,match,data)
from yig_rectangular_rj import draw_subsets,accept_injective
from yig_spectrum_rj import SpectrumRJ
from yig_branch_posterior import assignment_sum

def ratios(d,tr,sigma,log=False):
    """Физические центры фиксированы. У неназначенной ветви широкая альтернатива."""
    out=[]
    for y in Y.T:
        good=tr&np.isfinite(y)
        X=np.c_[np.ones(good.sum()),(H[good]-3500)/100]
        cov=np.eye(good.sum())*sigma**2+(X*[75**2,1.5**2])@X.T
        r=y[good]-115
        null=r@np.linalg.solve(cov,r)+np.linalg.slogdet(cov)[1]-good.sum()*2*np.log(sigma)
        cost=((d[:,good]-y[None,good,None])**2).sum(axis=1)/sigma**2
        out.append(.5*(null-cost))
    weights=np.stack(out,axis=1)
    return weights if log else np.exp(weights)

def draw(edges,seed,steps=30000):
    """Предлагать весь узел и набор мод. При коллизии оставить предыдущее состояние."""
    rng=np.random.default_rng(seed)
    sums=edges.sum(axis=2)
    node,active=draw_subsets(rng,steps+100,sums,np.full(len(edges),edges.shape[2]))
    z=np.zeros(active.shape,dtype=int)
    for j in range(active.shape[1]):
        t=active[:,j]
        cdf=edges[node[t],j].cumsum(axis=1)
        z[t,j]=1+(rng.random(t.sum())[:,None]*cdf[:, -1:]>=cdf).sum(axis=1)
    ok=accept_injective(z-1)
    idx=np.maximum.accumulate(np.where(ok,np.arange(len(ok)),-1))[100:]
    assert idx[0]>=0
    return node[idx],z[idx],ok[100:].mean()

def run():
    """Сравнить приоры на геометрию, P и заданные масштабы статистической ошибки."""
    rows=[]
    for fold,tr in FOLDS.items():
        products=np.arange(6400.,7601.,20.)
        names=list(SHAPES)
        vals=np.concatenate([predict(name,tr,products)[0][:,:,:21] for name in names])
        assert all(np.array_equal(v,[1,2]) for v in np.argsort(vals,axis=2)[:,:,1:3].reshape(-1,2))
        save_data=[('grid',vals,np.repeat(names,len(products)),np.tile(products,len(names)))]
        for label in ('base','photo','g34_30'):
            f=predict(label,tr,products)[0][:,:,:21]
            save_data.append((label,f,np.repeat(label,len(f)),products))
        for label,f,n,p in save_data:
            d=f[:,:,1:]-f[:,:,:1]
            for sigma in ((.4,.8,1.6) if label=='grid' else (.8,)):
                edge=ratios(d,tr,sigma)
                trials=[draw(edge,seed) for seed in range(41,45)]
                ind,z,accept=map(np.array,zip(*trials))
                count=(z>0).sum(axis=2)
                winner=np.bincount(ind.ravel()).argmax()
                r=dict(model=label,fold=fold,sigma=sigma,geometry=n[winner],P=p[winner],
                    median_P=np.median(p[ind]),accept=np.mean(accept),K=np.mean(count),
                    prob_all=(count==len(BR)).mean(),p_pair=(((z[:,:,0]==1)&(z[:,:,1]==2))).mean(),
                    spread=0.,exact_error='')
                for j,name in enumerate(BR):
                    mass=np.array([np.bincount(col,minlength=21)/len(col) for col in z[:,:,j]])
                    avg=mass.mean(axis=0)
                    r[name+'_assigned']=1-avg[0]
                    r[name+'_top']=avg[1:].argmax()+1
                    r[name+'_prob']=avg[1:].max()
                    r['spread']=max(r['spread'],np.ptp(mass,axis=0).max())
                if sigma==.8 and label=='grid':
                    parts=[assignment_sum(e,20) for e in edge]
                    prob=np.average([x[1] for x in parts],weights=[x[0] for x in parts],axis=0)
                    freq=np.array([np.bincount(c.ravel(),minlength=21)[1:]/c.size for c in z.transpose(2,0,1)])
                    r['exact_error']=np.max(abs(freq-prob))
                    np.savez(ROOT/"arrays"/f'mass_{fold}.npz',prob=prob,freq=freq)
                rows.append(r)
                print(label,fold,sigma,r['K'],r['p_pair'],flush=True)
    save('chains.csv',rows)

def spectrum():
    """Центры заданы без подвижек. Параметры диска определены без метки 3500 Э."""
    s=np.load(ROOT/"arrays"/'traces.npz')
    tr=H!=3500
    i=list(H).index(3500)
    traces=s['raw']
    assert len(traces)==2
    rows=[]
    for label in ('base','photo','g34_30','best'):
        grid=[label] if label!='best' else list(SHAPES)
        products=[P0] if label!='best' else np.arange(6400.,7601.,20.)
        choices=[]
        for name in grid:
            f,p,*_=predict(name,tr,products)
            z,cost=match(f,tr)
            j=cost.argmin()
            choices.append((cost[j],name,p[j],f[j,i]))
        _,name,p,frequencies=min(choices,key=lambda a:a[0])
        for anchored in (False,True):
            for scan,(dx,y) in enumerate(traces):
                x=dx+(0 if anchored else data['f_repeat'][scan,i]-frequencies[0])
                # Отсчёты взяты на исходной частотной сетке каждого прохода.
                train=np.arange(len(x))%2==0
                model=SpectrumRJ(x[train],y[train],frequencies[1:]-frequencies[0],
                                np.column_stack((np.arange(1,len(frequencies)),np.zeros(len(frequencies)-1))),
                                tau=0.,asymmetry_scale=0.)
                runs=[model.draw(40+j,sweeps=350,warmup=100,full=bool(j)) for j in range(2)]
                fits=np.stack([model.predict(c,x) for c in runs])
                weights=np.array([(c>=0).mean(axis=0) for c in runs])
                rmse=[rms((fit-y)[~train]) for fit in fits]
                rows.append(dict(case=label,model=name,P=p,anchored=anchored,scan=scan,
                    first_error=frequencies[0]-data['f_repeat'][scan,i],N=model.J,
                    err1=rmse[0],err2=rmse[1],rmse=rms((fits.mean(axis=0)-y)[~train]),
                    K=weights[:,1:].sum(axis=1).mean(),spread=abs(weights[0]-weights[1]).max()))
                if scan==0:
                    np.savez(ROOT/"arrays"/f'fit_{label}_{int(anchored)}.npz',y=y,x=x,fit=fits)
                save('spectra.csv',rows)
if __name__=='__main__':
    run()
    spectrum()
