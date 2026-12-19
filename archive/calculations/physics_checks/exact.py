"""Точная проверка совместного события для пары B2, включая очень малые веса."""
from math import comb,perm
from scipy.special import logsumexp
from yig_branch_posterior import masks_for
from summary import read,SHAPES,predict,FOLDS,np,save,GEO
from chains import ratios


def sum_log(weights,force=False):
    """Сложить веса по разрешённым назначениям, отдельно для каждого числа линий."""
    geom,lines,modes=weights.shape
    # В условном числителе закрепляем B2− и B2+ за первыми двумя решениями.
    m=2 if force else 0
    links,sizes=masks_for(lines-m)
    t=np.full((geom,len(sizes)),-np.inf)
    t[:,0]=weights[:,0,0]+weights[:,1,1] if force else 0.
    for z in range(m,modes):
        new=t.copy()
        for j,(free,used) in enumerate(links):
            new[:,used]=np.logaddexp(new[:,used],t[:,free]+weights[:,m+j,z,None])
        t=new
    counts=np.full((geom,lines+1),-np.inf)
    for k in range(m,lines+1):
        prior=1/((lines+1)*comb(lines,k)*perm(modes,k))
        counts[:,k]=logsumexp(t[:,sizes+m==k],axis=1)+np.log(prior)
    return counts


def main():
    """Проверить нормировку и сверить долю одновременного назначения двух линий."""
    # При единичных отношениях все шесть K должны получить одинаковый вес.
    test=np.zeros((1,5,20))
    np.testing.assert_allclose(np.exp(sum_log(test)),1/6)
    np.testing.assert_allclose(np.exp(logsumexp(sum_log(test,True))),
                               sum(k*(k-1)/20 for k in range(6))/(6*20*19))
    output=[]
    for fold,tr in FOLDS.items():
        tab=[r for r in read('joint_check.csv') if r['train']==fold]
        shapes=[]
        for a,b,_ in SHAPES.values():
            sub=[r for r in tab if (float(r['x']),float(r['y']))==(a,b)]
            shapes.append(min(sub,key=lambda r:float(r['T_train']))['name'])
        f=np.concatenate([predict(s,tr)[0][:,:,:21] for s in shapes])
        for sigma in [.4,.8,1.6]:
            weights=ratios(f[:,:,1:]-f[:,:,:1],tr,sigma,log=True)
            tot=sum_log(weights)
            pair=sum_log(weights,True)
            norm=logsumexp(tot)
            p=np.exp(logsumexp(tot,axis=0)-norm)
            prob=np.exp(logsumexp(pair)-norm)
            mass=np.exp(logsumexp(tot,axis=1)-norm)
            best=np.argmax(mass)
            trial=next(r for r in read('thermal_chains.csv') if r['fold']==fold and float(r['sigma'])==sigma)
            output.append(dict(fold=fold,sigma=sigma,P_pair=prob,chain_pair=trial['prob_both'],
                  mean_K=p@np.arange(6),P_all=p[5],top=shapes[best],top_weight=mass[best],
                  prob_pair_if_all=np.exp(logsumexp(pair[:,5])-logsumexp(tot[:,5]))))
            assert abs(float(trial['prob_both'])-prob)<.01
            print(fold,sigma,round(prob*100,6),p@np.arange(6),p[-1],shapes[best],mass[best])
    save('exact_pair.csv',output)
if __name__=='__main__':
    main()
