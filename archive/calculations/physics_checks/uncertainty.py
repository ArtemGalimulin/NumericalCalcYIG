"""Дальние прыжки при фиксированном P. Число назначенных линий меняется."""
from compare import BR
from summary import read,SHAPES, predict,FOLDS,np,save,Y,H
from chains import ratios,draw,assignment_sum

def main():
    """Определить толщину по температуре, перебрать формы и проверить влияние допуска."""
    rows=[]
    for fold,tr in FOLDS.items():
        tab=[r for r in read('joint_check.csv') if r['train']==fold]
        names=[]
        for a,b,_ in SHAPES.values():
            sub=[r for r in tab if (float(r['x']),float(r['y']))==(a,b)]
            names.append(min(sub,key=lambda r:float(r['T_train']))['name'])
        f=np.concatenate([predict(s,tr)[0][:,:,:21] for s in names])
        d=f[:,:,1:]-f[:,:,:1]
        for sigma in [.4,.8,1.6]:
            edges=ratios(d,tr,sigma)
            parts=[assignment_sum(e,20) for e in edges]
            mass=np.average([x[1] for x in parts],weights=[x[0] for x in parts],axis=0)
            samples=[draw(edges,i) for i in [51,52,53,54]]
            z=np.stack([r[1] for r in samples])
            counts=np.array([[np.bincount(line,minlength=21)/len(line) for line in chain.T] for chain in z])
            error=np.max(abs(counts.mean(axis=0)[:,1:]-mass))
            r=dict(fold=fold,sigma=sigma,K=(z>0).sum(axis=2).mean(),prob_both=((z[:,:,0]==1)&(z[:,:,1]==2)).mean(),
                   exact_error=error,spread=np.ptp(counts,axis=0).max(),p_all=(z>0).all(axis=2).mean())
            for j,name in enumerate(BR):
                r[name+'_z']=mass[j].argmax()+1
                r[name+'_p']=mass[j].max()
                r[name+'_any']=mass[j].sum()
            rows.append(r)
    save('thermal_chains.csv',rows)
if __name__=='__main__':
    main()
