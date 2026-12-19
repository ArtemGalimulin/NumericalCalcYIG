"""Сравнить сетки без повторной подгонки. Индексы по частоте и по совпадению профилей."""
import numpy as np
from cold_weak import H,ROOT,tracks,Y,save,labels,weights,posterior
from cold_fit import F,Table,direct
from scipy.optimize import linear_sum_assignment
import matplotlib.pyplot as plt

z=np.array([1,2,4,7,8,11,16,19,23])
a=np.load(ROOT/'arrays/weak_spectra.npz')
obs=np.c_[Y[:,:6],tracks(a['f'],a['y'],.015)]
def load(n,degree=40,r=112):
    return np.load(ROOT/f'arrays/conv_{n}_{degree}_{r}.npz')

def compare(a,b,name):
    x,y=a['d'],b['d']
    corr=abs(a['v'].conj().T@b['v'])**2
    match=linear_sum_assignment(-corr)[1]
    result=[]
    for j,k in enumerate(z):
        delta=y[:,k]-x[:,k]
        result.append(dict(test=name,line=labels[j],z=k,shift=delta[3],max_shift=max(abs(delta)),
                      overlap=corr[k,k],match=match[k],best_overlap=corr[k,match[k]],
                      profile_shift=y[3,match[k]]-x[3,k]))
    print(name,np.round([r['max_shift'] for r in result],3),np.round([r['overlap'] for r in result],3))
    return result

def analyze():
    rows=[];fit=[];prob=[]
    for n in [193,257,321]:
        for r in [60,72,96,112]:
            try:a=load(n,40,r)
            except FileNotFoundError:continue
            if r!=112:rows.extend(compare(a,load(n,40,{60:72,72:96,96:112}[r]),f'{n}:r{r}'))
            mass=posterior(weights(a['d'][None,:,1:],obs,.8,200))
            for j,k in enumerate(z):
                prob.append(dict(n=n,r=r,line=labels[j],z=k,prob=mass[j,k-1],
                                 outside=1-mass[j].sum(),best=mass[j].argmax()+1))
            cost=np.nansum((a['d'][:,None,1:]-obs[:,:,None])**2,axis=0)
            ids=linear_sum_assignment(cost)[1]+1
            err=a['d'][:,ids]-obs
            fit.append(dict(side=n,r=r,ids=' '.join(map(str,ids)),rmse=np.nanmean(err**2)**.5,
                       fixed=np.nanmean((a['d'][:,z]-obs)**2)**.5))
            print(n,r,ids,fit[-1]['fixed'])
    for n,m in [(193,257),(257,321),(193,321)]:
        try:rows.extend(compare(load(n),load(m),f'{n}-{m}'))
        except FileNotFoundError:pass
    try:rows.extend(compare(load(193),load(193,48), 'degree40-48'))
    except FileNotFoundError:pass
    save('nine_changes.csv',rows)
    save('nine_match.csv',fit)
    save('nine_conditional.csv',prob)
    d=direct(Table(193,'z'),F/6280,.41)[0]*6280
    print('Interpolation difference',abs(d[:,z-1]-load(193,40,72)['d'][:,z]).max())
    fig,ax=plt.subplots(2,1,figsize=(10,5.6),layout='constrained')
    for axis,keys,leg in zip(ax,[['193:r72','193:r96','degree40-48'],['193-257','257-321']],
                            [['72 → 96','96 → 112','Степень 40 → 48'],['193 → 257','257 → 321']]):
        for key,title in zip(keys,leg):
            vals=[r['max_shift'] for r in rows if r['test']==key]
            if vals:axis.plot(range(9),vals,'o-',label=title)
        axis.axhline(.8,color='0.45',ls='--',label='0,8 МГц')
        axis.set(xticks=range(9),xticklabels=[*labels[:6],'B6','B7','B8'],ylabel='Макс. сдвиг, МГц')
        axis.set_ylim(bottom=0)
        axis.legend(ncol=4,fontsize=9)
        axis.grid(alpha=.2)
    ax[0].set_title('Расширение базиса на сетке 193 × 193')
    ax[1].set_title('Сгущение сетки при одинаковом базисе из 112 функций каждой чётности')
    fig.savefig(ROOT.parent.parent/'presentation/nine_convergence.png',dpi=165)

if __name__=='__main__':analyze()
