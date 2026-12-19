"""Частоты посещений, диагностика и независимое сравнение после завершения цепей."""
import csv
from matplotlib import pyplot as plt
from geom_rj import check_alpha, ROOT, LINES, LO, HI, NAMES, SIGMA, save, np

dst=ROOT.parent.parent/'presentation'/'figures'

def check(x):
    """Обычный split R-hat и ошибка среднего по блокам из 1000 шагов."""
    y=x.reshape(8,-1).astype(float)
    within=y.var(axis=1,ddof=1).mean()
    rhat=np.sqrt(1-1/y.shape[1]+y.mean(axis=1).var(ddof=1)/within) if within else np.nan
    batch=y.reshape(-1,1000).mean(1)
    return rhat,batch.std(ddof=1)/np.sqrt(len(batch))

def analyze():
    """Построить таблицы только по записям цепочек, включая отказы."""
    assignments=[];params=[];metrics=[];counts=[]
    for s in SIGMA:
        a=np.load(ROOT/f'arrays/rj_geom_{s}.npz')
        check_alpha(a)
        node,z,ok=a['node'],a['z'],a['accepted']
        sort=np.sort(z,axis=2)
        assert not np.any((np.diff(sort,axis=2)==0)&(sort[:,:,1:]>0))
        reject=~ok[:,1:]
        assert np.all(z[:,1:][reject]==z[:,:-1][reject]) and np.all(node[:,1:][reject]==node[:,:-1][reject])
        iq,ip=np.divmod(node,len(a['axis']))
        q=a['q'][iq]
        G=LO+(HI-LO)*q[:,:,:8]
        theta=dict(zip(NAMES,G.transpose(2,0,1)))
        theta.update(c=.54*q[:,:,8],P=a['axis'][ip],Lx=G[:,:,3]*G[:,:,0],Ly=G[:,:,4]*G[:,:,0])
        K=np.count_nonzero(z,axis=2)
        pair=(z[:,:,0]==1)&(z[:,:,1]==2)
        def diagnostic(key,x):
            r,se=check(x)
            metrics.append(dict(sigma=s,key=key,mean=x.mean(),rhat=r,mcse=se,
                                **{f'chain{i+1}':v for i,v in enumerate(x.mean(1))}))
        for label,x in theta.items():
            low,mid,high=np.quantile(x,[.05,.5,.95])
            params.append(dict(sigma=s,parameter=label,q05=low,q50=mid,q95=high))
            diagnostic(label,x)
        diagnostic('K',K)
        diagnostic('both',pair)
        for k in range(10):
            counts.append(dict(sigma=s,K=k,prob=(K==k).mean()))
        for j,label in enumerate(LINES):
            freq=np.bincount(z[:,:,j].ravel(),minlength=41)/node.size
            best=freq[1:].argmax()+1
            diagnostic(label,z[:,:,j]==best)
            assignments.append(dict(sigma=s,line=label,z=best,prob=freq[best],outside=freq[0],
                                    **{f'num{k}':freq[k] for k in range(1,41)}))
    for name,r in [('assign',assignments),('parameters',params),('diagnostics',metrics),('K',counts)]:
        save(f'rj_{name}.csv',r)
    return assignments,metrics

def compare(rows):
    """Контроль после инверсии. Цепям таблица прямых сумм не передаётся."""
    with open(ROOT/'tables/geom_assign_321.csv') as stream:
        ref=list(csv.DictReader(stream))
    report=[]
    for row,r in zip(rows,ref,strict=True):
        assert (row['line'],row['sigma'])==(r['line'],float(r['sigma']))
        k='num'+str(row['z'])
        diff=max(abs(row[t]-float(r[t])) for t in ['outside']+[f'num{i}' for i in range(1,41)])
        report.append(dict(sigma=row['sigma'],line=row['line'],z=row['z'],chain=row['prob'],
                           direct=float(r[k]),delta_pp=100*(row['prob']-float(r[k])),
                           max_abs_pp=100*diff))
    save('rj_compare.csv',report)
    for s in SIGMA:
        print(s,'Максимум расхождения, п.п.',max(r['max_abs_pp'] for r in report if r['sigma']==s))
    return report

def plot(stats,ref,write=True):
    """Показать перемещение одной цепи и результаты четырёх запусков."""
    a=np.load(ROOT/'arrays/rj_geom_0.8.npz')
    node,z=a['node'],a['z']
    K=np.count_nonzero(z,axis=2)
    fig,ax=plt.subplots(2,2,figsize=(11,6),layout='constrained')
    color='#176378'
    ax[0,0].plot(np.arange(1,101),a['axis'][node[0,:100]%121]/1000,'.-',lw=.8,color=color)
    ax[0,0].set(title='Магнитный масштаб P, ГГц',xlabel='Шаг первой цепи после разогрева')
    ax[1,0].step(np.arange(1,101),K[0,:100],where='mid',color=color)
    ax[1,0].set(title='Сколько ветвей получили номер',xlabel='Шаг первой цепи после разогрева')
    t=np.unique(np.geomspace(100,200000,300).astype(int))
    for i,k in enumerate([0,3,6,9]):
        cum=np.cumsum(z[i,:,1]==2)
        ax[0,1].semilogx(t,cum[t-1]/t*100,label=f'Старт K = {k}',lw=1.1)
    ax[0,1].axhline(ref[1]['direct']*100,color='black',ls='--',lw=.8)
    ax[0,1].set(title='Доля шагов с B₂⁺ → №2, %',xlabel='Число шагов после разогрева')
    ax[0,1].legend(ncol=2,fontsize=8)
    for i in range(4):
        ax[1,1].scatter(np.arange(9)+.12*(i-1.5),[100*(d[f'chain{i+1}']-r['direct']) for d,r in zip(
            [x for x in stats if x['sigma']==.8 and x['key'] in LINES],ref)],s=18)
    ax[1,1].axhline(0,color='black',lw=.8)
    ax[1,1].set(xticks=np.arange(9),xticklabels=LINES,title='Цепь минус прямая сумма, п. п.',xlabel='Самый вероятный номер каждой ветви')
    for axis in ax.flat:
        axis.grid(alpha=.2)
        axis.spines[['right','top']].set_visible(False)
    if write: fig.savefig(dst/'rj_check.png',dpi=165)
    return fig

if __name__=='__main__':
    rows,stats=analyze()
    ref=compare(rows)
    plot(stats,ref)
