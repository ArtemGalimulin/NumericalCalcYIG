"""Сводка с учётом разброса между четырьмя частями выборки."""
from geom_invert import *
from geom_check import common
import csv
from matplotlib import pyplot as plt
names=list(labels[:6])+['B6','B7','B8']
def read(n,blocks):
    parts=[np.load(ROOT/f'arrays/geow_{n}_861_{i}.npz') for i in range(blocks)]
    return {k:np.concatenate([a[k] for a in parts]) if k!='axis' else parts[0][k] for k in parts[0].files}

def summary(n,blocks=64):
    a=read(n,blocks)
    path=ROOT/f'arrays/geom_ref_{n}.npz'
    if not path.exists():np.savez(path,**integrate(*common(n)))
    ref=np.load(path)
    q=a['q']
    g=LO+(HI-LO)*q[:,:8]
    c=q[:,8]*.54
    par=dict(zip(NAMES,g.T))
    for k in ['Lx','Ly','dx','dy']:par[k]=par[k+'_R']*g[:,0]
    par.update(c=c,aspect=g[:,1]/g[:,0],P=a['axis'])
    rows=[];props=[];diag=[]
    for s in ['0.8','1.6']:
        def masses(arr):
            t=arr.sum(axis=0)
            return t[1:].reshape(9,40)/t[0]
        w=a[s][:,0];w=w/w.sum()
        pw=a['p'+s].sum(0);pw/=pw.sum()
        m=masses(a[s]);base=masses(ref[s])
        reps=np.array([masses(b) for b in np.array_split(a[s],4)])
        print(n,s,'ESS',1/(w@w),'max weight',w.max(),flush=True)
        for i,line in enumerate(names):
            z,second=m[i].argsort()[-2:][::-1]
            rr=reps[:,i,z]
            rows.append(dict(n=n,sigma=s,line=line,fixed=base[i].argmax()+1,fixed_prob=base[i].max(),
                z=z+1,prob=m[i,z],second=second+1,alt=m[i,second],outside=1-m[i].sum(),
                min4=rr.min(),max4=rr.max(),**{f'num{k+1}':v for k,v in enumerate(m[i])}))
        for label,x in par.items():
            r=pw if label=='P' else w
            ids=x.argsort()
            def quant(w):
                return x[ids[np.searchsorted(w[ids].cumsum(),[.05,.5,.95])]]
            low,mid,high=quant(r)
            l0,m0,h0=quant(np.full(len(r),1/len(r)))
            props.append(dict(n=n,sigma=s,parameter=label,prior05=l0,prior50=m0,prior95=h0,q05=low,q50=mid,q95=high))
        diag.append(dict(n=n,sigma=s,ess=1/(w@w),max_weight=w.max(),K=m.sum(),
                   max_diff=max(np.ptp(reps,axis=0).ravel()),corr_D_c=np.cov(g[:,5],c,aweights=w,ddof=0)[0,1]/
                   np.sqrt(np.prod(np.diag(np.cov(g[:,5],c,aweights=w,ddof=0))))))
    for name,r in [('parameters',props),('assign',rows),('diagnosis',diag)]:
        save(f'geom_{name}_{n}.csv',r)
    return rows,props

def chart(rows,props):
    fig,(ax,bx)=plt.subplots(1,2,figsize=(12,5.6),layout='constrained',gridspec_kw={'width_ratios':[1.1,1]})
    for j,(s,color) in enumerate(zip(['0.8','1.6'],['#126c73','#c75827'])):
        data=[r for r in rows if r['sigma']==s]
        y=np.arange(9)+.32*(j-.5)
        ax.barh(y,[r['prob']*100 for r in data],color=color,height=.29,label=f'σ = {s.replace(".",",")} МГц')
        for h,row in zip(y,data):
            ax.text(row['prob']*100+1,h,'№'+str(row['z']),fontsize=9,va='center')
        par=[r for r in props if r['sigma']==s and r['parameter'] in NAMES+['P','c']]
        for i,r in enumerate(par):
            h=i+.29*(j-.5)
            if j==0:bx.plot([0,1],[i,i],lw=9,color='.9',solid_capstyle='butt')
            x=(np.array([r['q05'],r['q50'],r['q95']])-r['prior05'])/(r['prior95']-r['prior05'])
            bx.plot(x[[0,2]],[h,h],color=color,lw=2.3)
            bx.plot(x[1],h,'o',color=color,ms=5)
    ax.set(yticks=np.arange(9),yticklabels=names,xlim=(0,114),xticks=np.arange(0,101,20),
           title='Самый вероятный номер для каждой линии',xlabel='Вероятность номера, %')
    ax.legend(loc='upper center',ncol=2,bbox_to_anchor=(.5,-.13),frameon=False)
    bx.set(yticks=np.arange(10),yticklabels=['Радиус ЖИГ','Толщина ЖИГ','Буфер','Длина ГГГ / R','Ширина ГГГ / R','Толщина ГГГ','Сдвиг x / R','Сдвиг y / R','Отклик c','Масштаб P'],
          title='Как данные уточнили параметры',xticks=[0,.5,1],xticklabels=['5%','50%','95%'],xlabel='Положение относительно исходного интервала')
    bx.text(.5,-.14,'Серый — исходные 90%, цвет — 90% после инверсии',transform=bx.transAxes,ha='center',fontsize=9)
    for panel in (ax,bx):
        panel.invert_yaxis()
        panel.spines[['top','right']].set_visible(False)
        panel.grid(axis='x',alpha=.16)
    fig.savefig(ROOT.parent.parent/'presentation/geometry_inversion.png',dpi=155)

if __name__=='__main__':
    rows,props=summary(*map(int,sys.argv[1:]))
    if int(sys.argv[1])==321:chart(rows,props)

