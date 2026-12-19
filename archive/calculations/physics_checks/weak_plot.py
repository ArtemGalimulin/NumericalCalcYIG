"""Профили для совместного решения девяти ветвей и проверка переноса без смены номера."""
import csv
import numpy as np
from matplotlib import pyplot as plt
from cold_weak import tracks,ROOT,H,Y,labels,save
from cold_fit import direct,Table,F,frequencies,CENTER
from cold_profiles import problem,decompose

def show():
    """Вычислить профили при 3500 Э и сравнить с кандидатами из другого диапазона."""
    a=np.load(ROOT/'arrays/weak_spectra.npz')
    y=tracks(a['f'],a['y'],.015)
    rows=[r for r in csv.DictReader(open(ROOT/'results/weak_tests_193.csv'))
          if r['count']=='9' and r['threshold']=='0.015' and r['tag']=='fit']
    tab=Table(193,'z')
    models={};results=[]
    for block in ['low','high','all']:
        records=[r for r in rows if r['block']==block]
        p,c=float(records[0]['P']),float(records[0]['ratio'])
        d,x=direct(tab,F/p,c)
        models[block]=d*p
        mask={'low':H>=4350,'high':H<=4100,'all':H>0}[block]
        for r in records:
            j=list(labels[6:]).index(r['name'])
            z=int(r['z'])
            ok=mask&np.isfinite(y[:,j])
            if ok.any():
                err=p*d[ok,z-1]-y[ok,j]
                results.append(dict(train=block,line=r['name'],z=z,n=len(err),rmse=np.mean(err**2)**.5))
    save('weak_fixed.csv',results)
    disk,W,calc=problem(193)
    k,E,_,_=calc(x[3]*(1+CENTER*c),c*x[3],'z',True)
    f,V=frequencies((k,0,None),0.,0.,40,True)
    fig,ax=plt.subplots(2,3,figsize=(10,5.7),layout='constrained',height_ratios=[1,1.05])
    info=[]
    for j,r in enumerate(records):
        z=int(r['z'])
        q,b=np.split(V[:,z],2)
        profile=np.einsum('ain,in->na',E[:2],np.stack([W@q,W@b]))
        desc,grid=decompose(disk,profile)
        info.append(dict(z=z,measured=y[3,j],pred=p*(f[z]-f[0]),**desc))
        g=grid/grid.ravel()[abs(grid).argmax()]
        ax[0,j].imshow(g.real,cmap='RdBu_r',vmin=-1,vmax=1,origin='lower')
        ax[0,j].axis('off')
        ax[0,j].set_title(f'B{6+j}   ·   № {z}   ·   |m| = {desc["order"]} ({desc["share"]:.0%})')
        panel=ax[1,j]
        for l,(order,style) in enumerate([(z,'-'),(int(r['runner']),'--')]):
            for h,mask in enumerate([H<=4100,H>=4350]):
                panel.plot(H[mask],models['all'][mask,order-1],style,color=['#08796d','#ad5227'][l],
                           label=f'№ {order}' if h==0 else None)
        panel.scatter(H,y[:,j],s=17,c='#172940',label='Измерено',zorder=4)
        panel.set(xlabel='Поле, Э',xticks=[3400,3900,4400,4900])
        panel.grid(alpha=.2)
        panel.legend(frameon=False,fontsize=8)
    ax[1,0].set_ylabel('Отстройка от первой линии, МГц')
    fig.savefig(ROOT.parent.parent/'presentation/weak_modes.png',dpi=165)
    save('weak_profiles.csv',info)
    print(info,results)

if __name__=='__main__':show()
