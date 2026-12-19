"""Исключённые из подбора линии. График для доклада."""
import csv
import numpy as np
from matplotlib import pyplot as plt
from compare import ROOT,BR,save
rows=[]
for source in ['talk_held_193','talk_held_129','first_talk_held_129']:
    with open(ROOT/'results'/f'{source}.csv') as fp:
        data=list(csv.DictReader(fp))
    for j,b in enumerate(BR):
        for method in ['free','anis','warm']:
            for block in ['low','high']:
                group=[r for r in data if r['method']==method and r['block']==block and
                       r['branch']==b and int(r['skip'])==(5 if j<2 else j)]
                r=group[0]
                rows.append(dict(source=source,method=method,train=block,branch=b,P=r['P'],
                    best=r['best'],other=r['second'],rmse=r['rmse'],runner=r['runner'],
                    wins=sum(q['nearest']==r['best'] for q in group),total=len(group)))
save('talk_stability.csv',rows)
with open(ROOT/'results'/'talk_held_193.csv') as fp:data=list(csv.DictReader(fp))
fig,axs=plt.subplots(1,3,figsize=(13,4.7))
fig.subplots_adjust(left=.065,right=.985,wspace=.23,top=.78,bottom=.24)
titles=['Нижняя линия $B_2$','Верхняя линия $B_2$','Линия $B_3$']
for j,ax in enumerate(axs):
    v=[r for r in data if r['method']=='free' and r['branch']==BR[j] and int(r['skip'])==(5 if j<2 else j)]
    err=np.sqrt(np.mean([(float(r['obs'])-float(r['pred']))**2 for r in v]))
    ax.set_title(titles[j]+f'  ·  № {v[0]["best"]}',fontsize=13,fontweight='bold',pad=10)
    for block in ['high','low']:
        subset=[r for r in v if r['block']==block]
        h=np.array([float(r['H']) for r in subset])
        for name,c,label in [('other','#ba6636','Второй кандидат'),('pred','#007871','Лучший кандидат'),('obs','#14263f','Измерение')]:
            y=np.array([float(r[name]) for r in subset])
            ax.plot(h,y,{'other':'--','pred':'-','obs':'o'}[name],c=c,lw=2,ms=4.5,label=label if block=='high' else None)
    ax.axvspan(4100,4350,color='#f1f3f5',zorder=-3)
    ax.grid(alpha=.15)
    ax.set_xlabel('Поле, Э')
    ax.spines[['right','top']].set_visible(False)
    ax.text(.5,-.29,('RMSE %.2f МГц'%err).replace('.',','),transform=ax.transAxes,ha='center',fontsize=11)
axs[0].set_ylabel('Отстройка от первой линии, МГц')
fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False,fontsize=12)
fig.savefig(ROOT.parent.parent/'presentation'/'mode_check.png',dpi=180,bbox_inches='tight')
