"""Спектр и таблица для девяти ветвей при 3500 Э."""
import csv
import numpy as np
import matplotlib.pyplot as plt
from cold_weak import tracks,ROOT,H,Y,labels
from cold_fit import F

a=np.load(ROOT/'arrays/weak_spectra.npz')
i=list(H).index(3500)
x,y=a['f'][i],a['y'][i]
offset=np.r_[0,Y[i,:6],tracks(a['f'],a['y'],.015)[i]]
names=['B1','B2−','B2+','B3','B4−','B4+','B5','B6','B7','B8']
tex=['$B_'+s[1]+('^'+s[2] if len(s)>2 else '')+'$' for s in names]
dst=ROOT.parent.parent/'presentation'
rows=[r for r in csv.DictReader(open(ROOT/'results/weak_probs_193.csv')) if (r['threshold'],r['sigma'],r['length'])==('0.015','0.8','200')]
assert [r['line'] for r in rows]==list(labels)
with open(dst/'nine_lines.csv','w',encoding='utf-8-sig') as file:
    writer=csv.writer(file,delimiter=';')
    writer.writerow(['Линия','Частота, МГц','Отстройка, МГц','№ моды','Вероятность, %','Без назначения, %'])
    for j,r in enumerate(rows,1):
        writer.writerow([names[j],round(F[i]+offset[j],2),round(offset[j],2),r['z'],round(100*float(r['prob']),1),round(100*float(r['outside']),1)])
        print(names[j],round(F[i]+offset[j],2),round(offset[j],2))
fig=plt.figure(figsize=(12,6.6),layout='constrained')
grid=fig.add_gridspec(2,3,height_ratios=[1.35,1],width_ratios=[1,1,1.7])
for k,(ax,l,r) in enumerate([(fig.add_subplot(grid[0,:]),-12,220),(fig.add_subplot(grid[1,0]),34,58),(fig.add_subplot(grid[1,1]),108,132),(fig.add_subplot(grid[1,2]),163,218)]):
    use=(x>=l)&(x<=r)
    z=-y[use].min()
    ax.plot(x[use],y[use],color='#153957',lw=1.45)
    ax.set(xlim=(l,r),ylim=(-1.08*z,.29*z))
    ax.spines[['right','top']].set_visible(False)
    ax.grid(axis='y',alpha=.16)
    for j,v in enumerate(offset):
        if not l<v<r:continue
        color='#636e7b' if j==0 else '#b9441c'
        ax.vlines(v,-1.08*z,.105*z,color=color,lw=1,ls='--',alpha=.8)
        shift=(-2.2 if j in [1,4] else 2.2 if j in [2,5] else 0) if not k else 0
        ax.text(v+shift,.135*z,tex[j],ha='center',va='bottom',color=color,fontsize=12)
    if k<2:ax.set_ylabel('Передача, дБ')
    if k==0:ax.set_title('ЖИГ  ·  3500 Э  ·  20,5 мК       Опорная частота $B_1$ = 1889,22 МГц',loc='left',pad=10,fontsize=15)
    else:ax.set_title(['','Вторая группа','Четвёртая группа','Слабые линии после $B_5$'][k],fontsize=12)
fig.supxlabel('Отстройка от первой линии, МГц',fontsize=12)
for ext in ['png','pdf']:fig.savefig(dst/('nine_lines.'+ext),dpi=185)
fig.savefig('/tmp/nine_preview.png',dpi=85)
