"""Спектр и таблица для девяти ветвей при 3500 Э."""
import numpy as np
import matplotlib.pyplot as plt
from inputs import tracks,ROOT,H,Y,labels
from inputs import F

def spectrum():
    """Измеренная передача при 3500 Э и три увеличенных окна с уточнёнными центрами."""
    a=np.load(ROOT/'arrays/weak_spectra.npz')
    i=list(H).index(3500)
    x,y=a['f'][i],a['y'][i]
    offset=np.r_[0,Y[i,:6],tracks(a['f'],a['y'],.015)[i]]
    names=['B1','B2−','B2+','B3','B4−','B4+','B5','B6','B7','B8']
    tex=['$B_'+s[1]+('^'+s[2] if len(s)>2 else '')+'$' for s in names]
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
        if k==0:ax.set_title('ЖИГ  ·  3500 Э  ·  20,5 мК       Опорная частота $B_1$ = %.2f МГц' % F[i],loc='left',pad=10,fontsize=15)
        else:ax.set_title(['','Вторая группа','Четвёртая группа','Слабые линии после $B_5$'][k],fontsize=12)
    fig.supxlabel('Отстройка от первой линии, МГц',fontsize=12)
    return fig

if __name__=="__main__":
    dst=ROOT.parent.parent/'presentation'/'figures'
    fig=spectrum()
    for ext in ['png','pdf']:
        fig.savefig(dst/('nine_lines.'+ext),dpi=185)
