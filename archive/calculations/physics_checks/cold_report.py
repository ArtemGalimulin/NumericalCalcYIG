"""График к докладу и сводка точности без смешивания обучения и проверки."""
import csv,sys
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Circle
from cold_fit import ROOT,save,labels,core,rms

def read(part,side):
    """Таблица одного расчёта."""
    with open(ROOT/'results'/f'cold_mono_{part}_{side}.csv') as f:return list(csv.DictReader(f))

def report(side):
    """Объединить ошибки отдельных спектров с одинаковым весом каждого провала."""
    out=[]
    rows=read('held',side)
    for disk in ('0','1'):
        for method in ('small','large','in'):
            sub=[r for r in rows if r['disk']==disk and
                 ('small' if r['train']=='0' else 'in' if r['block']=='3350-5000' else 'large')==method]
            assert len(sub)==134
            for b in ['all',*labels[core]]:
                a=[r for r in sub if b=='all' or r['line']==b]
                err=np.array([float(r['error']) for r in a])
                out.append(dict(disk=disk,method=method,line=b,count=len(a),z=' '.join(map(str,sorted(set(int(r['z']) for r in a)))),
                                rmse=rms(err),mae=abs(err).mean()))
    save(f'cold_summary_{side}.csv',out)
    print(*[r for r in out if r['line']=='all'],sep='\n')
    v=read('modes',side)
    pic=np.load(ROOT/'arrays'/f'cold_coldpics_{side}.npz')
    selected=[r for r in rows if r['disk']=='0' and r['train']=='0']
    diagnostics=[]
    for b in labels[core]:
        h,e=np.array(sorted((float(r['H']),float(r['error'])) for r in selected if r['line']==b)).T
        pair=np.diff(h)==50
        diagnostics.append(dict(line=b,mean=e.mean(),pairs=pair.sum(),
                                correlation=np.corrcoef(e[:-1][pair],e[1:][pair])[0,1]))
    save(f'cold_residuals_{side}.csv',diagnostics)
    fig,ax=plt.subplots(2,5,figsize=(14,5.9))
    fig.subplots_adjust(hspace=.37,wspace=.31,top=.82,bottom=.10,left=.06,right=.99)
    for j,(b,title) in enumerate(zip(labels[core],[r'$B_2^-$',r'$B_2^+$',r'$B_3$',r'$B_4^+$',r'$B_5$'])):
        a=[r for r in selected if r['line']==b]
        z=int(next(r['z'] for r in rows if r['block']=='3350-5000' and r['line']==b and r['disk']=='0'))
        r=next(r for r in v if r['block']=='all' and int(r['rank'])==z)
        c=pic[str(z)]
        c=c/c.ravel()[abs(c).argmax()]
        panel=ax[0,j]
        panel.imshow(c.real,cmap='RdBu_r',vmin=-1,vmax=1,extent=(-1,1,-1,1),origin='lower')
        panel.add_patch(Circle((0,0),1,fill=False,color='.6',lw=.8))
        panel.axis('off')
        panel.set_title(title+f'    № {z}',fontsize=15,pad=7)
        panel.text(.5,-.14,r'$|m|='+r['order']+'$'+f"  ·  {float(r['share'])*100:.0f}%",ha='center',transform=panel.transAxes,fontsize=11)
        panel=ax[1,j]
        for field in sorted(set(r['block'] for r in a)):
            t=[r for r in a if r['block']==field]
            h=[float(r['H']) for r in t]
            panel.plot(h,[float(r['pred']) for r in t],'-s',ms=3,color='#008276',lw=1.6)
            panel.plot(h,[float(r['obs']) for r in t],'o',ms=4,color='#182a41')
        panel.grid(alpha=.15)
        panel.spines[['right','top']].set_visible(False)
        panel.tick_params(labelsize=9)
        panel.set_xticks([3500,4100,4900])
        panel.set_xlabel('Поле, Э')
        e=rms(np.array([float(r['error']) for r in a]))
        panel.set_title(f'RMSE {e:.2f} МГц'.replace('.',','),fontsize=11)
    ax[1,0].set_ylabel('Отстройка, МГц')
    fig.legend(ax[1,0].lines[:2],['Расчёт на исключённых полях','Эксперимент при 20,5 мК'],loc='upper center',ncol=2,frameon=False,fontsize=13)
    fig.savefig(ROOT.parent.parent/'presentation'/f'cold_modes_{side}.png',dpi=155,bbox_inches='tight')
    plt.close(fig)
def extra_line(side):
    """Показать два предсказания без использования обоих провалов B4 при выборе параметров."""
    rows=read('points',side)
    fig,axes=plt.subplots(1,2,figsize=(9,3.55),sharey=True,layout='constrained')
    for ax,block,title in zip(axes,['high','all'],['Только 4350–5000 Э','Все 30 полей']):
        data=[r for r in rows if r['line']=='B4−' and r['block']==block and r['excluded']=='B4']
        h=[int(r['H']) for r in data]
        for rank,col in [(6,'#16796c'),(7,'#ad5522')]:
            freq=[float(r['pred' if int(r['best'])==rank else 'other']) for r in data]
            assert all({int(r['best']),int(r['second'])}=={6,7} for r in data)
            ax.plot(h,freq,'-' if rank==6 else '--',lw=2,color=col,label=f'№ {rank}')
        ax.plot(h,[float(r['obs']) for r in data],'o',ms=5,color='#192c43',label=r'Опыт $B_4^-$')
        ax.set(title=title,xlabel='Поле, Э',xticks=h)
        ax.tick_params(labelsize=9)
        ax.spines[['right','top']].set_visible(False)
        ax.grid(alpha=.15)
        ax.legend(ncol=3,fontsize=9,frameon=False,loc='lower center')
    axes[0].set_ylabel('Отстройка от первой линии, МГц')
    axes[0].set_ylim(109.8,121.8)
    fig.suptitle(r'По каким полям определены параметры без группы $B_4$',fontsize=13)
    fig.savefig(ROOT.parent.parent/'presentation'/f'cold_extra_{side}.png',dpi=165)
    plt.close(fig)


if __name__=='__main__':
    report(int(sys.argv[1]))
    extra_line(int(sys.argv[1]))
