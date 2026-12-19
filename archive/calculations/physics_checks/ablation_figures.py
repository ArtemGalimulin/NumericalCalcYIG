"""Графики сравнения на исключённых из настройки полях."""
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from ablation_summary import read,take,MODELS,TITLES,BR,ROOT,summary,H,Y
from compare import save

BLUE='#215b8a';TEAL='#007a70';ORANGE='#b64c23'
LABELS=[r'$B_2^-$',r'$B_2^+$',r'$B_3$',r'$B_4^+$',r'$B_5$']
plt.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False,
                     'axes.edgecolor':'#b4c0c6','axes.titleweight':'bold',
                     'axes.titlelocation':'left','axes.titlepad':13,'figure.facecolor':'white'})

def store(fig,name):
    """Сохранить один рисунок с подписями."""
    fig.savefig(ROOT/'figures'/f'{name}.png',dpi=180,bbox_inches='tight')
    plt.close(fig)

def errors():
    """Показать ошибку отстроек, ошибку интервала и устойчивость отдельно."""
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),width_ratios=(1.15,1,1),layout='constrained')
    for ax,key,title in zip(axes,['rmse','gap','absolute'],
                           ['Отстройки пяти линий','Расщепление $B_2$','Абсолютные частоты']):
        y=np.arange(len(MODELS))
        for step,k,color,title2 in [(-.17,'nom',BLUE,'Исходные параметры'),(.17,'wide',TEAL,'Общий масштаб выбран на обучении')]:
            values=[summary(m,193,k)[key] for m in MODELS]
            ax.barh(y+step,values,.3,color=color,label=title2)
            for i,v in enumerate(values):
                ax.text(v+.025*max(values),i+step,f'{v:.2f}'.replace('.',','),va='center',fontsize=8)
        ax.set_title(title,fontsize=11)
        ax.set_yticks(y,TITLES if ax is axes[0] else ['']*len(y))
        ax.invert_yaxis()
        ax.set(xlabel='RMSE, МГц',xlim=(0,{'rmse':11.1,'gap':6.2,'absolute':21.7}[key]))
        ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
        ax.tick_params(axis='y',length=0)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=2,frameon=False)
    store(fig,'ablation_errors')

def probabilities():
    """Максимальная вероятность отдельной моды в проверочном блоке с возможностью пропуска."""
    fig,axes=plt.subplots(2,2,figsize=(10,5.6),layout='constrained')
    cmap=LinearSegmentedColormap.from_list('freq',['#f2f6f7','#ade0d4','#08776c','#003d47'])
    values=[]
    for i,err in enumerate([.8,1.6]):
        for j,block in enumerate(['low','high']):
            ax=axes[i,j]
            mat=[]
            for m in MODELS:
                test,=take('validation',m,key='wide',train=block,full=0,sigma=err,corr=0)
                mat.append([float(test[b+'_pr']) for b in BR])
                values.append(dict(model=m,train=block,sigma=err,**{b:float(test[b+'_pr']) for b in BR},
                                    modes=' '.join(test[b+'_top'] for b in BR)))
            ax.imshow(mat,vmin=0,vmax=1,cmap=cmap,aspect='auto')
            for (r,c),v in np.ndenumerate(mat):
                t='<1' if v<.005 else '>99' if v>.995 else str(round(100*v))
                ax.text(c,r,t,ha='center',va='center',color='white' if v>.57 else '#0d3641')
            ax.set_xticks(range(len(BR)),LABELS)
            ax.set_yticks(range(len(MODELS)),TITLES if j==0 else ['']*len(MODELS))
            ax.tick_params(length=0)
            for spine in ax.spines.values():spine.set_visible(False)
            field='4350–5000' if j==0 else '3350–4100'
            sig=str(err).replace('.',',')
            ax.set_title(f'Проверка {field} Э     ·     σ = {sig} МГц',fontsize=10)
    save('ablation_validation_top.csv',values)
    store(fig,'ablation_probability')

def pair():
    """Один и тот же тест на каждой панели, без соединения точек через пропуски."""
    fig,axes=plt.subplots(1,3,figsize=(11.6,3.3),layout='constrained')
    for ax,title in zip(axes,['Нижняя линия','Верхняя линия','Расстояние между ними']):
        ax.set_title(title,fontsize=11)
        ax.set_xlabel('Метка поля, Э')
        ax.axvspan(4100,4350,color='0.94',zorder=-4)
        ax.grid(alpha=.2)
    for m,color,label in [(None,'#222222','Измерено'),('ggg',BLUE,'ГГГ'),
                          ('ggg_my',ORANGE,'ГГГ + наклон'),('ggg_stress',TEAL,'ГГГ + анизотропия')]:
        v=Y[:,:2].copy()
        if m:
            for r in take('points',m,key='wide'):
                if r['train']=='all' or r['line'] not in BR[:2]:continue
                v[list(H).index(int(r['H'])),BR.index(r['line'])]=float(r['prediction'])
        for ax,yy in zip(axes,[*v.T,v[:,1]-v[:,0]]):
            for i,mask in enumerate([H<=4100,H>=4350]):
                ax.plot(H[mask],yy[mask],'-o' if m else 'o',ms=3 if m else 4,
                        color=color,label=label if not i else None,lw=1.35,zorder=3 if m else 4)
    for ax in axes[:2]:ax.set_ylabel('Отстройка от первой, МГц')
    axes[-1].set_ylabel('Расщепление, МГц')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=4,frameon=False)
    store(fig,'ablation_pair')

if __name__=='__main__':errors();probabilities();pair()
