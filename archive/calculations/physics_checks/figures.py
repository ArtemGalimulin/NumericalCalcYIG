"""Иллюстрации для отчёта. Частоты в МГц, поле в Э."""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from summary import read,ROOT, H,Y,np, F, warm
from compare import GAMMA, predict
from prism import prism
from joint_check import GEO

navy='#173b55'
teal='#008577'
red='#c2542d'
grey='#64778a'
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,
                     'axes.labelcolor':navy,'axes.titlecolor':navy,'axes.titleweight':'bold',
                     'font.size':10,'axes.titlesize':11,'axes.edgecolor':'#8696a3',
                     'legend.frameon':False,'figure.dpi':125})
def export(fig,name):
    """Сохранить PNG без обрезания подписей."""
    fig.savefig(ROOT/'figures'/f'{name}.png',dpi=180,bbox_inches='tight')
    plt.close(fig)

def cv():
    """Проверка всех частот и отдельно расстояний от B1."""
    tests=read('tests.csv')
    chosen=read('selection.csv')
    fig,ax=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    for axis,met,k,title in zip(ax,['offset','absolute'],['all_val','rmse_abs'],
                                ['Отстройки от первой линии','Абсолютные частоты']):
        for i,key in enumerate(['low','high']):
            sub={r['case']:float(r[met]) for r in tests if r['fold']==key}
            pair=next(float(r[k]) for r in chosen if r['train']==key and r['rule']=='pair_train')
            val=[sub['base'],sub['photo'],pair]
            p=axis.barh(np.arange(3)+.19*(2*i-1),val,height=.34,color=[navy,teal][i])
            axis.bar_label(p,fmt='%.2f',padding=3,fontsize=9)
        axis.set(yticks=[0,1,2],yticklabels=['Однородное поле','ГГГ, 4 × 3,2 × 0,5 мм','ГГГ по $B_1$ и $B_2$'] if axis==ax[0] else [],
                 xlim=(0,14.4 if axis==ax[1] else 11.6),xlabel='RMSE на проверке, МГц',title=title)
        axis.invert_yaxis()
        axis.grid(axis='x',alpha=.15)
        axis.set_axisbelow(True)
    fig.legend(handles=[Line2D([],[],lw=6,color=c,label=s) for c,s in [(navy,'Обучение внизу, проверка вверху'),(teal,'Обучение вверху, проверка внизу')]],
               ncols=2,loc='outside lower center')
    export(fig,'errors')

def branches():
    """Иллюстрировать только прогнозы на чужом блоке."""
    fig,ax=plt.subplots(2,3,figsize=(11,6),layout='constrained')
    base=read('predictions.csv')
    ggg=read('joint_predictions.csv')
    for j,(a,name) in enumerate(zip(ax.flat,[r'$B_2^-$',r'$B_2^+$',r'$B_3$',r'$B_4^+$',r'$B_5$','Расщепление второй пары'])):
        for i,key in enumerate(['high','low']):
            r=[r for r in ggg if r['train']==key]
            b=[r for r in base if r['case']=='base' and r['fold']==key]
            h=np.array([float(t['H']) for t in r])
            obs=np.array([[float(t[f'obs_{l}']) for l in range(5)] for t in r])
            mod=np.array([[float(t[f'model_{l}']) for l in range(5)] for t in r])
            basevals=np.array([[float(t[label+'_prediction']) for label in ('B2-','B2+','B3','B4+','B5')] for t in b])
            for vals,lin,col,lab in [(basevals,'--',red,'Однородное поле'),(mod,'-',teal,'С полем ГГГ'),(obs,'o',navy,'Измерено')]:
                a.plot(h,vals[:,j] if j<5 else vals[:,1]-vals[:,0],lin,color=col,ms=3.7,lw=2,label=lab if i==0 else '')
        a.grid(alpha=.18)
        a.set(title=name,xticks=[3500,4000,4500,5000])
        if j%3==0:a.set_ylabel('Отстройка, МГц')
        if j>=3:a.set_xlabel('Метка поля, Э')
        if j==5:a.set_ylabel('Интервал, МГц')
    fig.legend(*ax[0,0].get_legend_handles_labels(),loc='outside lower center',ncols=3)
    export(fig,'branches')

def modes():
    """Показать асимметрию поля и пространственные амплитуды двух собственных векторов."""
    name='g42_36_6'
    geo=GEO[name]
    _,_,_,G=predict(name,H>0)
    x=np.linspace(-1,1,255)
    X,Y=np.meshgrid(x,x)
    b=prism(X,Y,.01274,geo)[2]
    dz=(b/b[127,127]-1)*G[0,3]/GAMMA/10
    dz[X*X+Y*Y>1]=np.nan
    fig,ax=plt.subplots(1,3,figsize=(10.7,3.5),layout='constrained')
    im=ax[0].imshow(dz,origin='lower',extent=(-1,1,-1,1),cmap='viridis')
    ax[0].set_title('Поле ГГГ относительно центра')
    fig.colorbar(im,ax=ax[0],shrink=.68,label='мТл')
    for j in [1,2]:
        c=np.load(ROOT/"arrays"/f'profile_{name}_{j}.npz')['c']
        a=abs(c)/abs(c).max()
        q=2*(np.arange(len(a))+.5)/len(a)-1
        a[q[:,None]**2+q[None,:]**2>=1]=np.nan
        im=ax[j].imshow(a,origin='lower',extent=(-1,1,-1,1),cmap='magma',vmin=0,vmax=1)
        ax[j].set_title(['','Первая мода пары','Вторая мода пары'][j])
    for a in ax:
        a.set(xticks=[-1,0,1],yticks=[-1,0,1],xlabel='x, мм')
        a.add_patch(plt.Circle((0,0),1,fill=False,color=navy,lw=.6))
    ax[0].set_ylabel('y, мм')
    fig.colorbar(im,ax=ax[1:],shrink=.68,label='Амплитуда / максимум')
    export(fig,'modes')

def thermal():
    """Сравнить зависимость от температуры основной линии и расщепления."""
    fig,ax=plt.subplots(1,3,figsize=(13,3.9),layout='constrained')
    pairs=read('temperature_pairs.csv')
    m=[r for r in pairs if r['H']=='3500' and float(r['T'])>=2]
    w=read('warm_predictions.csv')
    a=sorted([r for r in w if r['name']=='g42_36_6' and float(r['T'])>=2],key=lambda t:float(t['T']))
    t=[float(r['T']) for r in a]
    ax[0].plot(t,[float(r['first4000']) for r in a],color=teal,lw=2,label='Расчёт с ГГГ')
    ax[0].plot(t,[float(r['observed4000']) for r in a],'o',color=navy,ms=5,label='Измерено')
    ax[0].set(title='Первая линия при 4000 Э',ylabel='Частота, МГц')
    ax[1].plot(t,[float(r['split3500']) for r in a],color=teal,lw=2,label='Расчёт с ГГГ')
    ax[1].plot([float(r['T']) for r in m],[float(r['split']) for r in m],'o',color=navy,ms=5,label='По лоренцевым профилям')
    checks=[r for r in read('warm_lines.csv') if r['H']=='3500' and r['complex_gap']!='nan']
    ax[1].plot([float(r['T']) for r in checks],[float(r['complex_gap']) for r in checks],
               'x',ms=6,color=red,label='По комплексному $S_{21}$')
    ax[1].set(title='Расщепление второй пары при 3500 Э',ylabel='Интервал, МГц',ylim=(0,6.5))
    cloud=read('warm_shapes.csv')
    for r in cloud:
        ax[2].plot([2,4,6,8,10],[float(r[f't{i}']) for i in [2,4,6,8,10]],color=grey,alpha=.27,lw=.7)
    ax[2].plot([],[],color=grey,label='108 подложек')
    m.sort(key=lambda r:float(r['T']))
    ax[2].plot([float(r['T']) for r in m],[float(r['split']) for r in m],'o-',color=red,ms=5,lw=2,label='Измерено')
    ax[2].set(title='Все варианты при 3500 Э',ylabel='Интервал, МГц',ylim=(0,16.9))
    for a in ax:
        a.grid(alpha=.18)
        a.set(xlabel='Температура, К',xticks=[2,4,6,8,10])
        if a is ax[1]:
            a.legend(loc='lower left',fontsize=8)
        else:
            a.legend()
    export(fig,'temperature')

def raw():
    """Сравнить форму спектра при 3500 Э с фиксированными центрами."""
    fig,ax=plt.subplots(1,2,figsize=(10,3.3),layout='constrained',gridspec_kw={'width_ratios':[1.65,1]})
    for a in ax:
        for name,c,label in [('base',red,'Однородное поле'),('best',teal,'С полем ГГГ')]:
            data=np.load(ROOT/"arrays"/f'fit_{name}_1.npz')
            x=data['x']
            if name=='base':
                a.plot(x,data['y'],color=navy,lw=1.5,label='Измерено')
            a.plot(x,data['fit'].mean(axis=0),color=c,ls='--' if name=='base' else '-',alpha=.95,lw=1.35,label=label)
        a.grid(alpha=.18)
        a.set_xlabel('Отстройка от измеренной первой линии, МГц')
    ax[0].set(ylabel='Передача, дБ',title='Проход 1 при 3500 Э',xlim=(-15,216))
    ax[0].legend(loc='lower right')
    ax[1].set(title='Вторая группа крупнее',xlim=(32,60),ylim=(-.31,.05))
    export(fig,'spectrum')

if __name__=='__main__':
    cv()
    branches()
    thermal()
    modes()
    raw()
