"""Ключевые сравнения на данных, не использованных при оценке повёрнутого поля."""
import numpy as np
import matplotlib.pyplot as plt
from response_test import ROOT,SCAN,rms,save

BLUE, RED, GREEN, GREY='#175e9c','#c15424','#007b6e','#626f81'
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,
        'font.size':10,'axes.titlesize':12,'axes.titleweight':'bold',
        'axes.titlelocation':'left','axes.titlepad':11,'legend.frameon':False})

def read_csv(name):
    """Таблица с именованными столбцами."""
    return np.genfromtxt(ROOT/'results'/(name+'.csv'),names=True,dtype=None,encoding='utf-8',delimiter=',')

def subset(data,num):
    """Только интервалы полей, на которых параметры этой модели не настраивались."""
    z=data[(data['side']==193)&(data['num']==num)&(data['case']=='uniform')&
        (data['train']!='all')&(data['test']==1)]
    return np.sort(z,order=['T','H'])

def point_error(z):
    """Ошибка двух отстроек и ошибка их разности."""
    e=np.column_stack([z['lo']-z['obslo'],z['hi']-z['obshi']])
    return rms(e),rms(np.diff(e)),rms(e.mean(1))

def stats(data):
    """Сравнить также с постоянным расщеплением и переносом линейного закона."""
    rows=[]
    for num in [0,2,3]:
        a=subset(data,num)
        for t in [.0205,10,0]:
            z=a[a['T']==t] if t else a[(a['T']>=2)&(a['T']<=9)]
            pair,gap,mid=point_error(z)
            if t:
                pred=[]
                for b in z:
                    train=z[z['train']!=b['train']]
                    y=train['obshi']-train['obslo']
                    pred.append([y.mean(),np.polyval(np.polyfit(train['H'],y,1),b['H'])])
                err=np.array(pred)-(z['obshi']-z['obslo'])[:,None]
                const,linear=rms(err[:,0]),rms(err[:,1])
            else:const=linear=np.nan
            raw={}
            for key in ['cg','qg']:
                diff=[]
                for b in z:
                    m=SCAN[(SCAN['H']==b['H'])&(abs(SCAN['T']-b['T'])<.001)][key]
                    if np.isfinite(m).all():diff.append(m.mean()-b['gap'])
                raw[key]=rms(np.array(diff))
            rows.append(dict(num=num,T=t if t else '2-9',count=len(z),pair=pair,gap=gap,mid=mid,
                           constant=const,linear=linear,**raw))
    save('gap_controls.csv',rows)
    print(*rows[:6],sep='\n')

def mainplot(data):
    """На всех графиках сравнивать одни и те же два низших возбуждённых уровня."""
    fig,ax=plt.subplots(2,2,figsize=(11.4,7.1),layout='constrained')
    d0,d2=subset(data,0),subset(data,2)
    for a in ax.flat:
        a.grid(alpha=.2)
        a.set_axisbelow(True)
    def draw(a,z,field,color,label,style):
        for j,part in enumerate(['right','left']):
            b=z[z['train']==part]
            b=b[b['H']<=4100]
            a.plot(b['H'],field(b),style,color=color,lw=2,label=label if j==0 else None)
    a=ax[0,0]
    a.set_title('Расщепление при 20,5 мК')
    a.set(xlabel='Метка поля, Э',ylabel='Разность частот, МГц')
    for num,z,color,title in [(0,d0,GREY,'ГГГ'),(2,d2,BLUE,'ГГГ и анизотропия')]:
        k=z[z['T']==.0205]
        for j,(lo,hi) in enumerate([(3300,3600),(3650,4100),(4350,5100)]):
            b=k[(k['H']>=lo)&(k['H']<=hi)]
            a.plot(b['H'],b['gap'],color=color,lw=2,label=title if not j else None)
    a.scatter(k['H'],k['obshi']-k['obslo'],s=20,facecolors='white',edgecolors='k',label='Измерение',zorder=4)
    a.legend(ncol=3,fontsize=9,loc='center left')
    a=ax[0,1]
    a.set_title('При нагреве от 20,5 мК до 10 К')
    a.set(xlabel='Метка поля, Э',ylabel='Изменение расщепления, МГц')
    a.axhline(0,color='.45',lw=1)
    for key,color,label,marker in [('cg',GREY,'Комплексный сигнал','x'),('gap',BLUE,'Два лоренцевых провала','o')]:
        points=[]
        for z in SCAN[SCAN['T']>9.9]:
            y=SCAN[(SCAN['T']<.021)&(SCAN['H']==z['H'])][key]
            if np.isfinite(y).all() and np.isfinite(z[key]):points.append([z['H'],z[key]-y.mean()])
        a.scatter(*np.array(points).T,color=color,label=label,marker=marker,s=24)
    a.legend(fontsize=9)
    a=ax[1,0]
    a.set_title('Нагрев при 3500 Э')
    a.set(xlabel='Температура, К',ylabel='Разность частот, МГц')
    for z,col,label in [(d0,GREY,'ГГГ'),(d2,BLUE,'ГГГ и анизотропия')]:
        b=z[(z['H']==3500)&(z['T']>=2)]
        a.plot(b['T'],b['gap'],'o-',ms=3,color=col,label=label,lw=2)
    a.scatter(b['T'],b['obshi']-b['obslo'],s=25,facecolors='white',edgecolors='k',label='Измерение',zorder=4)
    a.legend(fontsize=9,ncol=3,loc='lower left')
    a.set(ylim=(2.25,6.45),xticks=[2,4,6,8,10])
    a=ax[1,1]
    a.set_title('Где находится вся пара при 20,5 мК')
    a.set(xlabel='Метка поля, Э',ylabel='Середина пары от $B_1$, МГц')
    for z,col,label,style in [(d0,GREY,'ГГГ','-'),(d2,BLUE,'ГГГ и анизотропия','--')]:
        k=z[(z['T']==.0205)&(z['H']<=4100)]
        draw(a,k,lambda b:(b['lo']+b['hi'])/2,col,label,style)
    a.scatter(k['H'],(k['obslo']+k['obshi'])/2,facecolors='white',edgecolors='k',s=22,label='Измерение')
    a.legend(fontsize=9,ncol=3,loc='center left')
    fig.savefig(ROOT/'figures'/'gap_transfer.png',dpi=180,bbox_inches='tight')
    plt.close(fig)

def maps():
    """Поворот осей двух профилей. Для каждой карты собственный единичный максимум."""
    z=read_csv('strain_modes')
    arr=np.load(ROOT/'arrays'/'strain_modes.npz')
    fig,axes=plt.subplots(2,3,figsize=(8.6,5.4),layout='constrained')
    for i,k in enumerate([1,2]):
        for j,t in enumerate([.0205,2,10]):
            a=axes[i,j]
            b=z[(z['k']==k)&(z['T']==t)][0]
            data=arr[f't{t}_{k}']
            y,x=np.indices(data.shape)
            mask=(x-64)**2+(y-64)**2>(64.5)**2
            im=a.imshow(np.ma.array(data,mask=mask),origin='lower',extent=(-1,1,-1,1),
                    cmap='magma',vmin=0,vmax=1)
            phi=np.deg2rad(b['axis'])
            l=np.array([-.96,.96])
            a.plot(l*np.cos(phi),l*np.sin(phi),'--',color='#77f3f5',lw=1.5)
            if not j:a.set_ylabel('Нижняя' if i==0 else 'Верхняя',weight='bold')
            if not i:a.set_title(['20,5 мК','2 К','10 К'][j],loc='center')
            a.set_xlabel(f"Ось {b['axis']:.0f}°    ·    $|m|=1$  {b['share']:.0%}")
            a.set(xticks=[],yticks=[])
            for spine in a.spines.values():spine.set_visible(False)
    fig.colorbar(im,ax=axes.ravel().tolist(),label='Относительная амплитуда',shrink=.73)
    fig.savefig(ROOT/'figures'/'strain_profiles.png',dpi=170,bbox_inches='tight')
    plt.close(fig)

def checks():
    """Сопоставить ширину экспериментальных линий и потери из модели ГГГ."""
    a=read_csv('ac_loss')
    q=a[(a['side']==129)&(a['train']=='all')]
    fig,(ax,bx)=plt.subplots(1,2,figsize=(10,3.55),layout='constrained')
    for k,color,title in [('w',RED,'Расчёт потерь ГГГ'),('obs',BLUE,'Измерение')]:
        ax.scatter(q['H'],q[k+'1'],s=22,color=color,label=title)
        ax.scatter(q['H'],q[k+'2'],s=21,facecolors='none',edgecolors=color)
    ax.set(xlabel='Метка поля, Э',ylabel='Полуширина, МГц',ylim=(0,11))
    ax.set_title('Ширины обеих линий при 20,5 мК')
    ax.legend(loc='center left',fontsize=9)
    z=read_csv('angle_b1')
    for side,st,lab in [(41,'o-','Сетка 41 × 41'),(65,'x','Сетка 65 × 65')]:
        v=np.sort(z[z['side']==side],order='angle')
        bx.plot(v['angle'],v['rms'],st,color=GREEN if side==41 else RED,ms=5 if side==41 else 9,label=lab)
    bx.set(xlabel='Отклонение от нормали, градусы',ylabel='Отклонение от прямой, МГц',yscale='log')
    bx.set_title('Поле из первой линии при 10 К')
    bx.legend(fontsize=9)
    for axis in (ax,bx):axis.grid(alpha=.2)
    fig.savefig(ROOT/'figures'/'loss_angle.png',dpi=180,bbox_inches='tight')
    plt.close(fig)

if __name__=='__main__':
    data=read_csv('strain_points')
    stats(data);mainplot(data);maps();checks()
