"""Построить разметку статьи, карту поля и независимые проверки по B2."""
import csv, subprocess, tempfile
from pathlib import Path
import numpy as np
from matplotlib import pyplot as plt
from photo_scan import vertices
from photo_edges import CORNERS, ROOT
from compare import H,Y,predict,FOLDS,prism,GAMMA,rms,save

ink='#193852';blue='#136495';green='#008577';red='#bd4e26'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.labelcolor':ink,'axes.titlecolor':ink,'axes.titleweight':'bold',
                     'font.family':'DejaVu Sans','axes.edgecolor':'#62778a'})
def read(file):
    """Получить числовые поля CSV без изменения текстовых индексов."""
    with open(ROOT/'results'/file) as fp:
        return [{k:(v if k in ['config','case','train','ranks'] else float(v)) for k,v in row.items()}
                for row in csv.DictReader(fp)]
def plot_geometry(pdf):
    """Показать, какие именно точки отнесены к диску и к углам кристалла."""
    fig,axes=plt.subplots(1,2,figsize=(10,4.7),layout='constrained')
    with tempfile.TemporaryDirectory() as td:
        stem=Path(td)/'img'
        subprocess.run(['pdfimages','-j','-f','2','-l','4',str(pdf),str(stem)],check=True)
        for ax,num,key,window,title in zip(axes,[0,2],CORNERS,[(753,1345,565,16),(316,533,264,83)],
                   ['Рис. 1b  ·  Образец','Рис. 3a  ·  На волноводе']):
            ax.imshow(plt.imread(f'{stem}-{num:03d}.jpg'),interpolation='nearest')
            pts=np.loadtxt(ROOT/'arrays'/f'rim_{key}.csv',delimiter=',',skiprows=1)
            ax.plot(*pts.T,'.',color='#6affef',ms=2.2)
            ax.plot(*CORNERS[key][[0,1,2,3,0]].T,'o--',color='#fb5120',ms=5,mec='white',lw=1.5)
            ax.set(xlim=window[:2],ylim=window[2:],title=title,xlabel='Координата на рисунке, пиксели')
            ax.set_aspect('equal')
        axes[0].set_ylabel('Координата на рисунке, пиксели')
    fig.suptitle('Оранжевый контур — предполагаемый край ГГГ. Бирюзовые точки — граница ЖИГ',fontsize=12,color=ink)
    fig.savefig(ROOT/'figures/photo_outline.png',dpi=180)
    plt.close(fig)

def maps(row):
    """Сравнить две геометрии и изобразить поле для измеренных размеров."""
    fig,axes=plt.subplots(1,2,figsize=(10,4.3),layout='constrained')
    ax=axes[0]
    for key,color,label in [('1b',blue,'Рис. 1b'),('3a',red,'Рис. 3a')]:
        v=vertices(key)
        ax.plot(*v[[0,1,2,3,0]].T,'o-',color=color,ms=4,label=label)
    ax.add_patch(plt.Circle((0,0),1,facecolor='#e0f1ee',edgecolor=green,lw=2))
    ax.text(0,0,'ЖИГ\nØ 2 мм',color=ink,ha='center',va='center',weight='bold')
    ax.set(title='Два контура в масштабе диска',xlabel='мм',ylabel='мм',aspect='equal',xlim=(-2.45,2.45),ylim=(2.3,-2.25))
    ax.legend(loc='lower center',ncols=2,frameon=False,bbox_to_anchor=(.5,-.35))
    a,b,d,dx,dy,m=[row[k] for k in ('Lx','Ly','D','dx','dy','M_mT')]
    ax=axes[1]
    z=np.linspace(-1,1,401)
    x,y=np.meshgrid(z,z)
    field=m*prism(x+dx,y+dy,.01274,(a,b,d))[2]
    field[x*x+y*y>1]=np.nan
    print('µ0H, mT (min, center, max)',np.nanmin(field),field[200,200],np.nanmax(field))
    im=ax.imshow(field,extent=(-1,1,1,-1),cmap='viridis')
    ax.contour(z,z,field,levels=6,colors='white',linewidths=.6,alpha=.6)
    ax.scatter([0,-dx],[0,-dy],s=28,c=['white','#ff9e56'],edgecolors='k',linewidth=.6)
    ax.set(title='Поле подложки по рис. 3a',xlabel='мм',ylabel='мм',xticks=[-1,-.5,0,.5,1],yticks=[-1,-.5,0,.5,1])
    fig.colorbar(im,ax=ax,label=r'$\mu_0 H_{\mathrm{ГГГ},z}$, мТл',shrink=.86)
    fig.savefig(ROOT/'figures/photo_field.png',dpi=170)
    plt.close(fig)

def comparison():
    """Проверить зазор и среднее положение пары без подстройки под B₂."""
    sel=read('photo_thermal_selection.csv')
    chosen=next(r for r in sel if r['case']=='mount' and r['train']=='all')
    maps(chosen)
    points=read('photo_thermal_fields.csv')
    ts=read('warm_lines.csv')
    fig,axes=plt.subplots(1,3,figsize=(12.7,4.1),layout='constrained')
    for ax in axes:
        ax.grid(alpha=.22)
        ax.set_axisbelow(True)
    rows=[]
    for j,key in enumerate(['low','high']):
        val=~FOLDS[key]
        f=predict('base',~val)[0][0]
        base=f[val,1:3]-f[val,:1]
        cases={'base':base}
        for name in ['mount','center','first','polygon']:
            q=[r for r in points if r['case']==name and r['train']==key]
            assert np.array_equal([r['H'] for r in q],H[val])
            cases[name]=np.array([[r['lo'],r['hi']] for r in q])
        obs=Y[val,:2]
        for name,pr in cases.items():
            e=pr-obs
            rows.append(dict(case=name,train=key,pair=rms(e),gap=rms(np.diff(e,axis=1)),mean=rms(e.mean(1)),
                             mean_bias=np.nanmean(e.mean(1))))
        for ax,fn,title in [(axes[0],lambda y:y.mean(1),'Середина пары от B₁'),(axes[1],lambda y:y[:,1]-y[:,0],'Интервал внутри пары')]:
            for y,style,color,name in [(obs,'o',ink,'Опыт'),(cases['mount'],'-',red,'ГГГ по рис. 3a'),(base,'--',blue,'Однородное поле')]:
                ax.plot(H[val],fn(y),style,color=color,ms=4,lw=2,label=name if not j else '')
            ax.set(title=title,xlabel='Метка поля, Э',ylabel='МГц',xticks=[3500,4000,4500,5000])
    save('photo_pair.csv',rows)
    axes[0].legend(fontsize=8,frameon=False,loc='best')
    ax=axes[2]
    t=[r for r in ts if r['H']==3500]
    ax.plot([a['T'] for a in t],[a['lorentz_gap'] for a in t],'o',color=ink,ms=5,label='Опыт, лоренцевы центры')
    ax.plot([a['T'] for a in t],[a['complex_gap'] for a in t],'x',color=green,ms=6,label='Опыт, комплексный $S_{21}$')
    q=sorted([p for p in points if p['case']=='mount' and p['train']=='T' and p['H']==3500],key=lambda p:p['T'])
    ax.plot([p['T'] for p in q],[p['gap'] for p in q],'-',color=red,lw=2,label='ГГГ по рис. 3a')
    ax.set(title='Интервал при 3500 Э',xlabel='Температура, К',ylabel='МГц',xticks=[2,4,6,8,10],ylim=(2.5,7.6))
    ax.legend(fontsize=8,loc='upper center',frameon=False)
    fig.savefig(ROOT/'figures/photo_test.png',dpi=175)
    plt.close(fig)

if __name__=='__main__':
    import sys
    if len(sys.argv)>1: plot_geometry(sys.argv[1])
    comparison()

