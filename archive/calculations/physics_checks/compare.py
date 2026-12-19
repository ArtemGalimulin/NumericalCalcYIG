"""Проверка физических гипотез на двух блоках меток поля."""
import csv
from functools import lru_cache
import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.constants import mu_0, physical_constants, Boltzmann
from prism import P0,MAG,GAMMA,ROOT,Spectrum,GEO,prism
from yig_disk_solver import _diagonal_primitive
from yig_branch_posterior import NAMES

from os import getenv
if getenv('YIG_COLD_ONLY')=='1':
    data=np.load(ROOT/'arrays'/'one_cold.npz')
    H,F=data['H'],data['F']
    Y=data['Y'][:,[0,1,2,4,5]]
    F10=warm=None
else:
    data=np.load(ROOT/"arrays"/'data.npz')
    warm=np.load(ROOT/"arrays"/'warm.npz')
    H,F=data['H'],data['first']
    F10=warm['first'][warm['temp'].argmax()]
    Y=data['y'][:,[0,1,2,4,5]]
BR=['B2-','B2+','B3','B4+','B5']
FOLDS={'low':H<=4100,'high':H>=4350,'all':H>0}
WARM=1-23.e-6*10**1.5-1.08e-7*10**2.5
CONFIG=(193,40,12.9)

def save(name,rows):
    """Сохранить таблицу со столбцами из первого словаря."""
    with (ROOT/"results"/name).open('w',encoding='utf-8',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def rms(x):
    """Среднеквадратичная ошибка по доступным наблюдениям."""
    return np.sqrt(np.nanmean(x*x))

def nz(geo):
    """Усреднённое собственное Nzz прямоугольной призмы Ньюэлла."""
    a,b,d=geo
    pairs=[(-1,1),(0,-2),(1,1)]
    return -sum(s*t*u*_diagonal_primitive(np.array(i*d),np.array(j*a),np.array(k*b))
                for i,s in pairs for j,t in pairs for k,u in pairs)/(4*np.pi*a*b*d)

def mggg(B,T,N):
    """μ0 M в теслах в модели Серги и соавт. Только при T >= 2 К."""
    if T<2:
        raise ValueError('Не экстраполируем формулу Бриллюэна на мК')
    c=7*physical_constants['Bohr magneton'][0]/Boltzmann/T
    lo,hi=np.zeros_like(B),B/(N+.854)
    for _ in range(40):
        m=(lo+hi)/2
        u=c*(B-(N+.854)*m)
        above=m>mu_0*831000*((8/np.tanh(8*u/7)-1/np.tanh(u/7))/7)
        lo,hi=np.where(above,lo,m),np.where(above,m,hi)
    return (lo+hi)/2

@lru_cache(None)
def solver(name,config):
    """Один интерполятор на каждую геометрию."""
    return Spectrum(name,*config)

def line(y,tr,zero=False):
    """Общая зависимость от метки поля, построенная только по обучению."""
    design=H[:,None] if zero else np.column_stack((H,np.ones(len(H))))
    return (design@np.linalg.lstsq(design[tr],y[:,tr].T,rcond=None)[0]).T

def warm_field(s,p,geo,d=12.9,anis=0.,ref=0):
    """Из B1 при 10 К получить поле в центре от подложки и остальное поле."""
    factor=prism(0.,0.,.00629+d*.0005,geo)[2]
    N=nz(geo)
    const=GAMMA*1.e4
    external=F10+WARM*p-160.
    for _ in range(6):
        G=factor*const*mggg((external-anis)/const,10.,N)
        external=external+(F10-s(p*WARM,external+G,G)[...,ref])
    return external,G

def predict(name,tr,products=(P0,),config=CONFIG,ref=0,mode='linear'):
    """Вернуть все частоты, масштаб, суммарное поле и центральный вклад ГГГ в МГц."""
    p=np.asarray(products,dtype=float).reshape(-1,1)
    s=solver(name if name in GEO or name=='exchange' else 'base',config)
    G=np.zeros((len(p),len(H)))
    if name in ('label','ani+','ani-','ani111'):
        anis={'ani+':100.,'ani-':-100.,'ani111':30.333333}.get(name,0.)
        u=GAMMA*(H+anis)+G
    elif name=='label_fit':
        def residual(par):
            """Невязка B1 для точных меток и двух неизвестных g,P."""
            return s(par[1],par[0]*H[tr])[...,0]-F[tr]
        g,pp=least_squares(residual,[2.39,6560.]).x
        p=np.array([[pp]])
        u=g*H[None,:]
    elif name in GEO or name=='uniform':
        geo=GEO[name if name in GEO else 'photo']
        U10,G10=warm_field(s,p,geo,config[2],ref=ref)
        # Изменение B1 включает и изменение частоты собственной моды.
        Gu=F-F10+G10+p*(1-WARM)
        for _ in range(5):
            Gu=Gu+F-s(p,U10+Gu,Gu)[...,ref]
        # При обучении используется только G на доступных полях.
        if mode=='conditional':
            G=Gu
            u=U10+G
        elif mode=='exact':
            G=Gu
            u=GAMMA*H+G
        else:
            G=line(Gu,tr,zero=(mode=='susceptibility'))
            u=line(U10,tr)+G
    else:
        u=F+.985*p
        for _ in range(5):
            u+=F-s(p,u)[...,ref]
        if name!='conditional':
            u=line(u,tr,zero=(name=='scale'))
    return s(p,u,G),p[:,0],u,G

def match(f,tr,obs=Y,ref=0):
    """Одна мода на ветвь на всём обучающем блоке. Минимизируем сумму квадратов."""
    D=f-f[:,:,ref,None]
    cost=np.nansum((D[:,tr,None,:]-obs[None,tr,:,None])**2,axis=1)
    cost[:,:,ref]=np.inf
    chosen=np.array([linear_sum_assignment(c)[1] for c in cost])
    scores=np.take_along_axis(cost,chosen[:,:,None],axis=-1).sum(axis=(1,2))
    return chosen,scores

def assess(name,fold,products=(P0,),config=CONFIG,mode='linear',ref=0):
    """Оценить опору, абсолютные частоты, отстройки и расщепление на другом блоке."""
    tr=FOLDS[fold]
    val=~tr if fold!='all' else tr
    f,p,u,G=predict(name,tr,products,config,ref,mode)
    chosen,cost=match(f,tr,ref=ref)
    j=cost.argmin()
    z=chosen[j]
    dc=f[j][:,z]-f[j,:,ref,None]
    e=(dc-Y)[val]
    e1=(f[j,:,ref]-F)[val]
    sp=e[:,1]-e[:,0]
    row=dict(model=name,fold=fold,mode=mode,mesh=config[0],degree=config[1],d=config[2],
             P=p[j],field_slope=np.polyfit(H,u[j],1)[0],field_constant=np.polyfit(H,u[j],1)[1],
             G4000=G[j,H==4000].item(),N=np.isfinite(e).sum(),rmse_first=rms(e1),
             rmse_offsets=rms(e),mae_offsets=np.nanmean(abs(e)),rmse_abs=rms(e+e1[:,None]),
             rmse_split=rms(sp),split3500=dc[H==3500,1].item()-dc[H==3500,0].item(),
             modes=' '.join(map(str,z)))
    row.update({key:rms(a) for key,a in zip(BR,e.T)})
    return row

def main():
    """Сравнить фиксированные физические константы и общий свободный масштаб."""
    rows=[]
    for config in [CONFIG,(129,26,12.9),(97,18,12.9),(193,40,12.)]:
        names=['base',*GEO,'exchange','label','ani111','ani+','ani-','label_fit','scale','conditional','uniform']
        for name in names:
            if config[0]!=193 and name not in ('base','photo','large','long','wide','exchange'):continue
            if config[2]==12. and name not in ('base','photo','large'):continue
            cases=['linear']
            if name in ('photo','large','uniform','wide') and config==CONFIG:
                cases+=['conditional','susceptibility','exact']
            for mode in cases:
                for fold in FOLDS:
                    rows.append(assess(name,fold,config=config,mode=mode))
    save('fixed.csv',rows)
    rows=[]
    for name in ('base','conditional','photo','large','wide','square','cut','long','thin','thick'):
        for fold in FOLDS:
            rows.append(assess(name,fold,np.arange(6400.,7601.,10)))
    save('scale.csv',rows)

if __name__=='__main__':
    main()
