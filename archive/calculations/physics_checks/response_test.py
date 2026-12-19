"""Сравнение моделей с одним набором констант на холодных и тёплых полях."""
import numpy as np
from scipy.interpolate import CubicSpline,RegularGridInterpolator
from scipy.sparse.linalg import spsolve
from compare import save, ROOT,H,F,Y,F10,warm,rms,nz,mggg,line,FOLDS,P0,GAMMA,match
from photo_modes import frequencies
from ggg_surface import geometry

GEO=geometry()[:3]
N=nz(GEO)
GT=GAMMA*1.e4
TEMP=np.arange(2,11)
WARM=1.-23e-6*TEMP**1.5-1.08e-7*TEMP**2.5
TEMPDATA=warm['first'][np.abs(warm['temp'][:,None]-TEMP).argmin(axis=0)]
SCAN=np.genfromtxt(ROOT/'results'/'pair_survey.csv',names=True,delimiter=',',dtype=None,encoding='utf-8')
HOT=np.full((len(TEMP),len(H),2),np.nan)
for rec in SCAN:
    if rec['T']>=1.99:HOT[round(rec['T'])-2,H==rec['H']]=[rec['lo'],rec['hi']]

def read(side):
    """Матрицы уже спроецированы на единый базис диска."""
    with np.load(ROOT/'arrays'/f'ggg_response_{side}.npz') as data:return dict(data)

def response(d,kind,chi,div=32,terms=4):
    """Вернуть безразмерные матрицы в единицах P и X соответственно."""
    if kind.startswith('uniform'):
        field=chi/(1+N*chi)*d['uniform']
    else:
        field=CubicSpline(d['chi'],d['surface'+str(div)])(chi)
    q=chi/(2+chi)
    weights=np.array([q,*[-q*(1-q*q)*q**(2*i) for i in range(terms-1)]])
    cor=np.einsum('i,ijkl->jkl',weights,d['mirrors'][:terms])
    static=cor[0] if kind.endswith(('static','both','half')) else 0
    dynamic=cor[1] if kind.endswith('both') else .5*cor[1] if kind.endswith('half') else 0
    return d['energy']+static+dynamic,field

def temp_chi(X):
    """Секущая восприимчивость из m(Hext,T) и среднего собственного поля."""
    result=[]
    for T in TEMP:
        m=mggg(X/GT,T,N)
        result.append(m/(X/GT-N*m))
    return np.array(result)

def table(d,kind,div=32,terms=4,stress=(0,0,0),P=P0):
    """Интерполяция по χ и X/P. X — поле до добавления подложки в МГц."""
    bs=np.array([1.066,1.10,1.14,1.19,1.24,1.33,1.44,1.56,1.68,1.8,1.94,2.1,2.35])
    chis=d['chi']
    values=[]
    anis=sum(a*d[w] for a,w in zip(stress,['radial','quad','skew']))/P
    for chi in chis:
        A,V=response(d,kind,chi,div,terms)
        values.append([frequencies((A+anis,V,0),b-1,b,18)-(b-1) for b in bs])
    z=RegularGridInterpolator((chis,bs),np.array(values),method='cubic',solver=spsolve)
    def f(p,x,c):
        p,x,c=np.broadcast_arrays(p,x,c)
        v=z(np.stack([c,x/p],axis=-1))
        return x[...,None]-p[...,None]+p[...,None]*v
    return f

def calibrated(f,P=P0):
    """Из B1(10K) найти X, из B1(20 мК) — χ без использования высших мод."""
    x=F10+P-180
    for _ in range(8):
        m=mggg(x/GT,10,N)
        x+=F10-f(P*WARM[-1],x,m/(x/GT-N*m))[:,0]
    c=temp_chi(x)
    hot=f(P*WARM[:,None],x,c)
    assert np.max(abs(F10-hot[-1,:,0]))<1.e-4
    lo,hi=np.zeros(len(H)),np.full(len(H),2.95)
    for _ in range(32):
        cc=(hi+lo)/2
        test=f(P,x,cc)[:,0]<F
        lo,hi=np.where(test,cc,lo),np.where(test,hi,cc)
    assert np.max(abs(f(P,x,cc)[:,0]-F))<.001
    return x,cc,c,hot

def score(d,kind,side=129,div=32,terms=4,stress=(0,0,0),P=P0,tag=''):
    """Проверить перенос холодного расчёта и предсказание температуры, сохраняя два ранга."""
    f=table(d,kind,div,terms,stress,P)
    x,cc,c,hot=calibrated(f,P)
    hoterr=hot[:,:,1:3]-hot[:,:,:1]-HOT
    common=dict(case=kind,side=side,div=div,terms=terms,radial=stress[0],quad=stress[1],skew=stress[2],P=P,tag=tag)
    rows=[]; points=[]
    for key,tr in FOLDS.items():
        val=~tr if key!='all' else tr
        u=line(x[None],tr)[0]
        # Та же линейная калибровка двух величин, общих для всех мод.
        g=line((x*cc/(1+N*cc))[None],tr)[0]
        c0=g/(u-N*g)
        pred=f(P,u,c0)
        pair=pred[:,1:3]-pred[:,:1]
        e=pair-Y[:,:2]
        other=match(np.column_stack([pred[:,0],pred[:,3:]])[None],tr,Y[:,2:])[0][0]+2
        rest=pred[:,other]-pred[:,:1]-Y[:,2:]
        def gap(a):
            return a[...,2]-a[...,1]
        rows.append(dict(**common,train=key,pair=rms(e[val]),gap=rms(np.diff(e[val],axis=1)),
             rest=rms(rest[val]),offsets=rms(np.c_[e,rest][val]),first=rms((pred[:,0]-F)[val]),
             other=' '.join(map(str,other)),hot_pair=rms(hoterr),hot_gap=rms(np.diff(hoterr,axis=2)),
             hot_B1=rms((hot[:,:,0]-TEMPDATA)[:-1]),chi0=c0[3],chi2=c[0,3],chi10=c[-1,3],
             gap3500=gap(pred[3]),lo=pair[3,0],hi=pair[3,1],gap2=gap(hot[0,3]),gap10=gap(hot[-1,3])))
        for i in np.flatnonzero(val):
            points.append(dict(**common,train=key,H=H[i],T=.0205,first=pred[i,0],lo=pair[i,0],hi=pair[i,1],
                               gap=gap(pred[i]),obslo=Y[i,0],obshi=Y[i,1]))
    for j,t in enumerate(TEMP):
        for i,h in enumerate(H):
            a=hot[j,i]
            points.append(dict(**common,train='warm',H=h,T=t,first=a[0],lo=a[1]-a[0],hi=a[2]-a[0],
                               gap=gap(a),obslo=HOT[j,i,0],obshi=HOT[j,i,1]))
    return rows,points

if __name__=='__main__':
    rows=[];pts=[]
    for side in [81,129,193]:
        d=read(side)
        for kind in ['uniform','surface','surface_static','surface_half','surface_both','uniform_both']:
            for div,terms in ([(32,4),(12,4),(22,4),(32,1),(32,3)] if side==129 and kind=='surface_both' else [(32,4)]):
                r,z=score(d,kind,side,div,terms)
                print(kind,side,div,terms,*[round(r[-1][k],3) for k in ('chi0','hot_B1','pair','gap','gap3500','gap2','gap10')],flush=True)
                rows.extend(r);pts.extend(z)
                save('feedback_summary.csv',rows)
        save('feedback_predictions.csv',pts)

