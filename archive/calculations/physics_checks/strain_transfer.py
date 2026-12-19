"""Проверка, может ли повёрнутое поле анизотропии объяснить температурный ход пары."""
import numpy as np
from scipy.optimize import least_squares
from response_test import (P0,H,F,Y,HOT,TEMP,WARM,TEMPDATA,N,read,calibrated,table,
                           frequencies,response,save,rms,line,ROOT)

def folds():
    """Подбор на 20 мК и 10 К только одного диапазона полей. 2–9 К всегда исключены."""
    return dict(left=H<=3600,right=H>3600,all=H>0)

def fit(d,kind,tr,num,use_ten=True):
    """Два компонента задают оси квадратичного поля, третий — радиальную часть."""
    u,c,ct,_=calibrated(table(d,kind))
    x=line(u[None],tr)[0]
    g=line((u*c/(1+N*c))[None],tr)[0]
    tasks=[]
    for p,X,C,obs in [(P0,x,g/(x-N*g),Y[:,:2]),(P0*WARM[-1],u,ct[-1],HOT[-1])]:
        if not use_ten and p!=P0:continue
        for i in np.flatnonzero(tr & np.isfinite(obs[:,0])):
            A,V=response(d,kind,C[i])
            tasks.append((p*A+X[i]*V,X[i]-p,obs[i]))
    matrices=np.array([d['radial'],d['quad'],d['skew']])
    def unpack(v):
        return np.r_[0,v] if num==2 else v
    def objective(v):
        extra=np.einsum('i,ijk->jk',unpack(v),matrices)
        e=[]
        for a,b,obs in tasks:
            f=frequencies((a+extra,0,None),b,0,3)
            z=f[1:]-f[0]-obs
            e.extend(np.diff(z) if num==2 else z)
        return e
    candidates=[]
    for sign in (-1,1):
        start=np.array([-20.,25.,sign*18.])[-num:]
        candidates.append(least_squares(objective,start,bounds=(-60,60),diff_step=1.e-4,
                        max_nfev=24,ftol=1.e-5))
    result=min(candidates,key=lambda t:t.cost)
    return unpack(result.x),np.sqrt(np.mean(result.fun**2))

def check(d,side,kind,key,num,parameters,cost):
    """Новая калибровка B1 для данного набора. Прямой расчёт каждой проверяемой пары."""
    tr=folds()[key]
    f=table(d,kind,stress=parameters)
    u,c,ct,_=calibrated(f)
    x=line(u[None],tr)[0]
    g=line((u*c/(1+N*c))[None],tr)[0]
    cases=[(.0205,P0,x,g/(x-N*g),Y[:,:2])]
    for j,t in enumerate(TEMP):
        cases.append((t,P0*WARM[j],u,ct[j],HOT[j]))
    common=dict(side=side,case=kind,train=key,num=num,radial=parameters[0],quad=parameters[1],
                skew=parameters[2],axis_deg=.5*np.rad2deg(np.arctan2(parameters[2],parameters[1])),
                train_cost=cost)
    test=~tr if key!='all' else tr
    rows=[]
    for t,p,U,C,observed in cases:
        for i in np.flatnonzero(np.isfinite(observed[:,0])):
            A,V=response(d,kind,C[i])
            extra=sum(a*d[w] for a,w in zip(parameters,['radial','quad','skew']))
            z=frequencies((p*A+U[i]*V+extra,0,None),U[i]-p,0,3)
            a,b=z[1:]-z[0]
            interpolation=f(p,U[i],C[i]).ravel()[:3]
            rows.append(dict(**common,T=t,H=H[i],test=int(test[i]),gap=b-a,lo=a,hi=b,
                        obslo=observed[i,0],obshi=observed[i,1],
                        interp_error=max(abs(interpolation-z)),first=z[0]))
    out=dict(**common,maxerr=max(z['interp_error'] for z in rows))
    for group,temp in [('cold',.0205),('ten',10),('other',None)]:
        group_rows=[z for z in rows if (z['T']==temp and z['test'] if temp else 2<=z['T']<=9)]
        e=np.array([[z['lo']-z['obslo'],z['hi']-z['obshi']] for z in group_rows])
        out[group+'_count']=len(e)
        out[group+'_pair']=rms(e)
        out[group+'_gap']=rms(np.diff(e))
    for t,label in [(.0205,'cold'),(2,'2'),(10,'10')]:
        out['gap_'+label]=next(z['gap'] for z in rows if z['H']==3500 and z['T']==t)
    return out,rows

if __name__=='__main__':
    rows,pts=[],[]
    for kind in ['uniform','uniform_both']:
        for key,tr in folds().items():
            for num in [0,2,3]:
                p,cost=fit(read(129),kind,tr,num) if num else (np.zeros(3),np.nan)
                for side in [129,193]:
                    z,q=check(read(side),side,kind,key,num,p,cost)
                    rows.append(z);pts.extend(q)
                    if side==193:print(kind,key,num,p.round(2),*[round(z[k],2) for k in (
                        'cold_pair','cold_gap','ten_pair','ten_gap','other_pair','other_gap',
                        'gap_cold','gap_2','gap_10','maxerr')],flush=True)
                save('strain_transfer.csv',rows)
                save('strain_points.csv',pts)
