"""Независимые ответы по температурам, без использования спектра мод в поиске линий."""
import numpy as np
from compare import H, F, ROOT, warm, save
from yig_measurements import load_survey, field_index, OLD
from yig_doublets import resolve_group
from check_lorentz_profiles import fit_local

def split_survey():
    """Проверить присутствие дублета тем же алгоритмом на контрольных температурах."""
    rows=[]
    sx=[]
    raw=[]
    for name,r in load_survey().items():
        t=np.median(r['temperature'])
        if name!=OLD and np.min(abs(np.array([.0205,.3,1,2,4,6,8,10])-t))>.002:
            continue
        centers=warm['first'][warm['names']==name][0]
        for field,b1 in zip(H,centers):
            j=field_index(r,field)
            f,s,y=r['frequency'][j],r['s21'][j],r['normalized'][j]
            if field in (3500,4000,4750):
                dx=np.arange(-15.,217.,.2)
                sx.append((t,field,*np.interp(b1+dx,f,y)))
            if field==3500 and name in ('s21(H)_0.02K.pickle','s21(H)_0.03K.pickle'):
                sel=(f-b1>=-15)&(f-b1<=216)
                raw.append(np.array([f[sel]-b1,y[sel]]))
            if name==OLD:continue
            region=(f>b1+33)&(f<b1+60)
            center=f[region][np.argmin(y[region])]
            fit=resolve_group(f,s,center)
            a,b=np.nan,np.nan
            if fit is not None and fit.frequencies is not None:
                a,b=fit_local(f,y,np.array(fit.frequencies))-b1
            rows.append(dict(name=name,T=t,H=field,first=b1,lower=a,upper=b,split=b-a))
    save('temperature_pairs.csv',rows)
    np.savez(ROOT/"arrays"/'traces.npz',traces=np.array(sx),delta=dx,raw=np.stack(raw))
if __name__=='__main__':
    split_survey()
