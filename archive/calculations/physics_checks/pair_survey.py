"""Одна и та же проверка второй пары на всех доступных температурах и полях."""
import numpy as np
from compare import H,warm,save
from yig_measurements import load_survey,field_index,OLD
from yig_doublets import resolve_group,_fit
from check_lorentz_profiles import fit_local

def inspect():
    """Оценить воспроизводимые центры, ширины и амплитуды, проверить зависимость от фона."""
    rows=[]
    for name,r in load_survey().items():
        if name==OLD:continue
        t=np.median(r['temperature'])
        centers=warm['first'][warm['names']==name][0]
        for field,b1 in zip(H,centers):
            j=field_index(r,field)
            f,s,y=r['frequency'][j],r['s21'][j],r['normalized'][j]
            region=(f>b1+33)&(f<b1+60)
            center=f[region][np.argmin(y[region])]
            fit=resolve_group(f,s,center)
            a,b,u,v,wa,wb,ha,hb,angle,quad=[np.nan]*10
            if fit is not None and fit.frequencies is not None:
                a,b=fit_local(f,y,np.array(fit.frequencies))-b1
                u,v=np.array(fit.frequencies)-b1
                ix=abs(fit.frequency-center)<15.
                other=_fit(fit.frequency,fit.response,center,15.,ix,[fit.two.poles],[fit.two.sign],background_degree=2)
                wa,wb=other.poles[1]
                ca,cb=other.coefficients[-2:]
                ha,hb=abs(ca/wa),abs(cb/wb)
                angle=np.angle(cb/ca)
                if other.interior:quad=np.diff(other.poles[0]).item()
            rows.append(dict(file=name,H=field,T=t,B1=b1,lo=a,hi=b,gap=b-a,mid=(b+a)/2,clo=u,chi=v,
                             cg=v-u,qg=quad,wlo=wa,whi=wb,alo=ha,ahi=hb,phase=angle,
                             gain=fit.gain if fit else np.nan))
        print(t,sum(np.isfinite(z['gap']) for z in rows if z['file']==name),flush=True)
    save('pair_survey.csv',rows)
if __name__=='__main__':inspect()
