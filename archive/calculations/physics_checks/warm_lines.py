"""Проверка роста интервала B2 при нагреве по двум определениям центра."""
from compare import np,H,warm,save
from yig_measurements import load_survey,field_index
from yig_doublets import resolve_group
from check_lorentz_profiles import fit_local
from joint_check import MORE
from thermal import temp_scan


def centers():
    """Выгрузить измеренные расстояния между линиями на трёх соседних полях."""
    rows=[]
    predictions={t:f[:,2]-f[:,1] for t,_,f,_ in temp_scan('g42_36_6')}
    for name,r in load_survey().items():
        t=np.median(r['temperature'])
        if t<1.99:continue
        for field in [3450,3500,3550]:
            j=field_index(r,field)
            f,s,y=r['frequency'][j],r['s21'][j],r['normalized'][j]
            i=np.flatnonzero(H==field).item()
            b1=warm['first'][warm['names']==name,i].item()
            region=(f>b1+33)&(f<b1+60)
            center=f[region][np.argmin(y[region])]
            fit=resolve_group(f,s,center)
            gap,lorentz=np.nan,np.nan
            if fit is not None and fit.frequencies is not None:
                gap=np.diff(fit.frequencies).item()
                lorentz=np.diff(fit_local(f,y,np.array(fit.frequencies))).item()
            rows.append(dict(H=field,T=t,complex_gap=gap,lorentz_gap=lorentz,
                             prediction=predictions[round(t)][i],gain=fit.gain if fit else np.nan))
    rows.sort(key=lambda r:(r['H'],r['T']))
    save('warm_lines.csv',rows)
if __name__=='__main__':
    centers()
