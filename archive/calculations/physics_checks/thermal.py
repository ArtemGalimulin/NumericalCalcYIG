"""Температурная проверка геометрии исключительно по основной линии."""
import csv
from geometry import SHAPES
from compare import (np,H,F,F10,warm,GAMMA,nz,mggg,prism,solver,warm_field,CONFIG,
                     P0,GEO,FOLDS,Y,rms,save,ROOT,assess,predict)

def temp_scan(name,p=P0):
    """Без повторной калибровки предсказать B1 и отстройки при 2–10 К."""
    s=solver(name,CONFIG)
    geo=GEO[name]
    c=prism(0.,0.,.01274,geo)[2]*GAMMA*1.e4
    x,g=warm_field(s,np.array([[p]]),geo)
    result=[]
    for T in np.arange(2,11):
        G=c*mggg(x/(GAMMA*1.e4),T,nz(geo))
        f=s(p*(1-23.e-6*T**1.5-1.08e-7*T**2.5),x+G,G)[0]
        real=warm['first'][abs(warm['temp']-T).argmin()]
        result.append((T,real,f,G[0]))
    return result

def main():
    """Выбрать геометрию по B1 независимо от расположения высших мод."""
    rows,probes=[],[]
    pairs=list(csv.DictReader(open(ROOT/'results'/'temperature_pairs.csv')))
    for name in GEO:
        temps=temp_scan(name)
        for trkey,tr in FOLDS.items():
            e=np.array([f[:,0]-real for T,real,f,_ in temps if T!=10])
            er0=np.array([F10-real for T,real,f,_ in temps if T!=10])
            test=~tr if trkey!='all' else tr
            cold=assess(name,trkey)
            rows.append(dict(name=name,train=trkey,train_thermal=rms(e[:,tr]),val_thermal=rms(e[:,test]),
                             no_temperature=rms(er0[:,test]),cold_rmse=cold['rmse_offsets'],
                             cold_split=cold['rmse_split'],modes=cold['modes']))
        fc,*_=predict(name,H>0)
        for T,real,f,G in [(.0205,F,fc[0],np.zeros(len(H))),*temps]:
            s=f[:,2]-f[:,1]
            sel=[r for r in pairs if abs(float(r['T'])-T)<.001 and r['split']!='nan']
            si=np.array([float(r['split']) for r in sel])
            ii=np.array([list(H).index(float(r['H'])) for r in sel],dtype=int)
            probes.append(dict(name=name,T=T,f1_rmse=rms(f[:,0]-real),f1_4000=real[13],
                predicted_4000=f[13,0],N=len(si),split_median=np.median(si) if len(si) else '',
                predicted_median=np.median(s[ii]) if len(si) else '',
                split_rmse=rms(s[ii]-si) if len(si) else '',split3500=s[3]))
    save('thermal.csv',rows)
    save('temperature_check.csv',probes)
    for k in FOLDS:
        print(min((r for r in rows if r['train']==k and r['name'] in SHAPES),key=lambda r:r['train_thermal']))
if __name__=='__main__':
    main()
