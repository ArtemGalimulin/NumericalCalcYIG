"""Итоговые таблицы для отчёта. Все правила выбора действуют только на обучении."""
import csv
from joint_check import GEO,SHAPES
from compare import (np,FOLDS,Y,H,F,P0,ROOT,assess,predict,rms,save,match,warm)
from thermal import temp_scan

def read(name):
    """Прочитать результаты без pandas."""
    with (ROOT/'results'/name).open() as fp:
        return list(csv.DictReader(fp))

def winners(fold):
    """Сначала выбрать толщину каждой подложки по B1(T), затем стороны по обучающим частотам."""
    rows=[r for r in read('joint_check.csv') if r['train']==fold]
    shortlist=[]
    for a,b,_ in SHAPES.values():
        sub=[r for r in rows if (float(r['x']),float(r['y']))==(a,b)]
        shortlist.append(min(sub,key=lambda r:float(r['T_train'])))
    return {key:min(shortlist,key=lambda r:float(r[key])) for key in
            ('T_train','pair_train','others_train','all_train')}

def run():
    """Записать независимо проверяемые числа и сопоставления по полям."""
    rows,details,temps=[],[],[]
    for key,tr in FOLDS.items():
        val=~tr if key!='all' else tr
        for rule,best in winners(key).items():
            name=best['name']
            info=assess(name,key)
            f,p,u,g=predict(name,tr)
            z=match(f,tr)[0][0]
            y=f[0][:,z]-f[0,:,:1]
            y16=warm['offsets'][warm['temp'].argmin(),:,1:]
            rows.append(dict(rule=rule,**best,rmse_abs=info['rmse_abs'],rmse_B1=info['rmse_first'],
                             val16=rms((y[:,2:]-y16)[val]),G4000=g[0,13]))
            if rule!='pair_train':continue
            for i in np.flatnonzero(val):
                r=dict(train=key,model=name,H=H[i],first_pred=f[0,i,0],first_obs=F[i])
                for j in range(5):
                    r['model_'+str(j)]=y[i,j]
                    r['obs_'+str(j)]=Y[i,j]
                details.append(r)
    save('selection.csv',rows)
    save('joint_predictions.csv',details)
    for name in ['g42_36_6','g46_38_7','g42_36','g34_30','photo']:
        f,_,_,G=predict(name,H>0)
        for t,real,freq,g in [(.0205,F,f[0],G[0]),*temp_scan(name)]:
            temps.append(dict(name=name,T=t,split3500=freq[3,2]-freq[3,1],
                         lower3500=freq[3,1]-freq[3,0],upper3500=freq[3,2]-freq[3,0],
                         G3500=g[3],G4000=g[13],first4000=freq[13,0],
                         observed4000=real[13],firstRMSE=rms(freq[:,0]-real)))
    save('warm_predictions.csv',temps)
    for r in rows:
        if r['rule']=='pair_train':print(r)
if __name__=='__main__':
    run()
