"""Подбор размеров только на обучении. Слепая проверка после переноса назначений."""
import numpy as np
from geometry import SHAPES
from compare import FOLDS, P0, H,F,Y, BR, save, match, predict, rms, ROOT, line

def cube(name,products,tr,ref=0):
    """Получить набор прогнозов с заново определённым полем на каждом блоке."""
    f,p,u,g=predict(name,tr,products,ref=ref)
    z,cost=match(f,tr,ref=ref)
    r=f[np.arange(len(f))[:,None],:,z].transpose(0,2,1)-f[:,:,ref,None]-Y
    return f,z,cost,r

def table():
    """Перебрать по сетке P и размеры прямоугольника. Оценивать только по обучению."""
    products=np.unique(np.r_[6400.:7601.:20.,P0])
    rows=[]
    for name in SHAPES:
        print(name,flush=True)
        for fold,tr in FOLDS.items():
            f,z,cost,err=cube(name,products,tr)
            val=(~tr if fold!='all' else tr)
            for i,p in enumerate(products):
                e=err[i,val]
                e1=f[i,val,0]-F[val]
                r=dict(model=name,fold=fold,P=p,train_ss=cost[i],rmse_train=rms(err[i,tr]),
                       rmse_offsets=rms(e),mae=np.nanmean(abs(e)),rmse_first=rms(e1),
                       rmse_abs=rms(e+e1[:,None]),rmse_split=rms(e[:,1]-e[:,0]),
                       modes=' '.join(map(str,z[i])))
                r.update({k:rms(x) for k,x in zip(BR,e.T)})
                rows.append(r)
    save('geometry.csv',rows)
if __name__=='__main__':
    table()
