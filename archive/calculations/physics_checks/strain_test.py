"""Проверка общей кривизны поля анизотропии. Две оси выбраны по граням подложки."""
import numpy as np
from scipy.optimize import least_squares
from response_test import (P0,H,Y,N,FOLDS,read,calibrated,table,line,frequencies,
                           response,score,save,TEMP,HOT,ROOT)

def fit(d,kind,tr,mode):
    """На обучающих полях оценить поле деформации по паре, сохранив параметры B1."""
    u,c,*_=calibrated(table(d,kind))
    x=line(u[None],tr)[0]
    g=line((u*c/(1+N*c))[None],tr)[0]
    observed=tr & np.isfinite(Y[:,0])
    blocks=[]
    for val,z in zip(x[observed],(g/(x-N*g))[observed]):
        A,V=response(d,kind,z)
        blocks.append((P0*A+val*V,val-P0))
    matrices=np.array([d['radial'],d['quad'],d['skew']])
    def decode(v):
        return np.pad(v,(0,3-len(v)))
    def residual(v):
        extra=np.einsum('i,ijk->jk',decode(v),matrices)
        f=np.array([frequencies((a+extra,0,None),b,0,3) for a,b in blocks])
        return (f[:,1:]-f[:,:1]-Y[observed,:2]).ravel()
    choices=[np.zeros(mode)]
    if mode>1:choices.append(np.array([0.,28.,-10.])[:mode])
    fits=[least_squares(residual,start,bounds=(-60,60),diff_step=.0001,max_nfev=24)
          for start in choices]
    result=min(fits,key=lambda t:t.cost)
    return decode(result.x)

if __name__=='__main__':
    rows,pts=[],[]
    for kind in ['uniform','uniform_both','surface_both']:
        for key in ['low','high','all']:
            for mode in [1,2]:
                pars=fit(read(81),kind,FOLDS[key],mode)
                for side in [129,193]:
                    a,b=score(read(side),kind,side,stress=pars,tag='fit_'+key+'_'+str(mode))
                    row=next(z for z in a if z['train']==key)
                    rows.append(row)
                    pts.extend(z for z in b if z['train'] in (key,'warm'))
                    print(kind,key,mode,side,np.round(pars,2),*[round(row[j],2) for j in ('pair','gap','rest','hot_pair','hot_gap','gap2','gap10')],flush=True)
                    save('strain_summary.csv',rows)
        save('strain_predictions.csv',pts)
