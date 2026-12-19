"""Как меняются предсказания при разных способах учёта поля ГГГ."""
from summary import winners, read
from compare import (np,H,F,Y,FOLDS,P0,predict,save,rms,match,assess,GAMMA,BR,GEO,prism)

def run():
    """Проверить нулевой перехват G и использование измеренного B1 в проверке."""
    rows=[]
    for fold,tr in FOLDS.items():
        name=winners(fold)['pair_train']['name']
        for target in [name,'g42_36_6','base']:
            if target==name and target=='g42_36_6' and any(r['fold']==fold for r in rows):
                continue
            modes=['linear','susceptibility','conditional'] if target!='base' else ['linear']
            for mode in modes:
                rows.append(assess(target,fold,mode=mode))
    save('calibration.csv',rows)
    rows=[]
    for name in ['base','g42_36_6','g46_38_7']:
        f,_,u,g=predict(name,H>0)
        z=match(f,H>0)[0][0] if name=='base' else [1,2,4,8,10]
        y=f[0][:,z]-f[0,:,:1]
        for j,label in enumerate(BR+['split']):
            obs=Y[:,j] if j<5 else Y[:,1]-Y[:,0]
            pred=y[:,j] if j<5 else y[:,1]-y[:,0]
            ok=np.isfinite(obs)
            a,b=np.polyfit(H[ok]/100,np.c_[obs[ok],pred[ok]],1)[0]
            rows.append(dict(name=name,branch=label,observed=a,predicted=b,avg_error=np.nanmean(pred-obs)))
    save('slopes.csv',rows)
if __name__=='__main__':
    run()
