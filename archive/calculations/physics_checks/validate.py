"""Проверки сохранённых результатов, смены разрешения и другой серии измерений."""
import csv
from joint_check import SHAPES, MORE
from compare import (np,H,F,Y,F10,warm,P0,FOLDS,CONFIG,match,save,rms,
                     ROOT,predict,solver,assess,line,BR,data)

def run():
    """Проверить независимость прогнозов от отложенных значений, построить контрольные таблицы."""
    for tr in (H<=4100,H>=4350):
        for name in ('base','photo','label_fit','g42_36','g46_38_7','g42_36_6'):
            a=predict(name,tr)[0]
            cold,hot=F.copy(),F10.copy()
            try:
                F[~tr]+=15
                F10[~tr]-=12
                np.testing.assert_array_equal(a,predict(name,tr)[0])
            finally:
                F[:]=cold
                F10[:]=hot
        for name in ('base','uniform'):
            np.testing.assert_allclose(predict(name,tr)[0],predict('base',tr)[0],rtol=0,atol=1.e-8)
    rows=[]
    for n,d in ((193,40),(257,48)):
        for name in ['base','photo','g42_36','g34_30','g46_38','g38_34','g46_40']:
            for fold,tr in FOLDS.items():
                rows.append(assess(name,fold,config=(n,d,12.9)))
    save('resolution.csv',rows)
    rows=[]
    for key in FOLDS:
        for name in ('base','conditional'):
            rows.append(assess(name,key,np.arange(6000.,9601.,10)))
    save('wide_scale.csv',rows)
    geom=list(csv.DictReader(open(ROOT/'results'/'geometry.csv')))
    rows,details=[],[]
    fi=warm['temp'].argmin()
    F16=warm['first'][fi]
    # Для 16 мК используем только три группы, не разделяя B2 на два минимума.
    y16=warm['offsets'][fi,:,1:]
    print('16 mK',rms(F16-F),rms(y16-Y[:,2:]),np.nanmedian(abs(y16-Y[:,2:]),axis=0))
    for key,tr in FOLDS.items():
        val=~tr if key!='all' else tr
        grid=[r for r in geom if r['fold']==key]
        for case in ('base','photo','g42_36','fixed','near','free'):
            if case in ('fixed','near','free'):
                dist={'fixed':.01,'near':.02*P0,'free':1000}[case]
                winner=min((r for r in grid if abs(float(r['P'])-P0)<dist),key=lambda r:float(r['train_ss']))
                name,product=winner['model'],float(winner['P'])
            else:
                name,product=case,P0
            f,p,u,g=predict(name,tr,[product])
            z=match(f,tr)[0][0]
            y=f[0][:,z]-f[0,:,:1]
            e=(y-Y)[val]
            rows.append(dict(case=case,fold=key,model=name,P=p[0],N=np.isfinite(e).sum(),
                abs1=rms(f[0,val,0]-F[val]),offset=rms(e),mae=np.nanmean(abs(e)),
                absolute=rms(e+(f[0,val,0]-F[val])[:,None]),split=rms(e[:,1]-e[:,0]),
                last3=rms(e[:,2:]),last3_16mK=rms(y[val,2:]-y16[val]),first16=rms(f[0,val,0]-F16[val]),
                modes=' '.join(map(str,z))))
            for i in np.flatnonzero(val):
                r=dict(case=case,fold=key,H=H[i],f1=F[i],prediction=f[0,i,0],G=g[0,i])
                for j,label in enumerate(BR):
                    r[label]=Y[i,j]
                    r[label+'_prediction']=y[i,j]
                details.append(r)
    save('tests.csv',rows)
    save('predictions.csv',details)
    print('tests ok')

if __name__=='__main__':
    run()
