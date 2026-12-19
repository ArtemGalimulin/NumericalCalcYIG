"""Независимая проверка по температуре и половине поля без настройки на B3–B5."""
from geometry import SHAPES,GEO,reduce_grid
from compare import np,H,Y,FOLDS,P0,predict,save,rms,match,ROOT,assess
from thermal import temp_scan

MORE={f'{name}_{int(t*10)}':(a,b,t) for name,(a,b,_) in SHAPES.items()
      if a<=4.6 and a-b<1.01 and b>=3.0 for t in (.4,.6,.7)}
GEO.update(MORE)

def evaluate():
    """Проверить, воспроизводятся ли одновременно тепловой сдвиг и расщепление."""
    rows=[]
    for name in (*SHAPES,*MORE):
        temps=temp_scan(name)
        e=np.array([f[:,0]-real for T,real,f,_ in temps if T!=10])
        a,b,d=GEO[name]
        for fold,tr in FOLDS.items():
            f,p,u,g=predict(name,tr)
            z,cost=match(f,tr)
            val=(~tr if fold!='all' else tr)
            dfit=f[0][:,z[0]]-f[0,:,:1]
            err=dfit-Y
            # Предсказание расщепления двух нижних нечётных мод без выбора по B2.
            split=f[0,:,2]-f[0,:,1]-(Y[:,1]-Y[:,0])
            assert (z[0,:2]==[1,2]).all()
            rows.append(dict(name=name,train=fold,x=a,y=b,d=d,
                T_train=rms(e[:,tr]),T_val=rms(e[:,val]),
                split_train=rms(split[tr]),split_val=rms(split[val]),
                pair_train=rms(err[tr,:2]),pair_val=rms(err[val,:2]),
                others_train=rms(err[tr,2:]),others_val=rms(err[val,2:]),
                all_train=rms(err[tr]),all_val=rms(err[val]),modes=' '.join(map(str,z[0]))))
    save('joint_check.csv',rows)
    for key in FOLDS:
        group=[r for r in rows if r['train']==key]
        # Оставляем по одной толщине на каждый прямоугольник, выбирая её по B1.
        few=[]
        for a,b,_ in SHAPES.values():
            sub=[r for r in group if (r['x'],r['y'])==(a,b)]
            few.append(min(sub,key=lambda r:r['T_train']))
        for label in ('T_train','split_train','pair_train','others_train','all_train'):
            print(key,label,min(few,key=lambda r:r[label]),flush=True)
if __name__=='__main__':
    if not all((ROOT/'tables'/f'{s}_193_40_12.9.npz').exists() for s in MORE):
        reduce_grid(193,40,r=140,names=tuple(MORE))
    evaluate()
