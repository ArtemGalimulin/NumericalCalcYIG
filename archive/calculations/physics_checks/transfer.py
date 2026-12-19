"""Как меняются выводы при смене магнитных констант и разбиения по полю."""
from summary import read, winners
from joint_check import SHAPES, MORE
from thermal import temp_scan
from compare import (np,H,F,Y,F10,GEO,P0,CONFIG,solver,predict,save,rms,
                     GAMMA,WARM,match,assess,FOLDS)
import compare


def sensitivity():
    """Варьировать один параметр, сохраняя геометрию, выбранную по обучению."""
    rows=[]
    for key in ('low','high'):
        name=winners(key)['pair_train']['name']
        for g,ms in [(g,249.5) for g in [2.75,2.802,2.85,2.93]]+[(2.802,x*249.5) for x in [.98,1.02]]:
            try:
                compare.GAMMA=g
                a=assess(name,key,products=(g*ms*10,))
                rows.append(dict(gamma=g,Ms_mT=ms,**a))
            finally:
                compare.GAMMA=GAMMA
    save('sensitivity.csv',rows)
    print('Kittel RMSE over 30 fields',rms(2.93*(H-2140.)-F))
    for k in ('low','high','all'):
        tr=FOLDS[k]
        print(k,'cold and warm B1 slopes',np.polyfit(H[tr],F[tr],1)[0],np.polyfit(H[tr],F10[tr],1)[0])


def blocked():
    """Каждый раз отложить соседние поля, всю процедуру выбора повторить на остальных."""
    names=[*SHAPES,*MORE]
    thermal={}
    for name in names:
        thermal[name]=np.array([f[:,0]-real for T,real,f,G in temp_scan(name) if T!=10])
    rows=[]
    for indices in [*np.array_split(np.arange(16),4),*np.array_split(np.arange(16,len(H)),4)]:
        tr=np.ones(len(H),bool)
        tr[indices]=False
        def temp_error(name):
            """Невязка 2–9 К с опорой 10 К только на обучающих полях."""
            return rms(thermal[name][:,tr])
        shortlist=[min((n for n in names if GEO[n][:2]==dims[:2]),key=temp_error)
                   for dims in SHAPES.values()]
        def pair_error(name):
            """Две нижние нечётные моды, заданные до сопоставления пятёрки."""
            f=predict(name,tr)[0][0]
            return rms((f[:,1:3]-f[:,:1]-Y[:,:2])[tr])
        for method,name in [('base','base'),('B1',min(shortlist,key=temp_error)),
                            ('B1+B2',min(shortlist,key=pair_error))]:
            f=predict(name,tr)[0]
            z=match(f,tr)[0][0]
            if method!='base':
                assert list(z[:2])==[1,2]
            err=f[0][:,z]-f[0,:,:1]-Y
            for i in indices:
                e0=f[0,i,0]-F[i]
                rows.append(dict(method=method,shape=name,start=H[indices[0]],end=H[indices[-1]],
                    field=H[i],modes=' '.join(map(str,z)),err_first=e0,
                    **{f'err{j}':v for j,v in enumerate(err[i])}))
    save('blocked_fields.csv',rows)
    totals=[]
    for key in ['base','B1','B1+B2']:
        sub=[r for r in rows if r['method']==key]
        assert len(set(r['field'] for r in sub))==len(H)
        e=np.array([[r[f'err{j}'] for j in range(5)] for r in sub])
        first=np.array([r['err_first'] for r in sub])
        totals.append(dict(method=key,rmse_first=rms(first),rmse_abs=rms(e+first[:,None]),
                     rmse_shift=rms(e),rmse_split=rms(e[:,0]-e[:,1]),rmse_last3=rms(e[:,2:])))
        print(totals[-1])
    save('blocked_summary.csv',totals)

if __name__=='__main__':
    sensitivity()
    blocked()
