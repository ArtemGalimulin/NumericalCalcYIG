"""Проверка вкладов в частоты, альтернативных опор и устойчивости расчёта."""
from joint_check import GEO
from compare import (np, ROOT, rms, H, F, F10, Y, FOLDS, P0, GAMMA, CONFIG, save, predict,
                     WARM, solver, warm_field, match, line, data)
from scipy.constants import h,k,mu_0
from scipy.special import zeta
from scipy.optimize import brentq
from prism import MAG

def run():
    """Величины в МГц. Отдельно проверяем заведомо завышенный тепловой эффект."""
    T=.0205
    scale=23e-6*T**1.5+1.08e-7*T**2.5
    D=GAMMA*1e10*2*3.65e-12/(MAG*1e-4/mu_0)
    magnon=zeta(1.5)*(k*T/(4*np.pi*h*D))**1.5
    print('Bloch upper',scale,scale*P0,'density',magnon,'relative',magnon*GAMMA*1e10*h*mu_0/(MAG*1e-4))
    pth=P0*(1-scale)
    f,p,u,g=predict('base',H>0)
    s=solver('base',CONFIG)
    gap=np.exp(-h*F*1.e6/(k*T))
    ft=s(P0*(1-gap*scale),u)
    print('thermal shift',abs(ft-f).max(),'max incl complete change',abs(s(pth,u)-f).max())
    ex=solver('exchange',CONFIG)(P0,u)
    print('exchange frequencies',abs(ex-f)[:,:,:15].max(),abs(ex-f-(ex-f)[:,:,:1])[:,:,:15].max())
    print('ani')
    for A in ['ani+','ani-','ani111']:
        dd=predict(A,H>0)[0]-predict('label',H>0)[0]
        print(A,np.mean(dd[0,:,0]),abs(dd-dd[:,:,:1])[:,:,:15].max())
    print('repeat',np.sqrt(np.nanmean(np.where(np.isfinite(data['y']),np.diff(data['repeat'],axis=0)[0],np.nan)**2,axis=0))/2)
    print('Npoints',np.isfinite(Y).sum(axis=0))
    print('slope split and offsets /100 Oe')
    for row in [*Y.T,Y[:,1]-Y[:,0]]:
        ok=np.isfinite(row)
        print(np.polyfit(H[ok]/100,row[ok],1))
    print('U at each measured first line')
    for model in ['base','photo','g42_36','g34_30']:
        f,p,u,g=predict(model,H>0)
        print(model,np.polyfit(H,u[0]-g[0],1),g[0,13],f[0,3,:6]-f[0,3,0])
    rows=[]
    for i,fr in enumerate(F):
        if not np.isfinite(Y[i,0]):continue
        def residual(p):
            """Насколько не хватает частоты центру B2, если это первая пара."""
            U=fr+.985*p
            for _ in range(5):U+=fr-s(p,U)[0]
            fs=s(p,U)
            return fs[1:3].mean()-fs[0]-Y[i,:2].mean()
        pp=brentq(residual,5800.,10200.)
        rows.append(dict(H=H[i],P=pp,M_mT=pp/GAMMA/10))
    save('required_M.csv',rows)
    print('required M',rows[0],rows[-1])
    print('P, reference g',P0,GAMMA)
    rows=[]
    for name in ['base','photo','g42_36','g34_30','g46_40','g42_36_6','g46_38_7']:
        for key,tr in FOLDS.items():
            for ref in range(6):
                f,p,u,g=predict(name,tr,ref=ref)
                val=~tr if key!='all' else tr
                z,cost=match(f,tr,ref=ref)
                residual=f[0][:,z[0]]-f[0,:,ref,None]-Y
                rows.append(dict(name=name,train=key,reference=ref,modes=' '.join(map(str,z[0])),
                        rmse_train=rms(residual[tr]),rmse_val=rms(residual[val]),
                        rmse_first=rms(f[0,val,ref]-F[val])))
    save('reference.csv',rows)

if __name__=='__main__':
    run()
