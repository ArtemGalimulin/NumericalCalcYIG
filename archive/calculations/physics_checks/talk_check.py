"""Проверка к докладу. Однородная анизотропия только в ЖИГ, без сдвига отдельных мод."""
import sys
import numpy as np
from scipy.optimize import minimize_scalar,linear_sum_assignment
from scipy.interpolate import CubicSpline
from ablation_tracks import H,F,F10,line,FOLDS,P0,GT,WARM,N,fast_first
from ablation_disk import Table,CENTER,PREFIX,ROOT
from response_test import TEMP,TEMPDATA,WARM as FACTOR
from compare import Y,BR,save,rms,mggg

def fit(side):
    """Получить шкалу поля по B1. Внешнее поле внутри закона Бриллюэна не включает HA."""
    tab=Table(side,'z')
    first=fast_first(tab)
    def calibration(p,A):
        x=F10+p*WARM-150.
        for _ in range(7):
            w=GT*mggg((x-A)/GT,10,N)
            x+=F10-first(p*WARM,x,w)
        g=w+(F-F10)/CENTER
        for _ in range(9):g+=(F-first(p,x,g))/CENTER
        assert max(abs(first(p,x,g)-F))<.001
        return x,g
    def thermal(p,A):
        x,_=calibration(p,A)

        # Тёплые поля не зависят от частот прочих ветвей.
        m=GT*np.concatenate([mggg((x-A)/GT,t,N) for t in TEMP[:-1]])
        return first(np.repeat(p*FACTOR[:-1],len(x)),np.tile(x,len(TEMP)-1),m).reshape(-1,len(x))-TEMPDATA[:-1]
    out=[];points=[];held=[]
    for block in ['low','high']:
        tr=FOLDS[block];test=~tr
        pw=minimize_scalar(lambda p:rms(thermal(p,0)[:,tr]),bounds=(5700,7800),method='bounded',options={'xatol':1}).x
        for tg in ['warm','free','anis']:
            ps=np.array([pw]) if tg=='warm' else np.arange(5700.,7801.,300)
            values=[];amps=[]
            for p in ps:
                A=0. if tg!='anis' else minimize_scalar(lambda a:rms(thermal(p,a)[:,tr]),bounds=(-1800,1800),method='bounded',options={'xatol':1}).x
                amps.append(A)
                x,g=line(np.array(calibration(p,A)),tr)
                f=tab.solve(p,x,g,21)
                values.append(f[:,1:]-f[:,:1])
            axis=ps if len(ps)==1 else np.arange(5700.,7801.,10.)
            grid=np.array(values) if len(ps)==1 else CubicSpline(ps,values)(axis)
            cost=np.nansum((grid[:,tr,None,:]-Y[None,tr,:,None])**2,axis=1)
            for skip in [-1,0,1,2,3,4,5]:
                # 5 означает исключение целой группы B2.
                used=np.arange(5)>1 if skip==5 else np.arange(5)!=skip
                def score(c):
                    a,b=linear_sum_assignment(c[used])
                    return c[used][a,b].sum()
                idx=np.argmin([score(c) for c in cost])
                p=axis[idx];A=np.interp(p,ps,amps)
                ids=linear_sum_assignment(cost[idx])[1]
                for j in np.flatnonzero(~used):
                    ok=test & np.isfinite(Y[:,j])
                    delta=grid[idx,ok]-Y[ok,j,None]
                    dist=np.sqrt(np.mean(delta**2,axis=0))
                    a,b=dist.argsort()[:2]
                    for i in np.flatnonzero(ok):
                        held.append(dict(block=block,method=tg,skip=skip,H=H[i],branch=BR[j],
                            P=p,obs=Y[i,j],best=a+1,second=b+1,rmse=dist[a],runner=dist[b],
                            pred=grid[idx,i,a],other=grid[idx,i,b],nearest=1+abs(grid[idx,i]-Y[i,j]).argmin()))
                err=grid[idx][:,ids]-Y
                # Ближайшая мода для исключённой ветви на другом блоке без запрета повторений.
                best=np.argmin(np.nansum((grid[idx,test,None,:]-Y[test,:,None])**2,axis=0),axis=1)
                row=dict(block=block,method=tg,skip=skip,P=p,A_mT=1000*A/GT,
                    warm=rms(thermal(p,A)[:,test]),rmse=rms(err[test]),gap=rms(np.diff(err[test,:2])),
                    ids=' '.join(map(str,ids+1)),nearest=' '.join(map(str,best+1)),
                    **{b:rms(err[test,j]) for j,b in enumerate(BR)})
                out.append(row)
                if skip==-1:
                    print(row,flush=True)
                    for i in np.flatnonzero(test):
                        for j,b in enumerate(BR):
                            if np.isfinite(Y[i,j]):
                                points.append(dict(method=tg,H=H[i],branch=b,z=ids[j]+1,obs=Y[i,j],pred=grid[idx,i,ids[j]]))
    save(f'{PREFIX}talk_{side}.csv',out)
    save(f'{PREFIX}talk_held_{side}.csv',held)
    save(f'{PREFIX}talk_points_{side}.csv',points)
if __name__=='__main__':fit(int(sys.argv[1]))
