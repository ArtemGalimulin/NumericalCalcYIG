"""Частотно-зависимый отклик ГГГ по тензору проницаемости, с потерями."""
import numpy as np
from scipy.linalg import eigvals
from response_test import (P0,H,F,F10,Y,HOT,TEMP,WARM,SCAN,ROOT,N,GT,read,response,
                           table,calibrated,line,FOLDS,save,rms,mggg)

def model(side):
    """Фиксировать матрицы диска. Параметр width — полная ширина ЭПР ГГГ в Тл."""
    d=read(side)
    C=np.load(ROOT/'arrays'/f'ac_layers_{side}.npz')['coef']
    def solve(p,x,c,width,nu,terms=3,order=6):
        """При заданной частоте ν найти положительные полюса с замороженной μ(ν)."""
        m=x*c/(1+N*c)
        K,V=response(d,'uniform_static',c)
        k=p*K+x*V
        k.flat[::len(k)+1]+=x-p
        h=x-N*m-1j*GT*width/2
        a=np.sqrt(1+m*h/(h*h-nu**2))
        r=(a-1)/(a+1)
        dyn=r*d['mirrors'][0,1]
        if terms>1:
            w=(1/a-.8)**np.arange(order+1)
            w=w[:,None]*(-r*(1-r*r))*r**(2*np.arange(terms-1))
            dyn+=np.einsum('ij,ijkl->kl',w,C[:order+1,:terms-1])
        half=len(k)//2
        L=1j*np.roll(k+p*dyn,half,axis=0)
        L[:half]*=-1
        z=eigvals(L,check_finite=False)
        return z[np.argsort(z.real)[half:half+3]]
    return solve

def poles(solve,p,x,c,width,precise=False,**options):
    """Уточнить комплексную частоту итерациями, проверить приближение общим откликом."""
    estimate=x-p+x*c/(1+N*c)*.135+65.
    z=solve(p,x,c,width,estimate,**options)
    if precise:
        for i in range(3):
            for _ in range(10):
                prev=z[i]
                z[i]=solve(p,x,c,width,prev,**options)[i]
                if abs(z[i]-prev)<1.e-5:break
            assert abs(z[i]-prev)<1.e-5
    else:
        z[0]=solve(p,x,c,width,z[0],**options)[0]
        z[1:]=solve(p,x,c,width,z[1:].mean(),**options)[1:]
    assert np.max(z.imag)<1e-5
    return z

def calibrate(solve,width,guess):
    """Восстановить поле и магнитный момент по B1 с учётом переменной проницаемости."""
    xx,cc=guess
    us=[];gs=[]
    for i,(v,c) in enumerate(zip(xx,cc)):
        for _ in range(6):
            m=mggg(v/GT,10,N)*GT
            z=solve(P0*WARM[-1],v,m/(v-N*m),width,F10[i])
            err=F10[i]-z[0].real
            if abs(err)<1.e-3:break
            v+=err
        assert abs(err)<.001
        g=v*c/(1+N*c)
        for _ in range(7):
            z=solve(P0,v,g/(v-N*g),width,F[i])
            err=F[i]-z[0].real
            if abs(err)<.001:break
            g+=err/.135
        assert abs(err)<.001
        us.append(v);gs.append(g)
    return np.array(us),np.array(gs)

def scan(side,widths):
    """Ширины и отстройки при трёх температурах. Проверка прогноза по полю в обе стороны."""
    solve=model(side)
    x,c,*_=calibrated(table(read(side),'uniform_static'))
    rows=[];checks=[]
    for width in widths:
        u,g=calibrate(solve,width,(x,c))
        for trkey in ['low','high','all','thermal']:
            tr=FOLDS.get(trkey,H>0)
            if trkey=='thermal':
                cols=[(t,i) for t,i in zip(*np.where(np.isfinite(HOT[:,:,0])))]
            else:
                cols=[(-1,i) for i in np.flatnonzero((~tr if trkey!='all' else tr)&np.isfinite(Y[:,0]))]
            for j,i in cols:
                if j<0:
                    v=line(u[None],tr)[0,i]
                    m=line(g[None],tr)[0,i]
                    p,obs,t=P0,Y[i,:2],.0205
                else:
                    v=u[i]
                    m=mggg(v/GT,TEMP[j],N)*GT
                    p,obs,t=P0*WARM[j],HOT[j,i],TEMP[j]
                args=solve,p,v,m/(v-N*m),width
                z=poles(*args)
                a,b=(z[1:]-z[0]).real
                r=SCAN[(abs(SCAN['T']-t)<.001)&(SCAN['H']==H[i])]
                rows.append(dict(side=side,width=width,train=trkey,H=H[i],T=t,
                         lo=a,hi=b,gap=b-a,obslo=obs[0],obshi=obs[1],
                         w0=-z[0].imag,w1=-z[1].imag,w2=-z[2].imag,
                         obs1=np.nanmean(r['wlo']),obs2=np.nanmean(r['whi'])))
                if H[i]==3500 and trkey in ('all','thermal') and t in (.0205,2,10):
                    true=poles(*args,precise=True)
                    checks.append(dict(side=side,width=width,T=t,
                       iter_error=max(abs(z-true)),depth_error=max(abs(z-poles(*args,order=4))),
                       terms_error=max(abs(z-poles(*args,terms=2))),halfspace=max(abs(z-poles(*args,terms=1)))))
            d=[r for r in rows if r['width']==width and r['train']==trkey]
            delta=np.array([[r['lo']-r['obslo'],r['hi']-r['obshi']] for r in d])
            w=np.array([[r['w1'],r['w2']] for r in d])
            print(side,width,trkey,'pair,gap,w',round(rms(delta),3),round(rms(np.diff(delta)),3),round(np.median(w),3),flush=True)
    return rows,checks

if __name__=='__main__':
    rows,checks=scan(81,[.4,.1,0.])
    save('ac_loss.csv',rows)
    save('ac_accuracy.csv',checks)
    a,b=scan(129,[.4])
    save('ac_loss.csv',rows+a)
    save('ac_accuracy.csv',checks+b)
