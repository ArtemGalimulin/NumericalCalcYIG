"""Угловые доли на общей сетке профилей при 3500 Э."""
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from cold_fit import ROOT,save

def shares(side):
    v=np.load(ROOT/f'arrays/conv_{side}_40_112.npz')['v'].reshape(121,121,-1)
    x=np.linspace(-.995,.995,121)
    r=np.linspace(.01,.95,160)
    phi=np.arange(256)*2*np.pi/256
    c=RegularGridInterpolator((x,x),v)((r[:,None]*np.sin(phi),r[:,None]*np.cos(phi)))
    w=np.trapezoid(abs(np.fft.fft(c,axis=1))**2*r[:,None,None],r,axis=0)
    w/=w.sum(axis=0)
    w[1:128]+=w[-1:128:-1]
    return w[:129].T

if __name__=='__main__':
    a=np.stack([shares(n) for n in (193,257,321)])
    rows=[]
    for z in [1,2,4,7,8,11,16,19,23,24]:
        w=a[:,z]
        m=w[-1].argmax()
        print(z,w.argmax(1),np.round(100*w[:,m],3),np.max(abs(w[-1]-w[0]))*100)
        for i,n in enumerate([193,257,321]):
            rows.append(dict(z=z,side=n,order=w[i].argmax(),share=w[i].max(),**{f'm{k}':v for k,v in enumerate(w[i,:13])}))
    save('nine_shares.csv',rows)
