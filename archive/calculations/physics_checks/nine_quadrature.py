"""Влияние шага интегрирования по параметрам на вероятности девяти ветвей."""
import numpy as np
from cold_weak import weights,posterior,tracks,Y,labels,ROOT,save
from cold_fit import F,RectBivariateSpline
def run():
    a=np.load(ROOT/'arrays/weak_spectra.npz')
    obs=np.c_[Y[:,:6],tracks(a['f'],a['y'],.015)]
    tab=np.load(ROOT/'arrays/cold_mono_193.npz')
    fun=[RectBivariateSpline(tab['c'],tab['v'],d) for d in tab['d'].transpose(2,0,1)]
    rows=[]
    for step in (40,20,10):
        p,c=np.meshgrid(np.linspace(5800,8200,2400//step+1),np.linspace(0,.54,2160//step+1))
        blocks=[]
        for i in np.array_split(np.arange(p.size),1+p.size//2500):
            x=p.ravel()[i,None]
            v=F[None,:]/x
            y=c.ravel()[i,None]+0*v
            d=np.stack([fn.ev(y,v)*x for fn in fun],axis=2)
            blocks.append(weights(d,obs,.8,200))
        mass=posterior(np.concatenate(blocks))
        print(step,mass.argmax(1)+1,mass.max(1).round(5),flush=True)
        for label,r in zip(labels,mass):
            rows.append(dict(step=step,dc=step/4000,line=label,z=r.argmax()+1,prob=r.max(),outside=1-r.sum()))
        save('nine_quadrature.csv',rows)
if __name__=='__main__':run()
