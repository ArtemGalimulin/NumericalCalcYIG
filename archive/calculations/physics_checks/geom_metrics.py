"""Воспроизводимые сводные ошибки по исключённым полям и чувствительность к приору D."""
from geom_report import *

def metrics(n):
    rows=[]
    for free in (0,1):
        with open(ROOT/f'results/geom_test_{n}_{free}.csv') as stream:
            pts=list(csv.DictReader(stream))
        for test,lo,hi in [('fit',0,0),('small',1,6),('large',7,8)]:
            group=[r for r in pts if lo<=int(r['fold'])<=hi]
            for label in ['all',*labels]:
                e=np.array([float(r['err']) for r in group if label=='all' or r['line']==label])
                if len(e):
                    rows.append(dict(n=n,free=free,split=test,line=label,count=len(e),
                                     rmse=np.mean(e**2)**.5,mae=abs(e).mean()))
    save(f'geom_metrics_{n}.csv',rows)
    a=read(n,64)
    g=LO+(HI-LO)*a['q'][:,:8]
    d=g[:,5]
    test=[]
    for lo,hi in [(.30,.70),(.35,.65),(.40,.60),(.3,.4),(.4,.5),(.5,.6),(.6,.7)]:
        for sigma in ['0.8','1.6']:
            t=a[sigma]
            cut=t[(d>=lo)&(d<hi)]
            s=cut.sum(0)
            m=s[1:].reshape(9,40)/s[0]
            row=dict(lo=lo,hi=hi,sigma=sigma,mass=s[0]/t[:,0].sum(),ess=s[0]**2/(cut[:,0]@cut[:,0]))
            for j,label in enumerate(names):
                row[label]=m[j].argmax()+1
                row['p_'+label]=m[j].max()
            test.append(row)
    save(f'geom_D_{n}.csv',test)
if __name__=='__main__':
    for n in [321,193]:metrics(n)

