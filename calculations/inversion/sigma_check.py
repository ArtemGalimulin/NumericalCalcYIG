"""Проверка оценок на полной сетке без изменения основной инверсии."""
from sigma_data import *
from geom_invert import evaluate
rows=read('sigma_estimates.csv')
t=np.array([float(r['noise']) for r in rows])
d=sample([0],120)[:40]
a=evaluate(d,.8).sum(0)
np.testing.assert_allclose(evidence(d,np.full(9,.1),.8,200)[1].ravel(),a[1:]/a[0],atol=1e-10)
result=[]
for s,l in [(1.02,340)]:
    weights=[];probs=[]
    for i in range(64):
        d=sample([i],20)
        ll,m=evidence(d,t,s,l)
        weights.append(ll);probs.append(m)
        if (i+1)%16==0:
            w=np.exp(np.array(weights)-max(weights))
            tot=np.average(probs,weights=w,axis=0)
            print(s,i+1,tot.max(1).round(3),flush=True)
    for name,p in zip(LINES,tot):
        result.append(dict(sigma=s,length=l,line=name,z=p.argmax()+1,prob=p.max(),skip=1-p.sum()))
    save('sigma_assign.csv',result)
