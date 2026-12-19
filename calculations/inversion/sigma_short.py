"""Проверить короткую корреляцию, при которой предпочтительны пропуски."""
from sigma_data import *
t=np.array([float(r['noise']) for r in read('sigma_estimates.csv')])
w=[];p=[]
for i in range(64):
    val,prob=evidence(sample([i],20),t,.35,10)
    w.append(val);p.append(prob)
m=np.average(p,weights=np.exp(np.array(w)-max(w)),axis=0)
print(m.sum(),m.sum(1))
save('sigma_short.csv',[dict(line=name,prob_assigned=sum(row),z=row.argmax()+1,prob=row.max()) for name,row in zip(LINES,m)])
