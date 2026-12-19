"""Влияет ли плавная ошибка частоты на назначения в единственном проходе?"""
import sys
import numpy as np
from scipy.special import logsumexp
from cold_fit import catalog, H, Y, labels, core, save
from ablation_inference import evidence


def run(side):
    """Сравнить независимые ошибки с корреляцией на масштабе 200 Э."""
    p,c,d=catalog(side)
    rows=[]
    for sigma in [.8,1.6]:
        for length in [0,200]:
            weights=[]
            for j in range(6):
                ok=np.isfinite(Y[:,j])
                h,y=H[ok],Y[ok,j]
                cov=sigma**2*np.eye(len(h))
                if length:
                    cov=.1**2*np.eye(len(h))+sigma**2*np.exp(-abs(h[:,None]-h)/length)
                X=np.c_[np.ones(len(h)),(h-3500)/100]
                alt=cov+(X*[75**2,1.5**2])@X.T
                null=(y-115)@np.linalg.solve(alt,y-115)+np.linalg.slogdet(alt)[1]
                err=d[:,ok,:]-y[None,:,None]
                white=np.linalg.inv(np.linalg.cholesky(cov))@err
                weights.append(.5*(null-np.linalg.slogdet(cov)[1]-np.sum(white**2,axis=1)))
            for use in [core,list(range(6))]:
                w=np.stack([weights[j] for j in use],axis=1)
                bound=np.maximum(w.max(axis=2),0).sum(axis=1)
                cut=bound.max()-100
                ids=np.flatnonzero(bound>=cut)
                blocks=[evidence(w[b]) for b in np.array_split(ids,1+len(ids)//450)]
                norm=logsumexp([r[3] for r in blocks])
                assert cut+np.log(len(w))<norm-30
                mass=sum(np.exp(r[3]-norm)*r[0] for r in blocks)
                for j,b in enumerate(use):
                    rows.append(dict(lines=len(use),sigma=sigma,length=length,line=labels[b],
                               z=mass[j].argmax()+1,prob=mass[j].max(),outside=1-mass[j].sum()))
                print(side,sigma,length,len(use),mass.argmax(axis=1)+1,mass.max(axis=1).round(3),flush=True)
    save(f'cold_correlated_{side}.csv',rows)


if __name__=='__main__':run(int(sys.argv[1]))
