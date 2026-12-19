"""Дальние обратимые прыжки для девяти ветвей. Вход — только спектры и прямой расчёт."""
from pathlib import Path
import sys
import numpy as np
from scipy.sparse import csr_matrix, vstack
from geom_invert import LINE_COV, ROOT, H, obs, predict, line_scores, prior, save
from geom_catalog import check_alpha, DEFAULT_ALPHA
from geom_forward import LO, HI, NAMES

P = np.arange(5800.,8201.,20.)
LINES = ['B2−','B2+','B3','B4−','B4+','B5','B6','B7','B8']
SIGMA = (.8, 1.6)

def prepare(directory, sigmas=SIGMA, verbose=True):
    """Сохранить отдельные отношения L(мода)/L(пропуск), без перебора назначений."""
    for i in range(64):
        with np.load(ROOT/f'arrays/geos_321_861_{i}.npz') as block:
            check_alpha(block)
            freq=predict(block['f'],P).reshape(-1,len(H),40)
            for s in sigmas:
                score=line_scores(freq,s).reshape(-1,40)
                # Как в контрольном суммировании, пренебрегаем отношениями ниже exp(-32).
                score[score<=-32]=-np.inf
                data=csr_matrix(np.exp(score))
                np.savez(directory/f'{s}_{i}.npz',q=block['q'],a=data.data,
                         b=data.indices,c=data.indptr)
        if verbose and i%8==7: print('Таблица предложений',i+1,'/ 64',flush=True)

if __name__=='__main__' and sys.argv[1]=='prepare':
    prepare(Path(sys.argv[2]))

def polynomial(s):
    """Коэффициенты произведения (1+s_j t), без запрета повторных номеров."""
    coef=np.zeros((len(s),10))
    coef[:,0]=1.
    for j in range(9):
        coef[:,1:j+2]+=s[:,j,None]*coef[:,:j+1]
    return coef

def proposal(directory,sigma):
    """Распределение узлов при временном разрешении повторов мод."""
    parts=[]; points=[]; mass=[]
    for i in range(64):
        with np.load(directory/f'{sigma}_{i}.npz') as data:
            points.append(data['q'])
            a=csr_matrix((data['a'],data['b'],data['c']),shape=(len(data['c'])-1,40))
            parts.append(a)
            s=np.asarray(a.sum(axis=1)).reshape(-1,9)
            mass.append(polynomial(s)@prior)
    mass=np.concatenate(mass)
    assert np.isfinite(mass).all() and np.all(mass>0)
    order=np.argsort(mass)
    cdf=np.cumsum(mass[order])
    return np.vstack(points),vstack(parts,format='csr'),order,cdf/cdf[-1]

def null_posterior(sigma):
    """Условные распределения уровня и наклона каждой ветви без назначения."""
    means=[]; scales=[]
    for col in obs.T:
        mask=np.isfinite(col)
        h=H[mask]
        X=np.c_[np.ones(len(h)),h]
        cov=.01*np.eye(len(h))+sigma**2*np.exp(-abs(h[:,None]-h)/200)
        Q=np.linalg.solve(cov,X).T
        V=np.linalg.inv(np.linalg.inv(LINE_COV)+Q@X)
        means.append([115.,0.]+V@Q@(col[mask]-115.))
        scales.append(np.linalg.cholesky(V))
    return np.array(means),np.array(scales)

def draw(rng,table,null,size):
    """Независимые дальние предложения. Временный повтор номера даёт отказ."""
    _,a,order,cdf=table
    node=order[np.searchsorted(cdf,rng.random(size),side='right')]
    weights=a[(9*node[:,None]+np.arange(9)).ravel()].toarray().reshape(size,9,40)
    s=weights.sum(2)
    F=np.zeros((10,size,10))
    F[0,:,0]=1
    for j in range(9):
        F[j+1]=F[j]
        F[j+1,:,1:]+=s[:,j,None]*F[j,:,:-1]
    total=np.cumsum(F[9]*prior,axis=1)
    k=(total<=rng.random((size,1))*total[:,[-1]]).sum(1)
    z=np.zeros((size,9),dtype=np.int16)
    for j in reversed(range(9)):
        i=np.flatnonzero(k>0)
        yes=s[i,j]*F[j,i,k[i]-1]
        idx=i[rng.random(len(i))*F[j+1,i,k[i]]<yes]
        cumulative=np.cumsum(weights[idx,j],axis=1)
        z[idx,j]=1+(cumulative<=rng.random((len(idx),1))*cumulative[:,[-1]]).sum(1)
        k[idx]-=1
    assert not k.any() and z.max()<=40
    ordered=np.sort(z,axis=1)
    accept=~np.any((np.diff(ordered,axis=1)==0)&(ordered[:,1:]>0),axis=1)
    # Только пропуски имеют два непрерывных параметра. NaN заполняют пустые позиции.
    coeff=np.full((size,9,2),np.nan)
    i,j=np.where(z==0)
    mu,L=null
    coeff[i,j]=mu[j]+np.einsum('ijk,ik->ij',L[j],rng.normal(size=(len(i),2)))
    return node,z,coeff,accept

def chain(table,null,seed,start,total=200000,burn=500):
    """При отказе оставить все компоненты последнего принятого состояния."""
    rng=np.random.default_rng(seed)
    q,a,order,cdf=table
    # Начало задаёт узел и максимальное число доступных различных номеров.
    node0,limit=start
    z0=np.zeros(9,dtype=np.int16)
    w=a[9*node0:9*node0+9].toarray()
    for ix in w.ravel().argsort()[::-1]:
        j,t=divmod(ix,40)
        if w[j,t]==0 or np.count_nonzero(z0)>=limit:break
        if not z0[j] and t+1 not in z0:z0[j]=t+1
    c0=null[0].copy()
    c0[z0>0]=np.nan
    last=node0,z0,c0
    pieces=[]
    for lo in range(0,total+burn,4096):
        node,z,coeff,ok=draw(rng,table,null,min(4096,total+burn-lo))
        prev=np.maximum.accumulate(np.where(ok,np.arange(1,len(ok)+1),0))
        state=[np.concatenate((np.asarray(old)[None],new))[prev]
               for old,new in zip(last,(node,z,coeff))]
        last=tuple(v[-1] for v in state)
        pieces.append((*state,ok))
    node,z,coeff,ok=map(np.concatenate,zip(*pieces))
    assert np.array_equal(np.isnan(coeff[:,:,0]),z>0)
    assert np.any(ok[:burn]), 'Нет принятых ходов за разогрев'
    return node[burn:],z[burn:],ok[burn:],np.count_nonzero(z0),np.argmax(ok)+1,coeff[burn:burn+100]

def run(directory,sigma,verbose=True):
    """Четыре независимые цепи с разными начальными состояниями."""
    table=proposal(directory,sigma)
    q,a,order,cdf=table
    null=null_posterior(sigma)
    starts=[(0,0),(len(cdf)-1,3),(order[-50],6),(order[-1],9)]
    output=[]; stats=[]
    for seed,start in zip([103,211,327,439],starts):
        node,z,ok,k0,first,example=chain(table,null,seed,start)
        k=np.count_nonzero(z,axis=1)
        row=dict(sigma=sigma,seed=seed,start=start[0],start_K=k0,first=first,steps=len(node),
                 acceptance=ok.mean(),change_K=np.mean(np.diff(k)!=0),mean_K=k.mean(),
                 change_geometry=np.mean(np.diff(node//len(P))!=0),unique_nodes=len(np.unique(node)))
        if verbose: print(row,flush=True)
        stats.append(row)
        output.append((node.astype(np.int32),z.astype(np.int8),ok,example))
    nodes,z,accepted,example=map(np.stack,zip(*output))
    np.savez(ROOT/f'arrays/rj_geom_{sigma}.npz',alpha=DEFAULT_ALPHA,q=q,axis=P,node=nodes,z=z,accepted=accepted,
             first100_coeff=example)
    return stats

if __name__=='__main__' and sys.argv[1]=='run':
    stats=[]
    for s in SIGMA: stats+=run(Path(sys.argv[2]),s)
    save('rj_runs.csv',stats)
