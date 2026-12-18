"""Независимые обратимые прыжки для общего набора мод на нескольких полях."""

from dataclasses import dataclass
import numpy as np
from scipy.special import comb, gammaln
from yig_branch_posterior import NAMES, extract_tracks, paired_tracks
from yig_measurements import COLD_TRAIN, COLD_TEST, load_survey


def measurements():
    """Получить две реализации отстроек. Пропуски не заполняются."""
    runs = load_survey()
    fields = np.r_[3350:4101:50, 4350:5001:50]
    passes = []
    for key in (COLD_TRAIN, COLD_TEST):
        first, y = extract_tracks(runs[key], fields)
        y[fields > 4100, 6:] = np.nan
        passes.append((first, y))
    return fields, passes, [runs[COLD_TRAIN], runs[COLD_TEST]]


def subset_weights(row_sums, counts, inclusion=None):
    """Построить веса предложения до запрета совпадений знаковых мод.

    Полином ∏(1 + t S_i) хранит веса подмножеств по числу включённых
    ветвей. Запоминаем коэффициенты префиксов для обратной выборки.
    """
    nodes,n = row_sums.shape
    poly = np.zeros((nodes,n+1,n+1))
    poly[:,0,0] = 1.
    for i in range(n):
        poly[:,i+1] = poly[:,i]
        poly[:,i+1,1:] += row_sums[:,i,None]*poly[:,i,:-1]
    k = np.arange(n+1)
    if np.min(counts) < n:
        raise ValueError('Недостаточно мод в окне.')
    if inclusion is None:
        subset = 1 / ((n+1)*comb(n,k))
    else:
        subset = inclusion**k * (1.-inclusion)**(n-k)
    inv = np.exp(gammaln(counts[:,None]-k+1)-gammaln(counts[:,None]+1))
    return poly, poly[:,-1]*subset*inv


def draw_subsets(rng, n_draws, row_sums, counts, inclusion=None):
    """Предложить узел, K и K ветвей. Логика не использует готовых назначений."""
    poly, weights = subset_weights(row_sums,counts,inclusion)
    cdf = weights.ravel().cumsum()
    if not 0 < cdf[-1] < np.inf:
        raise ArithmeticError('Нет нормируемого предложения.')
    node, k = np.divmod(np.searchsorted(cdf, rng.random(n_draws)*cdf[-1], side='right'),
                        weights.shape[1])
    active = np.empty((n_draws,row_sums.shape[1]),bool)
    for i in range(active.shape[1]-1,-1,-1):
        split = poly[node,i,k] / poly[node,i+1,k]
        active[:,i] = rng.random(n_draws) >= split
        k -= active[:,i]
    assert not k.any()
    return node, active


def accept_injective(ids):
    """Отказать при повторении одного индекса, сохранив предыдущую запись."""
    order = np.sort(ids,axis=1)
    duplicate = ((np.diff(order,axis=1)==0) & (order[:,1:]>=0)).any(axis=1)
    return ~duplicate


@dataclass
class Chain:
    """Сохранённые узлы, знаковые моды, поправки к частотам и индикатор приёма."""
    node: np.ndarray
    labels: np.ndarray
    correction: np.ndarray
    accepted: np.ndarray
    initial: tuple

    @property
    def k(self):
        """Число ветвей, описанных каталогом на каждом шаге, без B1."""
        return (self.labels>=0).sum(axis=1)


class TrackRJ:
    """Состояние состоит из пары P,q и K разных мод с поправками уровня и наклона."""

    def __init__(self,table,fields,first,observed,products=None,rates=None,
                 scatter=.8,bias=1.5,drift=.3,limit=245.,inclusion=None):
        """Подготовить отношение правдоподобий для каждой пары ветвь – мода."""
        self.products = np.arange(1800.,10201.,20) if products is None else np.asarray(products)
        self.rates = np.arange(-4,11)*.001 if rates is None else np.asarray(rates)
        self.inclusion = inclusion
        self.P,self.q = [a.ravel() for a in np.meshgrid(self.products,self.rates,indexing='ij')]
        self.names = np.array(NAMES)[:observed.shape[1]]
        self.y = observed
        x = (fields-3500)/100.
        ref = table.offsets([1900.],self.products)[:,0]
        if np.any(ref[:,-1] <= limit):
            raise ValueError('Каталог не покрывает всё окно.')
        last = np.max(np.where(ref<=limit)[1])+1
        self.labels = table.labels[1:last+1]
        self.valid = ref[:,:last] <= limit
        self.counts = np.repeat(self.valid.sum(axis=1), len(self.rates))
        self.base = table.offsets(first,self.products,last+1)
        self.x = x
        self.parameters = []
        self.edges = []
        self.sums = np.zeros((len(self.P),observed.shape[1]))
        for j,y in enumerate(observed.T):
            ok = np.isfinite(y)
            if not ok.any():
                raise ValueError(f'Нет данных для {self.names[j]}')
            design = np.column_stack((np.ones(ok.sum()),x[ok]))
            def precision(a,b):
                """Ковариация частот после усреднения по двум случайным поправкам."""
                C = scatter**2*np.eye(ok.sum()) + (design*[a*a,b*b]) @ design.T
                return np.linalg.inv(C),np.linalg.slogdet(C)[1]
            W, logdet = precision(bias,drift)
            null, logdet0 = precision(75.,1.5)
            residual = y[ok]-115.
            ref_cost = residual @ null @ residual + logdet0 - logdet
            cov = np.linalg.inv(design.T@design/scatter**2 + np.diag([bias**-2,drift**-2]))
            self.parameters.append((ok,cov@design.T/scatter**2,np.linalg.cholesky(cov)))
            # Остаток линейный по q. Для всей сетки достаточно трёх коэффициентов.
            pred = self.base[:,ok].transpose(0,2,1)
            r = y[ok]-pred
            t = pred*x[ok]
            rw = r@W
            c0 = .5*(ref_cost-(rw*r).sum(axis=-1))
            c1 = (rw*t).sum(axis=-1)
            c2 = -.5*((t@W)*t).sum(axis=-1)
            values,cols,indptr = [],[],[0]
            for ii in range(len(self.products)):
                q = self.rates[:,None]
                logw = c0[ii] + q*(c1[ii]+q*c2[ii])
                w = np.exp(np.where(self.valid[ii],logw,-np.inf))
                self.sums[ii*len(q):(ii+1)*len(q),j] = w.sum(axis=1)
                for row in w:
                    col = np.flatnonzero(row)
                    values.append(np.cumsum(row[col]))
                    cols.append(col)
                    indptr.append(indptr[-1]+len(col))
            self.edges.append((np.array(indptr),np.concatenate(cols),np.concatenate(values)))

    def draw(self,seed,steps=25000,warmup=100,start=0,k0=0):
        """Предложить полное состояние и заменять только при отсутствии конфликтов.

        Непрерывные поправки предлагаются из точного условного нормального
        распределения. При отказе прежние поправки также сохраняются.
        """
        rng = np.random.default_rng(seed)
        size = steps+warmup
        node, active = draw_subsets(rng,size,self.sums,self.counts,self.inclusion)
        z = np.full(active.shape,-1,dtype=int)
        corr = np.full((*active.shape,2),np.nan)
        for j,(ptr,cols,cdf) in enumerate(self.edges):
            selected = np.flatnonzero(active[:,j])
            ix = selected[np.argsort(node[selected])]
            nodes, begin = np.unique(node[ix],return_index=True)
            for l,subset in zip(nodes,np.split(ix,begin[1:]),strict=True):
                a,b = ptr[l:l+2]
                z[subset,j] = cols[a+np.searchsorted(cdf[a:b],rng.random(len(subset))*cdf[b-1])]
            ok, regression, chol = self.parameters[j]
            i = node[ix]
            pred = self.base[i//len(self.rates),:,z[ix,j]][:,ok]
            pred *= 1 + self.q[i,None]*self.x[ok]
            residual = self.y[ok,j]-pred
            corr[ix,j] = residual@regression.T + rng.standard_normal((len(ix),2))@chol.T
        accepted = accept_injective(z)
        source = np.maximum.accumulate(np.where(accepted,np.arange(size),-1))
        # До первого принятого хода остаёмся в заданном начальном состоянии.
        initial = np.full(z.shape[1],-1)
        if k0:
            initial[:k0] = rng.choice(np.flatnonzero(self.valid[start//len(self.rates)]),k0,replace=False)
        index = source[warmup:]
        trace, labels, coeff = node[index],z[index],corr[index]
        trace[index<0],labels[index<0] = start,initial
        coeff[index<0] = np.where(initial[:,None]>=0,0.,np.nan)
        return Chain(trace,labels,coeff,accepted[warmup:],(start,initial))

    def probabilities(self,chain):
        """Доли всех шагов, включая повторы при отказах. Последний столбец — пропуск."""
        return np.array([np.bincount(np.where(row<0,len(self.labels),row),
                                     minlength=len(self.labels)+1) for row in chain.labels.T])/len(chain.node)

    def families(self,mass):
        """Сложить два знака одной гармоники. Не классифицированные уровни учесть отдельно."""
        out = {None:mass[:,-1]}
        for z,r in zip(self.labels,mass.T[:-1]):
            m,n = z
            label = (int(abs(m)),int(n)) if n>=0 else 'не определено'
            out[label] = out.get(label,0.)+r
        return out
