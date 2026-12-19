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
            scales = np.array([bias, drift])
            # Стандартизованные поправки дают точный нуль, если их масштаб равен нулю.
            scaled_design = design * scales
            cov = np.linalg.inv(np.eye(2) + scaled_design.T @ scaled_design / scatter**2)
            regression = scales[:, None] * (cov @ scaled_design.T) / scatter**2
            self.parameters.append((ok, regression, scales[:, None] * np.linalg.cholesky(cov)))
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
            if not len(selected):
                continue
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


def two_branch_check(table, fields, first, observed, seed=514):
    """Сравнить частоты RJ с прямым перебором назначений двух ветвей.

    Считаем плотности из полных ковариаций заново, без полинома,
    предварительно рассчитанных весов и функции предложения.
    """
    small = TrackRJ(table, fields, first, observed[:, :2],
                    products=[4000., 6200., 7700., 8000.], rates=[0., .003])
    exact = np.zeros((2, len(small.labels)+1))
    for p, q in zip(small.P, small.q):
        valid = np.flatnonzero(table.offsets([1900.], p)[0, 0] <= 245.)
        n = len(valid)
        centers = table.offsets(first, p)[0][:,valid]*(1+q*small.x[:,None])
        ratios = []
        for y in observed[:, :2].T:
            ok = np.isfinite(y)
            X = np.column_stack((np.ones(ok.sum()), small.x[ok]))
            def log_likelihood(residual, scales):
                """Логарифм нормальной плотности без общей константы."""
                C = .8**2*np.eye(ok.sum()) + (X*np.square(scales))@X.T
                return -.5*(np.linalg.slogdet(C)[1]+
                             (residual*np.linalg.solve(C,residual)).sum(axis=0))
            ell = log_likelihood(y[ok,None]-centers[ok], [1.5,.3])
            ell0 = log_likelihood(y[ok]-115., [75.,1.5])
            ratios.append(np.exp(ell-ell0))
        weights = np.outer(np.r_[ratios[0],1.], np.r_[ratios[1],1.])
        weights[:-1,:-1] /= n*(n-1)
        np.fill_diagonal(weights[:-1,:-1],0.)
        weights[:-1,-1] /= 2*n
        weights[-1,:-1] /= 2*n
        exact[:,np.r_[valid,-1]] += [weights.sum(axis=1), weights.sum(axis=0)]
    exact /= exact.sum(axis=1,keepdims=True)
    sampled = small.probabilities(small.draw(seed, steps=100_000))
    return np.max(np.abs(sampled-exact))


def split_rhat(samples):
    """Сравнить изменчивость между половинами цепей и внутри каждой половины."""
    chains = np.vstack(np.split(np.asarray(samples,dtype=float),2,axis=1))
    length = chains.shape[1]
    between = np.var(chains.mean(axis=1),axis=0,ddof=1)
    within = chains.var(axis=1,ddof=1).mean(axis=0)
    return np.sqrt((length-1)/length + between/within)


def sensitivity(tables, fields, first, y, passes, families):
    """Пересчитать вероятности одних и тех же семейств при изменении допущений."""
    table = tables[193]
    def trial(name, grid=table, mask=fields>0, ref=first, obs=y, **opts):
        """Отдельная цепь. При отбрасывании слабых ветвей сохраняем первые шесть."""
        m = TrackRJ(grid, fields[mask], ref[mask], obs[mask], **opts)
        c = m.draw(436, steps=50_000)
        mass = m.families(m.probabilities(c))
        prob = np.array([mass.get(z,np.zeros(len(m.names)))[j]
                         for j,z in enumerate(families[:len(m.names)])])
        return name, np.median(m.P[c.node]), prob
    yield trial('81 × 81', grid=tables[81])
    yield trial('129 × 129', grid=tables[129])
    yield trial('Вдвое мельче шаг P, q', products=np.arange(1800.,10201.,10),
                rates=np.arange(-8,21)*.0005)
    yield trial('Без 3500 Э', mask=fields!=3500)
    yield trial('Только до 4100 Э', mask=fields<=4100)
    yield trial('Без L176–L206', obs=y[:,:6])
    for j,(f,off) in enumerate(passes):
        yield trial(f'Измерение {j+1}', ref=f, obs=off)
    yield trial('Без растяжения', rates=np.array([0.]))
    yield trial('Сдвиг 1 МГц', bias=1.)
    yield trial('Сдвиг 2,5 МГц', bias=2.5)
    yield trial('Включение независимо с p=½', inclusion=.5)
    yield trial('Все назначения обязательны', inclusion=1.)


def hold_out_groups(table,fields,first,y):
    """Исключить целую группу при оценке P, q, затем сравнить частоты без a и b."""
    for group in ([0,1],[2],[3,4],[5],[6,7,8]):
        m = TrackRJ(table, fields, first, np.delete(y,group,axis=1))
        c = m.draw(230, steps=40_000)
        p, q = np.median(m.P[c.node]), np.median(m.q[c.node])
        ok = table.offsets([1900.],p)[0,0] <= 245.
        pred = table.offsets(first,p)[0][:,ok]*(1+q*m.x[:,None])
        labels = table.labels[1:][ok]
        for j in group:
            errors = np.sqrt(np.nanmean((pred-y[:,j,None])**2,axis=0))
            order = np.argsort(errors)
            i = order[0]
            other = next(k for k in order if not np.array_equal(abs(labels[k]),abs(labels[i])))
            yield NAMES[j], p, q, tuple(abs(labels[i]).tolist()), errors[i], errors[other]


def separate_fields(table, fields, first, y, families):
    """На двух блоках независимо определить семейства и проверить перенос отстроек."""
    for train in (fields<=4100, fields>=4350):
        use = np.isfinite(y[train]).any(axis=0)
        model = TrackRJ(table, fields[train], first[train], y[train][:,use])
        chain = model.draw(415, steps=50_000)
        mass = model.probabilities(chain)
        fam = model.families(mass)
        p, q = np.median(model.P[chain.node]), np.median(model.q[chain.node])
        pred = table.offsets(first[~train],p)[0]*(1+q*(fields[~train,None]-3500)/100)
        for j,index in enumerate(np.flatnonzero(use)):
            test = y[~train,index]
            if not np.isfinite(test).any():
                continue
            # Выбор семьи и знака только по данным обучающего блока.
            best = max(fam,key=lambda z:fam[z][j])
            score = np.nan
            if isinstance(best,tuple):
                m,n = best
                match = (np.abs(model.labels[:,0])==m) & (model.labels[:,1]==n)
                z = np.where(match, mass[j,:-1], -1.).argmax()
                score = np.sqrt(np.nanmean((test-pred[:,z])**2))
            yield (int(fields[train].min()), NAMES[index], np.isfinite(y[train,index]).sum(),
                   best, fam[best][j], fam[families[index]][j], score)
