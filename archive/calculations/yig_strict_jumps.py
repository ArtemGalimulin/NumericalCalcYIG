"""Дальние ходы для спектра с центрами из каталога и переменным числом мод."""

from dataclasses import dataclass
from functools import cached_property, lru_cache

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import gammaln, logsumexp


@dataclass(frozen=True)
class State:
    """Узел магнитной сетки, ширина B1 и пары (номер моды, ширина)."""

    node: int
    first_width: int
    lines: tuple


class StrictSpectrum:
    """Дискретные магнитные параметры и ширины, аналитическое исключение амплитуд."""

    def __init__(self, frequency, signal, frequencies, log_prior, widths, kmax):
        """Зафиксировать окно, прямой каталог и приоры до просмотра цепочек."""
        self.frequency = np.asarray(frequency)
        self.signal = np.asarray(signal)
        self.frequencies = np.asarray(frequencies)
        self.prior = np.exp(np.asarray(log_prior)-logsumexp(log_prior))
        self.widths = np.asarray(widths)
        self.kmax = int(kmax)
        self.eligible = ((self.frequencies>=self.frequency[0])&(self.frequencies<=self.frequency[-1]))
        self.eligible[:,0] = False
        self.modes = [np.flatnonzero(row) for row in self.eligible]
        self.count = self.eligible.sum(axis=1)
        self.cap = np.minimum(self.count,self.kmax)
        if self.kmax<0 or min(self.prior)<=0 or min(self.widths)<=0:
            raise ValueError("Kmax неотрицателен, веса и ширины положительны.")
        x = (frequency-frequency.mean())/(np.ptp(frequency)/2)
        self.background = np.column_stack((np.ones_like(x),x,x*x))
        self.source_power = self.signal@self.signal
        self.nwidth = len(self.widths)
        self.log_density = lru_cache(maxsize=180000)(self.evaluate)

    @lru_cache(maxsize=384)
    def design(self,node):
        """Построить фон, симметричный и дисперсионный вклады для всех ширин."""
        t = ((self.frequency[:,None,None]-self.frequencies[node][None,:,None])
             /self.widths[None,None,:])
        profiles = 1/(1+t*t)
        lines = np.stack((-profiles,t*profiles),axis=-1).reshape(len(t),-1)
        return np.column_stack((self.background,lines))

    @lru_cache(maxsize=384)
    def statistics(self,node):
        """Кэшировать скалярные произведения для быстрого счёта правдоподобия."""
        matrix = self.design(node)
        return matrix.T@matrix, matrix.T@self.signal

    def columns(self,state):
        """Вернуть номера столбцов, соответствующие меткам и ширинам состояния."""
        flat = [state.first_width,*[i*self.nwidth+w for i,w in state.lines]]
        return np.r_[0,1,2,3+2*np.asarray(flat),4+2*np.asarray(flat)]

    def evaluate(self,state,details=False):
        """Интегрировать линейный отклик и дисперсию шума под сопряжённым приором."""
        ids = self.columns(state)
        gram, vector = self.statistics(state.node)
        precision = np.r_[np.full(3,(.005/.10)**2),np.full(len(ids)-3,(.005/.45)**2)]
        block = gram[np.ix_(ids,ids)] + np.diag(precision)
        chol = cho_factor(block,lower=True,check_finite=False)
        coef = cho_solve(chol,vector[ids],check_finite=False)
        scale = .005**2 + .5*max(0., self.source_power-vector[ids]@coef)
        loglike = (.5*np.log(precision).sum()-np.log(np.diag(chol[0])).sum()
                   -(2.+len(self.signal)/2)*np.log(scale))
        if details:
            return loglike,self.design(state.node)[:,ids]@coef
        return float(loglike)

    def predict(self,state,frequency):
        """Перенести среднюю кривую заданного состояния на другие частоты."""
        ids = self.columns(state)
        gram,vector = self.statistics(state.node)
        precision = np.r_[np.full(3,(.005/.10)**2),np.full(len(ids)-3,(.005/.45)**2)]
        coef = np.linalg.solve(gram[np.ix_(ids,ids)]+np.diag(precision),vector[ids])
        selected = np.array([0,*[j for j,_ in state.lines]])
        widths = self.widths[[state.first_width,*[w for _,w in state.lines]]]
        t = (np.asarray(frequency)[:,None]-self.frequencies[state.node,selected])/widths
        x = (frequency-self.frequency.mean())/(np.ptp(self.frequency)/2)
        response = 1/(1+t*t)
        return np.column_stack((np.ones_like(x),x,x*x,-response,t*response))@coef

    def prior_weight(self,state):
        """p(node) p(K) / C(J,K) с равномерным приором каждой ширины."""
        k = len(state.lines)
        j = self.count[state.node]
        log_choose = gammaln(j+1)-gammaln(k+1)-gammaln(j-k+1)
        return (np.log(self.prior[state.node])-np.log(self.cap[state.node]+1)
                -log_choose-(k+1)*np.log(self.nwidth))

    def prior_draw(self,rng):
        """Выбрать любой допустимый узел, набор меток и ширины из приора."""
        node = rng.choice(len(self.prior),p=self.prior)
        k = rng.integers(self.cap[node]+1)
        modes = np.sort(rng.choice(self.modes[node],size=k,replace=False))
        return State(node,int(rng.integers(self.nwidth)),
                     tuple(zip(map(int,modes),map(int,rng.integers(self.nwidth,size=k)),strict=True)))


@dataclass(eq=False)
class Pilot:
    """Замороженные веса узлов и сглаженные вероятности меток и ширин."""

    centers: tuple
    node_prob: np.ndarray
    inclusion: np.ndarray
    widths: np.ndarray
    defensive: float = .05

    @cached_property
    def cumulative(self):
        """Пороговые суммы для быстрого предложения дискретной ширины."""
        return np.cumsum(self.widths,axis=-1)

    def pilot_draw(self, model, rng):
        """Независимо предложить метки вокруг пилотного набора данного узла."""
        node = rng.choice(len(self.node_prob),p=self.node_prob)
        modes = np.flatnonzero(rng.random(self.inclusion.shape[1])<self.inclusion[node])
        if len(modes)>model.kmax:
            return None
        w = (rng.random(len(modes)+1)[:,None]>self.cumulative[node,np.r_[0,modes]]).sum(axis=1)
        return State(node,int(w[0]),tuple(zip(map(int,modes),map(int,w[1:]),strict=True)))

    def draw(self,model,rng):
        """Смешать направленный прыжок с редким предложением из полного приора."""
        return (model.prior_draw(rng) if rng.random()<self.defensive else self.pilot_draw(model,rng))

    @lru_cache(maxsize=180000)
    def _weight(self,node,w0,lines):
        """Плотность сглаженного пилота на конкретном состоянии."""
        if self.node_prob[node]<=0:
            return -np.inf
        p = self.inclusion[node]
        value = np.log(self.node_prob[node])+np.log1p(-p).sum()+np.log(self.widths[node,0,w0])
        for i,w in lines:
            value += np.log(p[i])-np.log1p(-p[i])+np.log(self.widths[node,i,w])
        return value

    def log_density(self,model,state):
        """Точная смесь двух вероятностей предложения."""
        q = self._weight(state.node,state.first_width,state.lines)
        prior = model.prior_weight(state)
        return np.logaddexp(np.log1p(-self.defensive)+q,np.log(self.defensive)+prior)


def pilot_walk(model,nodes=None):
    """Быстро найти сильные наборы, добавляя линии по корреляции с остатком."""
    nodes = range(len(model.prior)) if nodes is None else list(nodes)
    shape = (*model.frequencies.shape,model.nwidth)
    widths = np.full(shape,1/model.nwidth)
    inclusion = np.zeros(model.frequencies.shape)
    best = [None]*len(model.prior)
    scores = np.full(len(best),-np.inf)
    for node in nodes:
        state = max((State(node,w,()) for w in range(model.nwidth)), key=model.log_density)
        configurations = [state]
        design = model.design(node)
        norms = np.linalg.norm(design,axis=0)
        for _ in range(model.cap[node]):
            _, prediction = model.evaluate(state,details=True)
            response = ((model.signal-prediction)@design[:,3:]/norms[3:]).reshape(-1,model.nwidth,2)
            merit = (response**2).sum(axis=2)
            available = np.setdiff1d(model.modes[node],[i for i,w in state.lines])
            modes, w = np.unravel_index(np.argsort(-merit[available].ravel())[:8],(len(available),model.nwidth))
            additions = [State(node,state.first_width,tuple(sorted((*state.lines,(int(available[i]),int(j))))))
                         for i,j in zip(modes,w,strict=True)]
            state = max(additions,key=lambda s:model.log_density(s)+model.prior_weight(s))
            configurations.append(state)
        score = lambda s:model.log_density(s)+model.prior_weight(s)
        chosen = max(configurations,key=score)
        for i,w in ((0,chosen.first_width),*chosen.lines):
            widths[node,i] *= .22
            widths[node,i,w] += .78
        inclusion[node,model.modes[node]] = .018
        for i,_ in chosen.lines:
            inclusion[node,i] = .90
        best[node],scores[node] = chosen,score(chosen)
    node_prob = np.exp((scores-max(scores))/8)
    node_prob /= node_prob.sum()
    return Pilot(tuple(best),node_prob,inclusion,widths)


def local_step(model,state,rng,neighbors):
    """Birth/death, замена моды или ширины, шаг по магнитной сетке."""
    node,w0,lines = state.node,state.first_width,state.lines
    k,j = len(lines),model.count[node]
    move = rng.integers(5)
    occupied = {i for i,w in lines}
    if move==0 and k<model.cap[node]:
        i = rng.choice([i for i in model.modes[node] if i not in occupied])
        w = rng.integers(model.nwidth)
        return State(node,w0,tuple(sorted((*lines,(i,w))))),np.log((j-k)*model.nwidth/(k+1)),move
    if move==1 and k:
        i = rng.integers(k)
        return State(node,w0,lines[:i]+lines[i+1:]),np.log(k/((j-k+1)*model.nwidth)),move
    if move==2 and k and j>k:
        i = rng.integers(k)
        mode = rng.choice([a for a in model.modes[node] if a not in occupied])
        w = rng.integers(model.nwidth)
        return State(node,w0,tuple(sorted((*lines[:i],*lines[i+1:],(mode,w))))),0.,move
    if move==3:
        i = int(rng.integers(k+1))
        w = int(rng.integers(model.nwidth))
        if i==0:
            return State(node,w,lines),0.,move
        i -= 1
        return State(node,w0,(*lines[:i],(lines[i][0],w),*lines[i+1:])),0.,move
    if move==4:
        other = rng.choice(neighbors[node])
        if other>=0 and all(model.eligible[other,i] for i,w in lines):
            return State(other,w0,lines),0.,move
    return state,0.,move


@dataclass(eq=False)
class Run:
    """Холодные состояния, счётчики ходов и обменов температур."""

    states: list
    attempts: np.ndarray
    accepted: np.ndarray
    swaps: np.ndarray
    replica_trace: np.ndarray
    node_visits: np.ndarray | None = None


def sample(model,pilot,neighbors,initial,seed,steps,warmup,global_rate=.30,betas=(1.,),
           bridge=False):
    """Метрополис со смесью предложений и опциональными обменами реплик."""
    rng = np.random.default_rng(seed)
    states = [initial,*[model.prior_draw(rng) for _ in betas[1:]]]
    loglike = np.array([model.log_density(s) for s in states])
    prior = np.array([model.prior_weight(s) for s in states])
    base = np.array([pilot.log_density(model,s) for s in states]) if bridge else prior.copy()
    attempts = np.zeros((len(states),6),dtype=int)
    accepted = attempts.copy()
    swaps = np.zeros((2,len(states)-1),dtype=int)
    replica = np.arange(len(states))
    visits = np.zeros((len(states),len(model.prior)),dtype=int)
    trace = []
    draws = []
    for step in range(steps+warmup):
        for i,beta in enumerate(betas):
            state = states[i]
            if rng.random()<global_rate:
                trial = pilot.draw(model,rng)
                correction = (pilot.log_density(model,state)-pilot.log_density(model,trial)
                              if trial is not None else -np.inf)
                move = 5
            else:
                trial,correction,move = local_step(model,state,rng,neighbors)
            attempts[i,move] += step>=warmup
            if trial is None or trial==state:
                continue
            ell,p = model.log_density(trial),model.prior_weight(trial)
            baseline = pilot.log_density(model,trial) if bridge else p
            gain = beta*(ell+p-loglike[i]-prior[i])+(1-beta)*(baseline-base[i])
            if np.log(rng.random())<gain+correction:
                states[i],loglike[i],prior[i] = trial,ell,p
                base[i] = baseline
                accepted[i,move] += step>=warmup
        if step%5==0:
            for i in range((step//5)%2,len(states)-1,2):
                swaps[0,i] += step>=warmup
                path = loglike+prior-base
                if np.log(rng.random())<(betas[i]-betas[i+1])*(path[i+1]-path[i]):
                    states[i],states[i+1] = states[i+1],states[i]
                    loglike[[i,i+1]] = loglike[[i+1,i]]
                    prior[[i,i+1]] = prior[[i+1,i]]
                    base[[i,i+1]] = base[[i+1,i]]
                    replica[[i,i+1]] = replica[[i+1,i]]
                    swaps[1,i] += step>=warmup
        if step>=warmup:
            draws.append(states[0])
            trace.append(replica.copy())
            visits[np.arange(len(states)),[s.node for s in states]] += 1
    return Run(draws,attempts,accepted,swaps,np.asarray(trace),visits)


@dataclass(eq=False)
class RefinedPilot(Pilot):
    """Сглаженное предложение плюс повторное предложение известных состояний."""

    atom_states: tuple = ()
    atom_probability: np.ndarray | None = None
    atom_fraction: float = .40

    @cached_property
    def atom_lookup(self):
        """Суммарные веса точных состояний пилота."""
        return dict(zip(self.atom_states,self.atom_probability,strict=True))

    def draw(self,model,rng):
        """Предложить одно из пилотных состояний или применить широкую смесь."""
        if rng.random()<self.atom_fraction:
            return self.atom_states[rng.choice(len(self.atom_states),p=self.atom_probability)]
        return super().draw(model,rng)

    def log_density(self,model,state):
        """Учесть точечную и сглаженную части в прямой и обратной вероятности."""
        base = np.log1p(-self.atom_fraction)+super().log_density(model,state)
        weight = self.atom_lookup.get(state,0.)
        return float(np.logaddexp(base,np.log(self.atom_fraction*weight))) if weight else base


def refine_pilot(model,pilot,selected,seed=1,steps=4000):
    """Откалибровать форму предложения короткими запусками в выбранных узлах."""
    from collections import Counter

    rng = np.random.default_rng(seed)
    scores = np.full(len(model.prior),-np.inf)
    inclusion = np.zeros_like(pilot.inclusion)
    widths = pilot.widths.copy()
    all_states, all_weights = [], []
    fixed = np.full((len(model.prior),1),-1,dtype=int)
    nodes = []
    for node in selected:
        initial = pilot.centers[node]
        state = initial
        ell = model.log_density(state)+model.prior_weight(state)
        count = np.zeros(model.frequencies.shape[1])
        width_count = np.full_like(widths[node],.5)
        atoms = Counter()
        for step in range(steps):
            proposed,correction,_ = local_step(model,state,rng,fixed)
            if proposed!=state:
                value = model.log_density(proposed)+model.prior_weight(proposed)
                if np.log(rng.random())<value-ell+correction:
                    state,ell = proposed,value
            if step>=steps//2:
                for i,w in ((0,state.first_width),*state.lines):
                    width_count[i,w] += 1
                    count[i] += 1
                atoms[state] += 1
        available = model.eligible[node]
        draws = sum(atoms.values())
        inclusion[node,available] = np.clip(count[available]/draws,.012,.985)
        widths[node] = width_count/width_count.sum(axis=1,keepdims=True)
        nodes.append((node,atoms))
    candidate = Pilot(pilot.centers,np.zeros_like(scores),inclusion,widths)
    # Оценка массы узла нужна только для предложения. Цель остаётся неизменной.
    for node, atoms in nodes:
        candidate.node_prob[:] = 0
        candidate.node_prob[node] = 1
        candidate._weight.cache_clear()
        values = []
        for _ in range(320):
            state = candidate.pilot_draw(model,rng)
            if state is not None:
                q = candidate._weight(state.node,state.first_width,state.lines)
                values.append(model.log_density(state)+model.prior_weight(state)-q)
        scores[node] = logsumexp(values)-np.log(320)
    mass = np.zeros_like(scores)
    chosen = np.asarray(selected)
    # Умеренно выравниваем узлы, чтобы сохранять предложения в конкурирующие области.
    mass[chosen] = np.exp((scores[chosen]-max(scores[chosen]))/8)
    mass /= mass.sum()
    for node,atoms in nodes:
        draws = sum(atoms.values())
        all_states.extend(atoms.keys())
        all_weights.extend(mass[node]*np.array(list(atoms.values()))/draws)
    # Небольшая часть старого предложения остаётся доступной на всех просмотренных узлах.
    mass = .95*mass+.05*pilot.node_prob
    fresh = inclusion.sum(axis=1)>0
    inclusion[~fresh] = pilot.inclusion[~fresh]
    return RefinedPilot(pilot.centers,mass,inclusion,widths,pilot.defensive,
                        tuple(all_states),np.asarray(all_weights)/sum(all_weights))


def importance_control(model,pilot,seed,attempts):
    """Независимо проверить холодную выборку весами π/q на том же пространстве."""
    rng = np.random.default_rng(seed)
    states,log_weights = [],[]
    for _ in range(attempts):
        state = pilot.draw(model,rng)
        if state is not None:
            states.append(state)
            log_weights.append(model.log_density(state)+model.prior_weight(state)
                               -pilot.log_density(model,state))
    normalized = np.exp(log_weights-logsumexp(log_weights))
    return states,normalized
