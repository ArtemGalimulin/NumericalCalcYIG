"""Глобальное предложение магнитных параметров и назначений по всему окну."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.special import expit, logit, logsumexp, ndtr
from scipy.stats import multivariate_t

from yig_line_assignment import assignment_sum


def line_weights(observed, centers, sigma, bounds, visibility, extra_count, radius):
    """Вернуть вес пропусков и множители для пар при усечённой погрешности центров."""
    left, right = bounds
    limit = radius / sigma
    normalization = ndtr(limit) - ndtr(-limit)
    limits = np.clip((np.array([left, right])[:, None]-centers)/sigma, -limit, limit)
    inside = np.diff(ndtr(limits), axis=0)[0] / normalization
    absent = 1 - visibility * inside
    delta = (observed[None, :] - centers[:, None]) / sigma
    density = np.where(abs(delta) <= limit,
                       np.exp(-delta**2/2)/(sigma*np.sqrt(2*np.pi)*normalization), 0.)
    clutter = extra_count / (right - left)
    pairs = visibility * density / (absent[:, None] * clutter)
    base = np.log(absent).sum() - extra_count + len(observed)*np.log(clutter)
    return base, pairs


def sample_assignment(pairs, rng):
    """Выбрать совместимое назначение с вероятностью пропорционально его весу."""
    _, n_lines = pairs.shape
    active = np.flatnonzero(pairs.any(axis=1))
    bits = 1 << np.arange(n_lines)
    masks = np.arange(1 << n_lines)
    free = [masks[(masks & bit) == 0] for bit in bits]

    mass = np.zeros(masks.size)
    mass[0] = 1.
    history = []
    for mode in active:
        history.append(mass)
        updated = mass.copy()
        for line in np.flatnonzero(pairs[mode]):
            src = free[line]
            updated[src | bits[line]] += pairs[mode, line]*mass[src]
        mass = updated

    mask = rng.choice(masks.size, p=mass/mass.sum())
    assignment = np.full(n_lines, -1, dtype=int)
    for mode, prefix in reversed(list(zip(active, history, strict=True))):
        if not mask:
            break
        lines = np.flatnonzero((mask & bits != 0) & (pairs[mode] > 0))
        weights = np.r_[prefix[mask], pairs[mode, lines]*prefix[mask ^ bits[lines]]]
        choice = rng.choice(weights.size, p=weights/weights.sum())
        if choice:
            line = lines[choice-1]
            assignment[line] = mode
            mask ^= bits[line]
    return np.r_[0, np.where(assignment >= 0, assignment + 1, -1)]


@dataclass(frozen=True)
class MagneticPoint:
    """Узел магнитной сетки и частоты всех меток в этом узле."""

    magnetization: float
    gamma: float
    frequencies: np.ndarray
    log_weight: float


class GlobalAssignment:
    """Предлагать θ и все метки сразу из распределения при опорных центрах."""

    def __init__(self, catalog_M, catalog_f, reference, bounds, sigma=1.5,
                 visibility=.20, extra_count=2., slack=2., mass_points=211, first_points=81,
                 proposal_reference=None, proposal_sigma=None):
        """Собрать сетку и нормировать вероятности её узлов по всем назначениям."""
        self.reference = np.asarray(reference)
        self.proposal_reference = (self.reference if proposal_reference is None
                                   else np.asarray(proposal_reference))
        self.bounds = bounds
        self.sigma, self.visibility, self.extra_count = sigma, visibility, extra_count
        self.proposal_sigma = sigma if proposal_sigma is None else proposal_sigma
        if not (0 < visibility < 1 and extra_count > 0 and sigma > 0 and self.proposal_sigma > 0):
            raise ValueError("Нужны положительные масштабы и видимость между нулём и единицей.")
        self.slack = slack
        self.target_radius = 6*sigma
        self.grid_radius = self.target_radius + slack
        reach = np.max(np.abs(self.proposal_reference-self.reference))
        self.proposal_radius = max(6*self.proposal_sigma,self.grid_radius+reach)
        models = np.linspace(catalog_M[0], catalog_M[-1], mass_points)
        first = reference[0] + np.linspace(-self.grid_radius, self.grid_radius, first_points)
        f_ref = np.array([np.interp(models, catalog_M, line) for line in catalog_f.T]).T
        nodes, weights, cached_pairs, reference_bases, target_bases = [], [], [], [], []
        self.grid = np.full((mass_points, first_points), -1, dtype=int)
        positions = []
        for i, (M, values) in enumerate(zip(models, f_ref, strict=True)):
            # Равномерный априорный вес в M,g с якобианом g ↔ f00.
            for j, f0 in enumerate(first):
                g = 13*f0/values[0]
                if not 13. <= g <= 34.:
                    continue
                centers = values*g/13
                log_prior = -np.log(values[0]/13)
                if i in (0,mass_points-1):
                    log_prior -= np.log(2)
                if j in (0,first_points-1):
                    log_prior -= np.log(2)
                point = MagneticPoint(M,g,centers,log_prior)
                ref_base, pairs = self.weights(self.proposal_reference,point,self.proposal_radius,
                                               self.proposal_sigma)
                # При фиксированном числе линий вес их отсутствия у мод
                # и пуассоновский множитель не зависят от положения центров.
                target_base, _ = self.weights(reference,point,self.target_radius)
                limit = self.proposal_radius/self.proposal_sigma
                first_log = (-.5*((self.proposal_reference[0]-f0)/self.proposal_sigma)**2
                             - np.log(self.proposal_sigma*np.sqrt(2*np.pi)*(2*ndtr(limit)-1)))
                weights.append(log_prior+ref_base+first_log+np.log(assignment_sum(pairs)))
                self.grid[i,j] = len(nodes)
                positions.append((i,j))
                nodes.append(point)
                cached_pairs.append(pairs)
                reference_bases.append(ref_base)
                target_bases.append(target_base)
        self.points = nodes
        self.positions = np.asarray(positions)
        self.log_normalizer = logsumexp(weights)
        self.probability = np.exp(weights-self.log_normalizer)
        self.reference_pairs = np.array(cached_pairs)
        self.reference_bases = np.array(reference_bases)
        self.target_bases = np.array(target_bases)

    def weights(self, centers, point, radius, sigma=None):
        """Построить веса пар для линий выше B₁ и вес всех пропусков."""
        return line_weights(centers[1:],point.frequencies[1:],self.sigma if sigma is None else sigma,
                            self.bounds,self.visibility,self.extra_count,radius)

    def log_density(self, centers, index, labels, reference=False):
        """Вычислить log p(c,Z | θ) для конкретного назначения, исключая константы."""
        radius = self.proposal_radius if reference else self.target_radius
        sigma = self.proposal_sigma if reference else self.sigma
        point = self.points[index]
        # Форму плотности проверяем только по назначенным парам.
        selected = labels >= 0
        delta = (centers[selected]-point.frequencies[labels[selected]])/sigma
        limit = radius/sigma
        if np.any(abs(delta) > limit+1e-12):
            return -np.inf
        normalizer = np.log(sigma*np.sqrt(2*np.pi)*(2*ndtr(limit)-1))
        base = self.reference_bases[index] if reference else self.target_bases[index]
        n = selected.sum()-1
        left,right=self.bounds
        values = point.frequencies[labels[1:][selected[1:]]]
        inside = (ndtr(np.clip((right-values)/sigma,-limit,limit))
                  -ndtr(np.clip((left-values)/sigma,-limit,limit)))/(2*ndtr(limit)-1)
        log_pair = n*(np.log(self.visibility*(right-left)/self.extra_count)-normalizer)
        return base - normalizer - .5*(delta@delta) + log_pair - np.log1p(-self.visibility*inside).sum()

    def draw(self, rng):
        """Совместно предложить узел и набор меток, включая пропуски."""
        index = rng.choice(len(self.points),p=self.probability)
        return index,sample_assignment(self.reference_pairs[index],rng)

    def local_labels(self, centers, index, labels, rng):
        """Условно перевыбрать назначение одной измеренной линии."""
        _, pairs = self.weights(centers,self.points[index],self.target_radius)
        line = rng.integers(1,len(labels))
        available = np.setdiff1d(np.arange(1,pairs.shape[0]+1),np.delete(labels,line))
        weights = np.r_[1.,pairs[available-1,line-1]]
        result = labels.copy()
        result[line] = np.r_[-1,available][rng.choice(weights.size,p=weights/weights.sum())]
        return result

    def local_node(self, index, rng):
        """Предложить симметричный шаг по двум координатам сетки."""
        x,y = self.positions[index] + rng.integers(-2,3,size=2)
        return self.grid[x,y] if 0 <= x < self.grid.shape[0] and 0 <= y < self.grid.shape[1] else -1


class SpectrumLikelihood:
    """Полное правдоподобие передачи с исключёнными линейными амплитудами."""

    def __init__(self, frequency, signal, sigma_scale=.005):
        """Задать точки спектра и широкие сопряжённые нормальные приоры."""
        self.frequency = np.asarray(frequency)
        self.signal = np.asarray(signal)
        x = (frequency-frequency.mean())/(np.ptp(frequency)/2)
        self.background = np.column_stack((np.ones_like(x),x,x**2))
        self.noise_power = 2.
        self.noise_scale = sigma_scale**2

    def design(self, centers, width):
        """Построить фон, симметричные и дисперсионные вклады."""
        t = (self.frequency[:,None]-centers)/width
        response = 1/(1+t**2)
        return np.column_stack((self.background,-response,t*response))

    def evaluate(self, centers, width, details=False):
        """Интегрировать фон, глубины, асимметрии и дисперсию шума."""
        matrix = self.design(centers,width)
        variance = (np.r_[np.full(3,.10),np.full(2*len(centers),.45)]/.005)**2
        precision = 1/variance
        gram = matrix.T @ matrix + np.diag(precision)
        chol = cho_factor(gram,lower=True,check_finite=False)
        mean = cho_solve(chol,matrix.T@self.signal,check_finite=False)
        residual = self.signal - matrix@mean
        scale = self.noise_scale + .5*(residual@residual + (precision*mean)@mean)
        power = self.noise_power + .5*len(residual)
        log_like = (-np.log(np.diag(chol[0])).sum()-.5*np.log(variance).sum()
                    -power*np.log(scale))
        if details:
            return log_like, matrix, chol[0], mean, power, scale
        return log_like

    def predict(self, centers, width, rng):
        """Сэмплировать истинную кривую, коэффициенты и σ условно на c,w."""
        _, matrix, factor, mean, power, scale = self.evaluate(centers,width,details=True)
        sigma = np.sqrt(scale/rng.gamma(power))
        coefficients = mean + sigma*solve_triangular(factor.T,rng.normal(size=len(mean)),
                                                       check_finite=False)
        return matrix @ coefficients,sigma


def make_shape_proposal(model, reference, slack):
    """Найти масштаб блока центров и ширин один раз до запуска цепочек."""
    from scipy.optimize import least_squares

    n = len(reference)
    low = np.r_[reference-slack,np.full(n,np.log(.4))]
    high = np.r_[reference+slack,np.full(n,np.log(12.))]

    def error(theta):
        """Использовать остаток спектра при лучших линейных коэффициентах."""
        _, matrix, _, coef, _, _ = model.evaluate(theta[:n],np.exp(theta[n:]),details=True)
        return matrix@coef-model.signal

    fits = [least_squares(error,np.r_[reference,np.full(n,np.log(w))],
                          bounds=(low,high),max_nfev=140)
            for w in (1.3,2.7,4.0)]
    best = min(fits,key=lambda fit: fit.cost)
    variance = best.fun@best.fun/(len(best.fun)-3-4*n)
    ridge=np.diag(1/np.r_[np.full(n,.8),np.full(n,.45)]**2)
    covariance=np.linalg.inv(best.jac.T@best.jac/variance+ridge)
    proposal = multivariate_t(best.x,covariance*1.35,df=12)
    return best.x,low,high,np.linalg.cholesky(covariance),proposal


class ShapeMixture:
    """Замороженная смесь для центров и ширин, настроенная на пилотных цепочках."""

    def __init__(self, pilots, low, high, seed=13, components=6):
        """Сгруппировать пилотные состояния в логит-координатах ограничений."""
        from scipy.cluster.vq import kmeans2

        self.low = low
        self.span = high-low
        fraction = (np.concatenate([run.shape[::5] for run in pilots])-low)/self.span
        z = logit(np.clip(fraction,1e-8,1-1e-8))
        center = z.mean(axis=0)
        deviation = np.linalg.cholesky(np.cov(z,rowvar=False)+.002*np.eye(z.shape[1]))
        white = solve_triangular(deviation,(z-center).T,lower=True,check_finite=False).T
        _, group = kmeans2(white,components,minit="++",seed=seed,iter=30)
        self.components,weights=[],[]
        for i in np.unique(group):
            data=z[group==i]
            if len(data)<max(30,z.shape[1]+1):
                continue
            covariance=np.cov(data,rowvar=False)
            scale=1.15*covariance + np.diag(.025*np.diag(covariance)+.001)
            component=multivariate_t(data.mean(axis=0),scale,df=12)
            self.components.append(component)
            weights.append(len(data))
        self.probability=np.asarray(weights)/sum(weights)

    def rvs(self, random_state):
        """Выбрать компоненту и вернуть параметры внутри их приора."""
        rng=random_state
        k=rng.choice(len(self.components),p=self.probability)
        return self.low+self.span*expit(self.components[k].rvs(random_state=rng))

    def logpdf(self, value):
        """Вернуть совместную плотность с якобианом логит-преобразования."""
        fraction=(value-self.low)/self.span
        if np.any((fraction<=0)|(fraction>=1)):
            return -np.inf
        z=logit(fraction)
        terms=[np.log(p)+d.logpdf(z) for p,d in zip(self.probability,self.components,strict=True)]
        return logsumexp(terms)-np.log(self.span*fraction*(1-fraction)).sum()


@dataclass
class JumpRun:
    """Сохранённые состояния и статистика попыток."""

    index: np.ndarray
    labels: np.ndarray
    shape: np.ndarray
    jumps: int
    jump_attempts: int
    shape_accepts: int
    shape_attempts: int


def directional_slice(value, log_density, low, high, cholesky, evaluate, rng):
    """Обновить центры и ширины вдоль симметрично выбранного направления."""
    direction = cholesky @ rng.normal(size=value.size)
    if rng.random() < .55:
        # Дополнительно обновляем локальные пары центра и ширины.
        n = len(value)//2
        line = rng.integers(n)
        keep = np.arange(len(value)) % n == line
        direction[~keep] = 0.
    active = direction != 0.
    a = (low[active]-value[active])/direction[active]
    b = (high[active]-value[active])/direction[active]
    left = np.minimum(a,b).max()
    right = np.maximum(a,b).min()
    level = log_density + np.log(rng.random())
    for _ in range(120):
        distance = rng.uniform(left,right)
        candidate = value + distance*direction
        profile, assignment = evaluate(candidate)
        if profile+assignment >= level:
            return candidate, profile, assignment
        if distance < 0:
            left = distance
        else:
            right = distance
    raise RuntimeError("Не удалось обновить параметры формы направленным срезом.")


def run_chain(model, assignment, shape_proposal, start_index, seed, warmup=1000, steps=8000,
              p_joint=.55, start_shape=None, local_only=False, use_slice=True, trained_shape=None,
              start_labels=None):
    """Обновлять форму и совместно предлагать M,g и назначения с точной поправкой MH."""
    rng = np.random.default_rng(seed)
    mode,lower,upper,cholesky,independence = shape_proposal
    if trained_shape is not None:
        independence = trained_shape
    n = len(assignment.reference)
    index = start_index
    labels = (np.r_[0,np.full(n-1,-1,dtype=int)] if start_labels is None
              else np.asarray(start_labels,dtype=int).copy())
    used = labels[labels >= 0]
    if (labels.shape != (n,) or labels[0] != 0 or np.any(labels < -1)
            or np.any(labels >= assignment.points[index].frequencies.size)
            or np.unique(used).size != used.size):
        raise ValueError("Начальные метки должны быть допустимы, с одной меткой на линию.")
    shape = mode.copy() if start_shape is None else np.asarray(start_shape).copy()

    def target_profile(value):
        """Вычислить логарифм правдоподобия формы и проверить границы."""
        if np.any(value < lower) or np.any(value > upper):
            return -np.inf
        return model.evaluate(value[:n],np.exp(value[n:]))

    profile = target_profile(shape)
    target = assignment.log_density(shape[:n],index,labels)
    reference = assignment.log_density(assignment.proposal_reference,index,labels,reference=True)
    if not np.isfinite(profile+target+reference):
        raise ValueError("Начальное состояние вне поддержки модели.")
    index_trace = np.empty(steps,dtype=int)
    labels_trace = np.empty((steps,n),dtype=int)
    shapes = np.empty((steps,2*n))
    jump_trials = jump_accepts = shape_trials = shape_accepts = 0

    for step in range(-warmup,steps):
        if rng.random() < p_joint:
            jump_trials += step >= 0
            trial_shape, trial_profile = shape, profile
            if local_only:
                if rng.random() < .5:
                    i = assignment.local_node(index,rng)
                    if i < 0:
                        i = index
                    z = labels
                    candidate = assignment.log_density(shape[:n],i,z)
                    correction = assignment.points[i].log_weight-assignment.points[index].log_weight
                else:
                    i,z = index,assignment.local_labels(shape[:n],index,labels,rng)
                    candidate = assignment.log_density(shape[:n],i,z)
                    correction = target-candidate  # Точный условный ход Гиббса.
                ratio = candidate-target+correction
            else:
                i,z = assignment.draw(rng)
                if trained_shape is not None and rng.random() < .25:
                    trial_shape = independence.rvs(random_state=rng)
                    trial_profile = target_profile(trial_shape)
                candidate = assignment.log_density(trial_shape[:n],i,z)
                q_reference = assignment.log_density(assignment.proposal_reference,i,z,reference=True)
                ratio = candidate-target+reference-q_reference
                if trial_shape is not shape:
                    ratio += trial_profile-profile + independence.logpdf(shape)-independence.logpdf(trial_shape)
            if np.log(rng.random()) < ratio:
                changed = i != index or not np.array_equal(z,labels)
                index,labels,target=i,z,candidate
                shape,profile = trial_shape,trial_profile
                if not local_only:
                    reference = q_reference
                jump_accepts += (step >= 0) and changed
        elif use_slice and rng.random() < (.60 if trained_shape is not None else .85):
            shape_trials += step >= 0
            shape,profile,target = directional_slice(
                shape,profile+target,lower,upper,cholesky,
                lambda x: (target_profile(x),assignment.log_density(x[:n],index,labels)),rng)
            shape_accepts += step >= 0
        else:
            shape_trials += step >= 0
            independent = trained_shape is not None or rng.random() < .75
            candidate = (independence.rvs(random_state=rng) if independent else
                         shape + (2.38/np.sqrt(2*n))*(cholesky @ rng.normal(size=2*n)))
            new_profile = target_profile(candidate)
            new_target = assignment.log_density(candidate[:n],index,labels)
            ratio = new_profile-profile+new_target-target
            if independent:
                ratio += independence.logpdf(shape)-independence.logpdf(candidate)
            if np.log(rng.random()) < ratio:
                shape,profile,target=candidate,new_profile,new_target
                shape_accepts += step >= 0
        if step >= 0:
            index_trace[step],labels_trace[step],shapes[step]=index,labels,shape
    return JumpRun(index_trace,labels_trace,shapes,jump_accepts,jump_trials,shape_accepts,shape_trials)


def run_optional_line(model, assignments, shape_proposal, optional_index, start, seed,
                      warmup=1500, steps=12000, count_bias=None, adapt_steps=0, shape_laws=None):
    """Совместно обновлять M,g, метки и наличие одной экспериментальной линии.

    Координаты неактивной линии остаются вспомогательными, с плоской
    плотностью по центру и log ширины в её допустимом окне.
    """
    rng = np.random.default_rng(seed)
    shape,lower,upper,cholesky,independence = shape_proposal
    shape = shape.copy()
    bias = np.zeros(2) if count_bias is None else np.asarray(count_bias,dtype=float).copy()
    n = len(shape)//2
    used = (np.arange(n) != optional_index,np.ones(n,dtype=bool))
    form_used = tuple(np.tile(mask,2) for mask in used)
    log_inactive = (-np.log(upper[optional_index]-lower[optional_index]),0.)
    mask_optional = [optional_index,n+optional_index]
    pattern, index = start
    labels = np.r_[0,np.full(used[pattern].sum()-1,-1,dtype=int)]

    def evaluate(value, kind, i, z):
        """Рассчитать правдоподобие передачи и совместный вес центров и меток."""
        a = used[kind]
        profile = model.evaluate(value[:n][a],np.exp(value[n:][a]))
        magnetic = assignments[kind].log_density(value[:n][a],i,z)
        return profile,magnetic+log_inactive[kind]

    def proposal_weight(kind, i, z):
        """Часть log q, остающаяся после сокращения магнитного приора."""
        law = assignments[kind]
        return law.log_density(law.proposal_reference,i,z,reference=True)-law.log_normalizer

    def form_weight(value, kind):
        """Взвесить активные параметры формы и равномерный довесок для отсутствующей линии."""
        mask = form_used[kind]
        return (shape_laws[kind].logpdf(value[mask])
                - np.log(upper[~mask]-lower[~mask]).sum())

    profile, magnetic = evaluate(shape,pattern,index,labels)
    reference = proposal_weight(pattern,index,labels)
    if not np.isfinite(profile+magnetic+reference):
        raise ValueError("Начальное состояние вне поддержки модели.")
    trace = np.empty((steps,3),dtype=int)
    for step in range(-warmup-adapt_steps,steps):
        if not pattern:
            shape[mask_optional] = rng.uniform(lower[mask_optional],upper[mask_optional])
        if rng.random() < .55:
            k = rng.integers(2)
            i,z = assignments[k].draw(rng)
            a = used[k]
            trial = shape
            correction = 0.
            if k != pattern and shape_laws is not None:
                selected = form_used[k]
                trial = rng.uniform(lower,upper)
                trial[selected] = shape_laws[k].rvs(random_state=rng)
                correction = form_weight(shape,pattern)-form_weight(trial,k)
            candidate_profile = (profile if k==pattern else
                                 model.evaluate(trial[:n][a],np.exp(trial[n:][a])))
            candidate_magnetic = assignments[k].log_density(trial[:n][a],i,z)+log_inactive[k]
            new_reference = proposal_weight(k,i,z)
            ratio = (candidate_profile+candidate_magnetic-profile-magnetic+reference-new_reference
                     +bias[k]-bias[pattern]+correction)
            if np.log(rng.random()) < ratio:
                pattern,index,labels,profile,magnetic,reference = k,i,z,candidate_profile,candidate_magnetic,new_reference
                shape=trial
        else:
            shape,profile,magnetic = directional_slice(
                shape,profile+magnetic,lower,upper,cholesky,
                lambda x: evaluate(x,pattern,index,labels),rng)
        if step < -warmup:
            bias[pattern] -= .16
            bias -= bias.mean()
        if step >= 0:
            trace[step] = pattern,index,np.count_nonzero(labels>=0)
    return (trace,bias) if adapt_steps or count_bias is not None else trace
