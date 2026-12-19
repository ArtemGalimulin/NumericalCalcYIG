"""Прыжки по набору возбуждённых мод во всём спектре одного поля."""

import numpy as np
from scipy.special import softmax
from yig_measurements import field_index


def spectrum_at(run, first, field=3500., limits=(-15.,216.)):
    """Взять нормированную передачу в дБ с собственной опорой этого измерения."""
    i = field_index(run,field)
    x = run['frequency'][i]-first
    ok = (x>=limits[0]) & (x<=limits[1])
    return x[ok],run['normalized'][i,ok]


class SpectrumRJ:
    """Обновлять по одной физической моде с интегрированием линейных коэффициентов."""

    def __init__(self,x,y,offsets,labels,tau=1.5,sigma=.006,step=.4,
                 widths=(1.,1.4,1.8,2.2,2.7,3.3,4.,5.,6.), asymmetry_scale=.05):
        """Подготовить формы для всех пар центр и полуширина на частотной сетке."""
        self.x, self.y, self.sigma = x,y,sigma
        self.asymmetry_scale = asymmetry_scale
        use = np.flatnonzero((offsets>0) & (offsets <= 216.))
        self.labels = np.array([(0,0), *labels[use]])
        self.predicted = np.r_[0.,offsets[use]]
        self.J = len(use)
        self.widths = np.asarray(widths)
        locations, prior = [],[]
        for index,c in enumerate(self.predicted):
            if index==0 or tau==0:
                grid = np.array([c])
                logw = np.zeros(1)
            else:
                grid = step*np.arange(np.ceil((c-4*tau)/step),np.floor((c+4*tau)/step)+1)
                logw = -.5*((grid-c)/tau)**2
            locations.append(grid)
            prior.append(np.log(np.repeat(softmax(logw),len(widths))/len(widths)))
        vertices = np.unique(np.concatenate(locations))
        self.c = np.repeat(vertices,len(widths))
        self.w = np.tile(widths,len(vertices))
        self.choices = [(np.searchsorted(vertices,grid)[:,None]*len(widths)
                         +np.arange(len(widths))).ravel() for grid in locations]
        self.log_prior = prior
        self.log_entries = [dict(zip(ids,p)) for ids,p in zip(self.choices,prior)]
        self.X = self.design(x)/sigma
        self.gram = self.X.T@self.X
        self.rhs = self.X.T@(y/sigma)
        self.diagonal = np.stack((1+self.gram.diagonal()[3::2],1+self.gram.diagonal()[4::2],
                                  self.gram.diagonal(1)[3::2]))
        self.pairs = [(3+2*ids[:,None]+np.arange(2)).ravel() for ids in self.choices]

    def design(self,x):
        """Квадратичный фон и поглощающая с дисперсионной частью каждой линии."""
        t = (np.asarray(x)[:,None]-self.c)/self.w
        lorentz = 1/(1+t*t)
        lines = np.stack((-.15*lorentz,self.asymmetry_scale*t*lorentz),
                         axis=-1).reshape(len(x),-1)
        u = (x-100.)/115.
        return np.column_stack((.08*np.ones_like(u),.08*u,.08*u*u,lines))

    @staticmethod
    def cols(state):
        """Столбцы фона и активных линий."""
        return np.concatenate(([0,1,2],(3+2*state[state>=0,None]+np.arange(2)).ravel()))

    def conditional(self,base,j):
        """Получить логарифмические шансы включения для всех форм моды j.

        После исключения остальных столбцов остаётся матрица 2 × 2.
        Её определитель отвечает за штраф за добавление двух коэффициентов.
        """
        cols = self.cols(base)
        ids = self.choices[j]
        at = self.pairs[j]
        block = self.gram[cols[:,None],cols]
        block.flat[::len(cols)+1] += 1.
        links = self.gram[cols[:,None],at]
        inv = np.linalg.inv(block)
        projection = inv @ links
        a,b,d = self.diagonal[:,ids]
        aa,bb = (projection*links).sum(axis=0).reshape(-1,2).T
        a -= aa
        b -= bb
        d -= (projection[:,::2]*links[:,1::2]).sum(axis=0)
        det = a*b-d*d
        if np.any(det<=0):
            raise ArithmeticError('Ошибка в условной ковариации линии.')
        r,s = (self.rhs[at]-self.rhs[cols]@projection).reshape(-1,2).T
        score = .5*((b*r*r+a*s*s-2*d*r*s)/det-np.log(det)) + self.log_prior[j]
        if j==0:
            return score
        k = (base[1:]>=0).sum()
        return np.append(score+np.log((k+1)/(self.J-k)),0.)

    def shuffle(self,state,rng):
        """Перенести профиль между близкими метками, включая обмен двух знаков."""
        for j,h in self.overlap:
            u,v = state[j],state[h]
            if u==v:
                continue
            p,q = self.log_entries[j],self.log_entries[h]
            if (v>=0 and v not in p) or (u>=0 and u not in q):
                continue
            ratio = p.get(v,0.)+q.get(u,0.)-p.get(u,0.)-q.get(v,0.)
            if np.log(rng.random()) < ratio:
                state[j],state[h] = v,u

    def log_fit(self, state):
        """Логарифм правдоподобия с интегрированием амплитуд и фона."""
        cols = self.cols(state)
        gram = self.gram[cols[:,None],cols]
        gram.flat[::len(cols)+1] += 1.
        rhs = self.rhs[cols]
        return .5*(rhs @ np.linalg.solve(gram,rhs) - np.linalg.slogdet(gram)[1])

    def pair_move(self, state, rng):
        """За один ход изменить сразу два профиля с пересекающимися окнами.

        Перестановка ширин обратна сама себе. Противоположные сдвиги
        центров в обе стороны равновероятны. Невозможный ход даёт отказ.
        """
        n = len(self.widths)
        for j,h in self.overlap:
            u,v = state[j],state[h]
            if u<0 or v<0:
                continue
            swap = v%n-u%n if rng.random()<.5 else 0
            shift = rng.integers(-1,2)*n
            offset = swap+shift
            if offset==0:
                continue
            a,b = u+offset,v-offset
            p,q = self.log_entries[j],self.log_entries[h]
            if a not in p or b not in q:
                continue
            trial = state.copy()
            trial[j],trial[h] = a,b
            ratio = self.log_fit(trial)-self.log_fit(state)+p[a]+q[b]-p[u]-q[v]
            if np.log(rng.random()) < ratio:
                state[:] = trial

    def draw(self,seed,sweeps=600,warmup=100,full=False):
        """Один проход обновляет все моды в случайном порядке и меняет знаки."""
        rng = np.random.default_rng(seed)
        state = np.array([rng.choice(ids) if full or i==0 else -1
                          for i,ids in enumerate(self.choices)])
        self.overlap = [(j,h) for j in range(1,len(state)) for h in range(1,j)
                        if self.log_entries[j].keys() & self.log_entries[h].keys()]
        samples = np.zeros((sweeps,len(state)),dtype=int)
        for t in range(-warmup,sweeps):
            for j in rng.permutation(len(state)):
                state[j] = -1
                score = self.conditional(state,j)
                idx = np.argmax(score+rng.gumbel(size=len(score)))
                if idx<len(self.choices[j]):
                    state[j] = self.choices[j][idx]
            self.shuffle(state,rng)
            self.pair_move(state,rng)
            if t>=0:
                samples[t] = state
        return samples

    def coefficients(self,samples,seed=None):
        """Средние линейные коэффициенты либо их условные нормальные реализации."""
        rng = np.random.default_rng(seed)
        answer = np.zeros((len(samples),len(self.rhs)))
        for k,state in enumerate(samples):
            cols = self.cols(state)
            precision = self.gram[cols[:,None],cols]
            precision.flat[::len(cols)+1] += 1.
            coef = np.linalg.solve(precision,self.rhs[cols])
            if seed is not None:
                coef += np.linalg.solve(np.linalg.cholesky(precision).T,rng.standard_normal(len(cols)))
            np.add.at(answer[k],cols,coef)
        return answer

    def predict(self,samples,x):
        """Средний прогноз передачи по цепочке на произвольных частотах."""
        return self.design(x) @ self.coefficients(samples).mean(axis=0)

    def contributions(self,samples,locations,seed,threshold=.01):
        """Выбрать доминирующий вклад в провал в каждой реализации амплитуд.

        Для одинаковых форм параметры разыгрываются раздельно. Самая
        отрицательная добавка слабее порога считается неопределённой.
        """
        rng = np.random.default_rng(seed)
        out = np.zeros((len(samples),len(locations)),int)
        for i,state in enumerate(samples):
            active = np.flatnonzero(state>=0)
            ids = state[active]
            cols = self.cols(state)
            precision = self.gram[cols[:,None],cols]
            precision.flat[::len(cols)+1] += 1.
            coef = np.linalg.solve(precision,self.rhs[cols])
            coef += np.linalg.solve(np.linalg.cholesky(precision).T,rng.standard_normal(len(cols)))
            t = (locations[:,None]-self.c[ids])/self.w[ids]
            drop = (.15*coef[3::2]-self.asymmetry_scale*coef[4::2]*t)/(1+t*t)
            main = drop.argmax(axis=1)
            out[i] = np.where(drop.max(axis=1)>=threshold,active[main],-1)
        return out


def spectrum_check(path, run, first, table, product, locations, tau, rebuild=False,
                   sigma=.006, step=.4, asymmetry_scale=.05):
    """Проверить форму спектра на нечётных отсчётах, обучаясь на чётных.

    В файле сохранены состояния и прогнозы. При смене исходного среза,
    каталога или настроек нужно повторить расчёт с rebuild=True.
    """
    x, y = spectrum_at(run, first)
    prediction = table.offsets([first], product)[0, 0]
    n_chains, sweeps = (4, 3500) if tau else (2, 400)
    inputs = dict(x=x, y=y, points=locations, prediction=prediction, catalog=table.labels,
                  settings=np.array([product, tau, sigma, step, n_chains, sweeps]))
    if asymmetry_scale != .05:
        inputs["asymmetry_scale"] = np.asarray(asymmetry_scale)
    if rebuild or not path.exists():
        model = SpectrumRJ(x[::2], y[::2], prediction, table.labels[1:],
                           tau=tau, sigma=sigma, step=step, asymmetry_scale=asymmetry_scale)
        samples, fits, winners = [], [], []
        for i in range(n_chains):
            seed = 55+i
            chain = model.draw(seed, sweeps=sweeps, warmup=300 if tau else 150, full=i % 2 == 1)
            samples.append(chain)
            fits.append(model.predict(chain, x))
            winners.append(model.contributions(chain, locations, seed+100))
        np.savez_compressed(path, **inputs, labels=model.labels, predicted=model.predicted,
                            centers=model.c, widths=model.w, samples=np.asarray(samples,dtype=np.int32),
                            fits=fits, winners=np.asarray(winners,dtype=np.int16))
    with np.load(path,allow_pickle=False) as handle:
        result = dict(handle)
    for name,value in inputs.items():
        if not np.allclose(value,result[name],rtol=1.e-10,atol=1.e-9,equal_nan=True):
            raise ValueError(f'Изменилось {name}. Повторите расчёт спектра с rebuild=True.')
    return result


def conditional_check(record):
    """Проверить обновление линии прямым пересчётом двух полных определителей."""
    model = SpectrumRJ(record["x"][::2],record["y"][::2],record["prediction"][:10],
                       record["catalog"][1:11],
                       asymmetry_scale=float(record.get("asymmetry_scale",.05)))
    worst = 0.
    for k in (0,5,8):
        state = np.array([ids[len(ids)//2] if j<=k else -1
                          for j,ids in enumerate(model.choices)])
        j = k+1
        fast = model.conditional(state,j)
        old = model.log_fit(state)
        for i in range(0,len(model.choices[j]),10):
            trial = state.copy()
            trial[j] = model.choices[j][i]
            ratio = (model.log_fit(trial)-old+model.log_prior[j][i]
                     +np.log((k+1)/(model.J-k)))
            worst = max(worst, abs(fast[i]-ratio))
    return worst
