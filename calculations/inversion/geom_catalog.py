"""Быстрое вычисление спектра при разных геометриях. Все частоты в МГц."""
from geom_forward import *
from itertools import combinations_with_replacement
from scipy.interpolate import CubicSpline
from scipy.linalg import solve as lin_solve

def check_alpha(data, expected=DEFAULT_ALPHA):
    """Исключить смешивание расчётов с разными коэффициентами Гильберта."""
    if 'alpha' not in data or float(data['alpha']) != expected:
        raise ValueError(f'Пересчитайте каталог для α={expected:g}.')

def design(q,terms=None):
    """Безразмерные длины и параметры поля. Больше степеней у наиболее нелинейных зависимостей."""
    R,d,t,a,h,D,dx,dy=(LO+(HI-LO)*q[:,:8]).T
    c,v=q[:,8:].T
    x=np.array([(d/R-12.65)/.95,(t/R-6.2)/.5,(a-3.11)/.09,(h-2.68)/.1,
                (D/R-.5)/.21,(dx-.0335)/.0425,(dy-.1075)/.0465,2*c-1,2*v-1]).T
    if terms is None:
        cost=np.array([1.45,2.,1.4,1.35,1.,1.55,1.55,1.,1.])
        terms=[t for k in range(6) for t in combinations_with_replacement(range(9),k)
               if cost[list(t)].sum()<=5.05]
    leg=np.polynomial.legendre.legvander(x,5)
    features=np.ones((len(q),len(terms)))
    for i,term in enumerate(terms):
        for j in set(term):features[:,i]*=leg[:,j,term.count(j)]
    return features,terms

def train(n):
    """Проверить приближение на отдельных геометриях до обучения по всей таблице."""
    arr=np.load(ROOT/f'arrays/geom_sample_{n}.npz')
    q,A,r=arr['q'],arr['A'],int(arr['r'])
    X,terms=design(q)
    print(n,len(q),X.shape,flush=True)
    # Проекция матричных поправок на численный базис их главных компонент.
    w,v=np.linalg.eigh(A@A.T)
    U=v[:,-120:]
    modes=U.T@A
    def fit(x,y):
        return lin_solve(x.T@x+np.eye(x.shape[1])*1.e-7,x.T@y,assume_a='pos')
    K=base_matrices(n,r)
    size=len(q)//8
    test=X[-size:]@fit(X[:-size],U[:-size])@modes
    errors=[]
    for point,pred,truth in zip(q[-size:],test,A[-size:]):
        k=operator(point,np.stack([pred,truth]),K,r)
        f=np.array([frequencies((a,0,None),0.,0.,41) for a in k])
        errors.append((np.diff(f-f[:,:1],axis=0)[0])*6280)
    err=abs(np.array(errors)[:,1:26])
    print('validation errors MHz',np.percentile(err,[50,90,95,99,100]),flush=True)
    np.savez(ROOT/f'arrays/geom_model_{n}.npz',coef=fit(X,U),modes=modes,r=r,K=K,err=err)

def base_matrices(n,r):
    a=np.load(ROOT/f'arrays/geom_basis_{n}.npz')['K']
    m=a.shape[1]//4
    idx=(np.arange(4)[:,None]*m+np.arange(r)).ravel()
    return a[:,idx][:,:,idx]

def operator(q,correction,K,r):
    """Вернуть симметричную матрицу для данной точки и нескольких вариантов поправки."""
    g=LO+(HI-LO)*q[:8]
    c=q[8]*.54
    v=.15*(.97/.15)**q[9]
    return assemble(g,c,v,correction,K,r)

def assemble(g,c,v,correction,K,r):
    L=(g[1]/g[0]-12.65)/.95
    base=K[1]+L*.5*(K[2]-K[0]+L*(K[0]+K[2]-2*K[1]))
    b=(1+v)*c/(1+c*field_scale(g))
    i,j=np.triu_indices(4*r)
    out=np.empty((len(correction),4*r,4*r))
    out[:,i,j]=out[:,j,i]=correction
    out*=np.atleast_1d(b)[:,None,None]
    out+=base
    ind=np.arange(4*r)
    out[:,ind,ind]+=np.atleast_1d(v)[:,None]
    return out

class Catalog:
    def __init__(self,n,alpha=DEFAULT_ALPHA):
        self.alpha=alpha
        a=np.load(ROOT/f'arrays/geom_model_{n}.npz')
        self.coef,self.modes,self.K,self.r=a['coef'],a['modes'],a['K'],int(a['r'])
        self.terms=design(np.zeros((1,10)))[1]

    def compute(self,qs,num=8):
        """Первая частота задаёт координату вдоль поля, P задаёт масштаб."""
        nodes=np.linspace(0,1,num)
        q=np.column_stack([np.repeat(qs,num,axis=0),np.tile(nodes,len(qs))])
        L=design(q,self.terms)[0]@self.coef
        v=.15*(.97/.15)**nodes
        out=[]
        for point,rows in zip(qs,L.reshape(len(qs),num,-1)):
            k=assemble(LO+(HI-LO)*point[:8],.54*point[8],v,rows@self.modes,self.K,self.r)
            f=np.array([frequencies((a,0,None),0.,0.,41,alpha=self.alpha) for a in k])
            out.append(f)
        return np.array(out)

def predict(spec,p):
    """Регулярная сетка P общая для всех геометрий. Интерполяция по частоте B1."""
    v=F[None,:]/p[:,None]
    assert np.all(spec[:,0,0]<v.min()) and np.all(spec[:,-1,0]>v.max())
    return np.array([CubicSpline(np.log(a[:,0]),a[:,1:]-a[:,:1])(np.log(v))*p[:,None,None] for a in spec])

if __name__=='__main__':train(int(sys.argv[1]))
