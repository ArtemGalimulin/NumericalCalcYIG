"""Краевая задача для ГГГ с однородной восприимчивостью в поле по нормали."""
import itertools
import numpy as np
from compare import ROOT,prism
from csv import DictReader
from scipy.interpolate import RectBivariateSpline

def geometry():
    """Взять сторону и смещение по фото 3a, толщину из предыдущей проверки B1."""
    with open(ROOT/'results'/'photo_thermal_selection.csv') as fp:
        r=next(r for r in DictReader(fp) if r['case']=='mount' and r['train']=='all')
    return tuple(float(r[k]) for k in ('Lx','Ly','D','dx','dy'))

def plate(points,src,axis,component,half):
    """Поле единичного слоя из прямоугольных панелей одной грани в точках приёма."""
    i,j=[a for a in range(3) if a!=axis]
    z=points[:,None,axis]-src[None,:,axis]
    if component==axis and np.max(abs(z))==0:return np.zeros_like(z)
    if component==j:i,j=j,i
    x=points[:,None,i]-src[None,:,i]
    y=points[:,None,j]-src[None,:,j]
    result=np.zeros_like(z)
    for p,q in itertools.product([-1,1],repeat=2):
        X,Y=x+p*half[i],y+q*half[j]
        if component==axis:
            result+=p*q*np.arctan(X*Y/(z*np.sqrt(X*X+Y*Y+z*z)))
        else:
            result-=p*q*np.arcsinh(Y/np.sqrt(X*X+z*z))
    return result/(4*np.pi)

def mesh(geo,div):
    """Три четверти разных граней в положительном октанте. Остальные получаем отражениями."""
    faces=[]
    half=np.array(geo)/2
    count=np.maximum(2,np.rint(div*half/max(half)).astype(int))
    for a in range(3):
        q=[np.array([half[i]]) if i==a else (np.arange(count[i])+.5)*half[i]/count[i] for i in range(3)]
        faces.append(np.stack(np.meshgrid(*q,indexing='ij'),axis=-1).reshape(-1,3))
    return faces,half/(2*count)

def response(obs,comp,faces,hw):
    """Сложить поля восьми октантов с учётом нечётности зарядов относительно z."""
    blocks=[]
    for a,src in enumerate(faces):
        v=np.zeros((len(obs),len(src)))
        for signs in itertools.product([-1,1],repeat=3):
            v+=signs[2]*plate(obs,src*signs,a,comp,hw)
        blocks.append(v)
    return np.column_stack(blocks)

def build(div=16):
    """Решить поверхностное уравнение для нескольких χ при единичном внешнем поле."""
    a,b,d,dx,dy=geometry()
    faces,hw=mesh((a,b,d),div)
    K=np.vstack([response(v,i,faces,hw) for i,v in enumerate(faces)])
    incident=np.concatenate([np.full(len(v),float(i==2)) for i,v in enumerate(faces)])
    chi=np.r_[0.,.05,.1,.15,.2,.25,.3,.35,.4,.45,.5,.55,.6,.7,.8,.9,1.,1.15,1.3,1.5,1.75,2.,2.4,3.]
    rhs=chi/(1+chi/2)
    sigma=rhs*incident[:,None]
    for j in range(90):
        updated=rhs*(incident[:,None]+K@sigma)
        err=np.max(abs(updated-sigma))
        sigma=updated
        if err<2e-10:break
    assert err<1e-8
    print(div,'panels',len(incident)*8,'iterations',j,'residual',err,flush=True)
    # Усреднять поле нормальных панелей будем при проектировании на пространственные гармоники.
    axis=np.linspace(0,1.145,65)
    x,y=np.meshgrid(axis,axis)
    xy=np.stack([x,y,np.full_like(x,d/2+.01274)],axis=-1).reshape(-1,3)
    h=[]
    for i in range(0,len(xy),128):
        p=xy[i:i+128]
        Q=response(p,2,faces,hw)
        analytic=prism(p[:,0],p[:,1],.01274,(a,b,d))[2]
        np.testing.assert_allclose(Q@incident,analytic,atol=5.e-13,rtol=0.)
        h.append(Q@sigma)
    hz=np.vstack(h).T.reshape(len(chi),len(axis),len(axis))
    np.savez_compressed(ROOT/'arrays'/f'ggg_surface_{div}.npz',axis=axis,chi=chi,hz=hz)
    print(div,'C=Hz/Happ',hz[[4,10,16],0,0],flush=True)

def fields(div,x,y):
    """Интерполировать с симметричного квадранта над кристаллом в ячейки ЖИГ."""
    a,b,d,dx,dy=geometry()
    data=np.load(ROOT/'arrays'/f'ggg_surface_{div}.npz')
    axis=data['axis']
    assert max(np.max(abs(x+dx)),np.max(abs(y+dy)))<axis[-1]
    return data['chi'],np.array([RectBivariateSpline(axis,axis,h).ev(abs(y+dy),abs(x+dx))
                                 for h in data['hz']])

if __name__=='__main__':
    for n in [12,22,32]:build(n)

