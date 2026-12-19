"""Как поле ЖИГ поляризует подложку. Плоские границы, квазистатический отклик."""
import numpy as np
from scipy.fft import rfft2,irfft2,next_fast_len
from scipy.linalg import block_diag
from photo_modes import basis, project_field
from ggg_surface import geometry,fields
from compare import ROOT,prism,P0,nz

def mirror(bas,side,depth):
    """Тензор Ньюэлла для двух слоёв на расстоянии depth между серединами, в мм."""
    from yig_disk_solver import _diagonal_primitive as F, _offdiagonal_primitive as G
    d=np.longdouble(.0129*side/2)
    height=np.longdouble(depth*side/2)
    axis=np.arange(1-side,side,dtype=np.longdouble)
    # Сначала вторые разности по z. В x,y шаг равен 1, результат можно переиспользовать.
    v=np.arange(-side,side+1,dtype=np.longdouble)
    x,y=v[None,:],v[:,None]
    arr=np.zeros((3,len(v),len(v)),np.longdouble)
    for dz,k in [(-d,1),(0,-2),(d,1)]:
        z=height+dz
        arr+=k*np.stack((F(x,y,z),G(x,y,z),F(z,x,y)))
    xx,xy,zz=np.asarray(-np.diff(np.diff(arr,2,axis=1),2,axis=2)/(4*np.pi*d),float)
    assert np.max(abs(xx+xx.T+zz))<1e-8
    shape=(next_fast_len(2*side-1,real=True),)*2
    g=np.zeros((4,*shape))
    ids=np.asarray(axis,int)%shape[0]
    g[:,ids[:,None],ids[None,:]]=np.stack([xx,xx.T,xy,zz])
    k=rfft2(g).real
    x,y,X,Y,A,B=bas
    mask=(np.rint(y*side/2).astype(int)+side//2,np.rint(x*side/2).astype(int)+side//2)
    def forward(w):
        a=np.zeros((w.shape[1],side,side))
        a[:,mask[0],mask[1]]=w.T
        return rfft2(a,s=shape)
    def inverse(u):
        return irfft2(u,s=shape)[:,mask[0],mask[1]].T
    # Нормальный компонент магнитного момента изображения имеет положительный знак.
    static=-inverse(k[3]*forward(np.ones((len(x),1))))[:,0]
    S=project_field(bas,static,0)[1]
    # Знак поперечных компонент изображения противоположен.
    D=np.zeros_like(S)
    q=np.column_stack([X,-Y]); j=np.column_stack([Y,X])
    for start in range(0,len(S),12):
        sl=slice(start,start+12)
        u,v=forward(q[:,sl]),forward(j[:,sl])
        D[:,sl]=-q.T@inverse(k[0]*u+k[2]*v)-j.T@inverse(k[1]*v+k[2]*u)
    np.testing.assert_allclose(D,D.T,atol=1.e-10)
    return S,D

def build(side=129,degree=28,r=36,images=4):
    """Табулировать проекции полей ГГГ, отклик на ЖИГ и пробные поля напряжений."""
    a,b,d,dx,dy=geometry()
    bas=basis(side,degree,r)
    x,y,X,Y,A,B=bas
    def proj(h):
        return project_field(bas,h,0)[1]
    matrices=dict(energy=block_diag(A,B),uniform=proj(prism(x+dx,y+dy,.01274,(a,b,d))[2]),
                  quad=proj(x*x-y*y),radial=proj(x*x+y*y),skew=proj(2*x*y))
    for div in [12,22,32]:
        chi,field=fields(div,x,y)
        matrices['surface'+str(div)]=np.array([proj(h) for h in field])
    print(side,'surface projected',flush=True)
    mirrors=np.array([mirror(bas,side,.02548+2*i*d) for i in range(images)])
    np.savez_compressed(ROOT/'arrays'/f'ggg_response_{side}.npz',chi=chi,mirrors=mirrors,**matrices)
    print(side,'ready',flush=True)
if __name__=='__main__':
    build(81,18,22)
    build()
    build(193,40,56)

