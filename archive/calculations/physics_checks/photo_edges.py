"""Метрическая проверка двух контуров на рис. 1b и 3a по круглому диску ЖИГ."""
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.ndimage import map_coordinates, gaussian_filter
import subprocess, tempfile
from compare import ROOT, save

# Углы видимого контура по порядку, первый отрезок вдоль длинной стороны.
CORNERS={'1b':np.array([[780,274],[1132,38],[1319,354],[956,547.]]),
         '3a':np.array([[411,120],[502,176],[440,233],[349,181.]])}
APPROX={'1b':(1039,290,100,100),'3a':(424,181,35,30)}

def digitize(pdf):
    """Из исходных растров PDF получить границу диска по максимуму градиента яркости."""
    from matplotlib.image import imread
    with tempfile.TemporaryDirectory() as td:
        stem=Path(td)/'img'
        subprocess.run(['pdfimages','-j','-f','2','-l','4',str(pdf),str(stem)],check=True)
        for key,num in [('1b',0),('3a',2)]:
            img=imread(f'{stem}-{num:03d}.jpg').mean(axis=2)
            x,y,a,b=APPROX[key]
            t=np.arange(180)*np.pi/90
            r=np.arange(.87,1.131,.002)[:,None]
            xx=x+a*r*np.cos(t)
            yy=y+b*r*np.sin(t)
            sample=map_coordinates(gaussian_filter(img,.9),[yy,xx],order=1)
            dr=np.gradient(sample,axis=0)
            k=dr.argmax(axis=0),np.arange(len(t))
            pts=np.c_[xx[k],yy[k]]
            np.savetxt(ROOT/'arrays'/f'rim_{key}.csv',pts,delimiter=',',header='x_px,y_px',comments='',fmt='%.5f')

def ellipse(points):
    """Оценить центр и матрицу, переводящую видимый эллипс в круг радиуса 1 мм."""
    origin=points.mean(axis=0)
    scale=np.std(points,axis=0)*np.sqrt(2)
    def metric(p):
        return np.array([[p[2],p[4]],[p[4],p[3]]])/scale[None,:]
    def residual(p):
        return np.linalg.norm((points-p[:2])@metric(p).T,axis=1)-1
    fit=least_squares(residual,[*origin,1.,1.,0.],loss='soft_l1',f_scale=.015)
    return fit.x[:2],metric(fit.x),np.sqrt(np.mean(fit.fun**2))

def rect(v):
    """Оценить размеры, угол и смещение центра диска, допуская неточность вершин."""
    c=v.mean(axis=0)
    a=(v[1]-v[0]+v[2]-v[3])/2
    b=(v[3]-v[0]+v[2]-v[1])/2
    phi=np.arctan2(a[1]-b[0],a[0]+b[1])
    rot=np.array([[np.cos(phi),-np.sin(phi)],[np.sin(phi),np.cos(phi)]])
    box=(v-c)@rot
    w,h=box[[1,2],0].sum(),box[[2,3],1].sum()
    delta=-c@rot
    err=box-np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*[w/2,h/2]
    return np.array([w,h,*delta,np.degrees(phi),np.sqrt(np.mean(np.sum(err**2,axis=1)))])

def project(points,corners):
    """Второй способ. Отобразить четыре вершины в квадрат и измерить полуоси диска."""
    rows=[]; rhs=[]
    for (x,y),(u,v) in zip(corners,[(-1,-1),(1,-1),(1,1),(-1,1)]):
        rows.extend([[x,y,1,0,0,0,-u*x,-u*y],[0,0,0,x,y,1,-v*x,-v*y]])
        rhs.extend([u,v])
    mat=np.r_[np.linalg.solve(rows,rhs),1].reshape(3,3)
    p=np.c_[points,np.ones(len(points))]@mat.T
    z=p[:,:2]/p[:,2:]
    def residual(q):
        return np.linalg.norm((z-q[:2])*q[2:],axis=1)-1
    fit=least_squares(residual,[0,0,1.5,1.4],loss='soft_l1',f_scale=.015)
    c=fit.x[:2]; half=fit.x[2:]
    return np.array([*2*half,*(c*half),np.nan,np.sqrt(np.mean(fit.fun**2))])

def measure(key):
    """Основная оценка и чувствительность к разметке углов, без чтения спектров."""
    pts=np.loadtxt(ROOT/'arrays'/f'rim_{key}.csv',delimiter=',',skiprows=1)
    center,T,err=ellipse(pts)
    v=(CORNERS[key]-center)@T.T
    fit=rect(v)
    print(key,'center px',center,'diameters',2/np.linalg.svd(T,compute_uv=False),'rim rms',err)
    print('affine',fit,'projective',project(pts,CORNERS[key]))
    rng=np.random.default_rng(20261219)
    step=6 if key=='1b' else 3
    draw=np.array([rect((v0-center)@T.T) for v0 in CORNERS[key]+rng.uniform(-step,step,(3000,4,2))])
    q=np.quantile(draw,[.05,.95],axis=0)
    print('sensitivity',q)
    return pts,center,T,fit,project(pts,CORNERS[key]),q

if __name__=='__main__':
    import sys
    if len(sys.argv)>1: digitize(sys.argv[1])
    rows=[]
    for key in CORNERS:
        pts,center,T,fit,proj,q=measure(key)
        for label,par in zip(('affine','projective','q05','q95'),[fit,proj,*q]):
            rows.append(dict(panel=key,method=label,**dict(zip(('Lx','Ly','dx','dy','angle','rms'),par))))
    save('photo_geometry.csv',rows)

