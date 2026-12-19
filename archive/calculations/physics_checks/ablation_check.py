"""Проверки интерполяции и разложение профилей на угловые гармоники."""
import sys
import numpy as np
from scipy.linalg import block_diag
from ablation_disk import Table,CENTER,ROOT,frequencies,problem,PREFIX
from ablation_tracks import trackfile,fast_first,calibrate,name,GT,P0,ANCHOR,H,F,line
from ablation_inference import get_grid
from compare import save
from profiles import decompose

def projection(disk,W):
    """Два квадратичных поля в единицах МГц на радиусе диска."""
    yy,xx=np.nonzero(disk.grid.mask)
    coord=disk.grid.coord_m/disk.radius_m
    x,y=coord[xx],coord[yy]
    parts=[W.T@(a[:,None]*W) for a in (x*x-y*y,2*x*y)]
    return np.array([block_diag(t,t) for t in parts])

def check(side,angles):
    """Сверить спектр в узлах физических параметров с прямым расчётом без таблицы."""
    disk,W,calc=problem(side)
    if not PREFIX:np.save(ROOT/'arrays'/f'quadratic_{side}.npy',projection(disk,W))
    rows=[];modes=[]
    for angle in angles:
        with np.load(trackfile(side,angle)) as z:data=dict(z)
        tab=Table(side,'z' if angle=='stress' else angle)
        first=fast_first(tab)
        for ggg in (False,True):
            strain=angle=='stress'
            model=name(ggg,angle)
            pre=f'{int(ggg)}_nom_all'
            ids=np.array([0,ANCHOR,15,16,len(H)-1])
            xx,gg=data[pre+'_field']
            x,g,w=data[f'{int(ggg)}_nom_raw']
            coeff=data[pre+'_coeff']/P0 if strain else None
            if not strain:
                diff=tab.solve(P0,x,g).ravel()-F
                error_B1=max(abs(diff))
                axis,f=get_grid(data,ggg,'scan','all')
                scan_err=[]
                for p in (6600.,7400.):
                    x0,g0,w0=calibrate(first,p,GT,ggg)
                    x0,g0=line(np.array([x0,g0]),H>0)
                    direct=tab.solve(p,x0[ids],g0[ids],21)
                    interp=np.sort(f[list(axis).index(p),ids],axis=1)
                    scan_err.extend((direct[:,:15]-interp[:,:15]).ravel())
                product_err=max(abs(np.array(scan_err)))
            else:error_B1=product_err=np.nan
            for i in [ANCHOR,0,len(H)-1]:
                k,E,eq,field=calc((xx[i]+CENTER*gg[i])/P0,gg[i]/P0,
                                   'z' if strain else angle,True,strain=coeff)
                f,V=frequencies((k,0,None),0,0,26,True)
                order=data[pre+'_order'][i]
                err=P0*f[order]-data[pre+'_f'][i]
                rows.append(dict(side=side,model=model,H=H[i],b1_interp=error_B1,scan_interp=product_err,
                    max_abs=max(abs(err[:16])),first=err[0],max_detuning=max(abs(err[1:16]-err[0])),
                    max_angle=np.rad2deg(np.arccos(np.clip(eq[2].min(),-1,1)))))
                for j,v in enumerate(V[:,order[:16]].T):
                    a,b=np.split(v,2)
                    prof=np.einsum('ain,in->na',E[:2],np.stack([W@a,W@b]))
                    info,_=decompose(disk,prof)
                    modes.append(dict(side=side,model=model,H=H[i],z=j,rank=order[j],
                                      offset=P0*(f[order[j]]-f[0]),**info))
            print(model,rows[-1],flush=True)
            tag='_stress' if strain else ''
            save(f'{PREFIX}ablation_{side}{tag}_checks.csv',rows)
            save(f'{PREFIX}ablation_{side}{tag}_modes.csv',modes)

if __name__=='__main__':check(int(sys.argv[1]),sys.argv[2:])
