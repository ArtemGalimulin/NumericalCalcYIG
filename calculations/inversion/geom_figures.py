"""Спектр и карты кандидатов при 3500 Э. Запуск после geom_report.py."""
from geom_profiles import run
from geom_catalog import ROOT, np, RegularGridInterpolator, save
from matplotlib import pyplot as plt
import csv, sys
def draw(rj=False, verbose=True):
    """Пересчитать 32 набора из распределения параметров и выбрать общую геометрию снимков."""
    method='rj' if rj else 'geom'
    dst=ROOT.parent.parent/'presentation'/'figures'
    rows=list(csv.DictReader(open(ROOT/'tables'/('rj_assign.csv' if rj else 'geom_assign_321.csv'))))[:9]
    names=['B1']+[r['line'] for r in rows]
    nums=[0]+[int(r['z']) for r in rows]
    maps=[]; shares=[]; params=[]
    def record(j,z,disk,profile,g,p,c):
        """Сложить доли ±m и сохранить комплексные амплитуды для снимков."""
        assert nums[len(maps)%10]==z
        v=np.zeros(disk.grid.mask.shape,complex)
        v[disk.grid.mask]=profile[:,0]-1j*profile[:,1]
        r=np.linspace(.01,.95,160)[:,None]
        phi=2*np.pi*np.arange(256)/256
        xy=disk.grid.coord_m/disk.radius_m
        a=RegularGridInterpolator((xy,xy),v)((r*np.sin(phi),r*np.cos(phi)))
        w=np.trapezoid(abs(np.fft.fft(a,axis=1))**2*r,r[:,0],axis=0)
        w/=w.sum()
        w[1:128]+=w[-1:128:-1]
        shares.append(w[:129])
        if z==0:params.append([*g,p,c])
        v[disk.grid.mask]=profile[:,0]
        v/=v.ravel()[abs(v).argmax()]
        v[~disk.grid.mask]=np.nan
        maps.append(v.real.copy())

    run(record=record, rj=rj, numbers=nums)
    w=np.array(shares).reshape(32,10,-1)
    assert np.allclose(w.sum(2),1)
    median=np.median(w,axis=0)
    j=np.argmin(((w-median)**2).sum((1,2)))
    if verbose: print(j,params[j])
    out=[]
    fig,axes=plt.subplots(2,5,figsize=(12,5.25),layout='constrained')
    for i,ax in enumerate(axes.flat):
        m=median[i]
        if verbose: print(names[i],[(int(k),round(100*m[k],1)) for k in m.argsort()[::-1] if m[k]>=.05])
        out.append(dict(line=names[i],z=nums[i],sample=j,**{f'm{k}':m[k] for k in range(13)},**{f'shown{k}':w[j,i,k] for k in range(13)}))
        im=ax.imshow(maps[j*10+i],origin='lower',vmin=-1,vmax=1,cmap='RdBu_r',extent=(-1,1,-1,1))
        ax.add_patch(plt.Circle((0,0),1,fill=False,color='#64748b',lw=.6))
        ax.axis('off')
        ax.set_title(f'{names[i]}   ·   № {nums[i]}',fontsize=13,color='#153957')
    fig.colorbar(im,ax=axes,orientation='horizontal',shrink=.5,aspect=45,pad=.03,label='Поперечная компонента намагниченности  $u_x$  при выбранной фазе')
    fig.savefig(dst/f'{method}_shapes.png',dpi=180)
    save(f'{method}_harmonics.csv',out)
    return fig,out

if __name__=='__main__':draw(rj='--rj' in sys.argv)
