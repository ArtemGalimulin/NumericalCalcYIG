"""Чувствительность к магнитным константам при фиксированном контуре и D = 0,45 мм."""
import numpy as np
from photo_modes import basis,geometries,operator,table,F,F10,H,Y,P0,mggg,nz,line,FOLDS,warm,save,rms
from csv import DictReader
from compare import ROOT

def evaluate(s,geo,c,g,ms):
    """Переоценить однородное поле и намагниченность ГГГ только по первой линии."""
    p=10*g*ms
    x=F10+p-180.
    N=nz(geo)
    thermal={}
    for t in (10,2,4,6,8):
        pt=p*(1-23.e-6*t**1.5-1.08e-7*t**2.5)
        for _ in range(9 if t==10 else 1):
            gt=c*g*1e4*mggg(x/(g*1e4),t,N)
            f=s(pt,x+gt,gt)
            if t==10:x=x+F10-f[:,0]
        if t==10:g10=gt
        thermal[t]=f[3,2]-f[3,1]
    gc=F-F10+g10
    for _ in range(8):
        f=s(p,x+gc,gc)
        gc=gc+F-f[:,0]
    assert np.max(abs(F-f[:,0]))<.001
    out=[]
    for fold in ('low','high','all'):
        tr=FOLDS[fold]
        val=~tr if fold!='all' else tr
        u=line(x[None],tr)[0]
        gg=line(gc[None],tr)[0]
        f=s(p,u+gg,gg)
        e=f[:,1:3]-f[:,:1]-Y[:,:2]
        out.append(dict(g=g,Ms_mT=ms,P=p,train=fold,pair=rms(e[val]),mean=rms(e[val].mean(1)),
                        gap=rms(np.diff(e[val],axis=1)),gap3500=f[3,2]-f[3,1],
                        middle3500=f[3,1:3].mean()-f[3,0],gap2K=thermal[2],gap10K=thermal[10]))
    return out

if __name__=='__main__':
    with open(ROOT/'results'/'photo_thermal_selection.csv') as fp:
        row=next(z for z in DictReader(fp) if z['case']=='mount' and z['train']=='all')
    geo=tuple(float(row[t]) for t in ('Lx','Ly','D'))
    op=operator(basis(193,40,48),geo,float(row['dx']),float(row['dy']))
    s=table(op)
    out=[]
    for g,ms in [(2.802,249.5),(2.75,249.5),(2.85,249.5),(2.93,249.5),
                 (2.802,244.51),(2.802,254.49),(2.93,214.),(2.802,214.)]:
        out.extend(evaluate(s,geo,op[2],g,ms))
    save('photo_material.csv',out)

