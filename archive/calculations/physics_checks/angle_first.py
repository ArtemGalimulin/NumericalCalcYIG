"""Проверка перекоса по кривизне первой линии при 10 К."""
import numpy as np
from field_angle import substrate,basis,DiskSolver,magnetic,relax,stiffness,frequencies
from response_test import (P0,H,F10,read,calibrated,table,WARM,line,save,rms,N,mggg,GT)
from scipy.interpolate import PchipInterpolator

def check(side,degree,r,angles):
    """Какое поле по нормали восстанавливает измеренную первую частоту при данном наклоне."""
    disk=DiskSolver(grid_side=side,thickness_m=12.9e-6,alpha=0)
    x,y,X,Y=basis(side,degree,r)[:4]
    W=X+Y
    val,demag=substrate(x,y)
    ext=calibrated(table(read(81),'uniform'))[0]
    rows=[]
    p=P0*WARM[-1]
    def apply(v):
        return magnetic(disk,v)
    for angle in angles:
        ids=[0,1,3,5,8,11,15,16,20,25,29]
        shift=[]
        for i in ids:
            def freq(v):
                """Пересчитать равновесие, включая поперечное поле ГГГ."""
                u=v*np.array([0,np.tan(np.deg2rad(angle)),1])
                m0=GT*mggg(v/GT,10,N)
                c=m0/(v-N*m0)
                m=u*c/(1+demag*c)
                field=u[:,None]+np.einsum('i,ijk->jk',m,val)
                eq,static,E=relax(field,apply,p)
                k=stiffness(W,W,E,static,apply,p)
                return frequencies((k,0,None),0,0,1)[0]
            v=ext[i]
            change=freq(v)-F10[i]
            # Секущая с первой оценкой df/dX = 1.
            for j in range(10):
                prev=v
                v-=change if j==0 else change/slope
                new=freq(v)-F10[i]
                slope=(new-change)/(v-prev)
                change=new
                if abs(change)<.002:break
            if abs(change)>.002: raise ValueError((H[i],angle,v,change))
            shift.append(v-ext[i])
        inferred=ext+PchipInterpolator(H[ids],shift)(H)
        e=inferred-line(inferred[None],H>0)[0]
        rows.append(dict(side=side,angle=angle,rms=rms(e),maxabs=max(abs(e)),shift3500=shift[2],
                         slope=np.polyfit(H,inferred,1)[0]))
        print(rows[-1],flush=True)
    return rows

if __name__=='__main__':
    rows=check(41,10,14,[0,-.25,-.5,-.75,-1.,-1.25,-1.5,-2.,.5,1.])
    save('angle_b1.csv',rows)
    rows+=check(65,14,24,[0,-.5,-1.,-1.5])
    save('angle_b1.csv',rows)
