"""Как меняется проверка при наклоне в поперечном поле ГГГ."""
from scipy.interpolate import PchipInterpolator
from joint_check import MORE
from tilt import DiskSolver,tilted,parity_blocks
from compare import np,FOLDS,P0,H,F,Y,predict,save,rms,match,solver,CONFIG

def main():
    """Вычислить разности частот двух постановок на одной сетке при общих полях."""
    disk=DiskSolver(grid_side=65,alpha=0)
    blocks=[parity_blocks(disk,j,14) for j in (0,1)]
    rows=[]
    for name in ['photo','g42_36','g34_30','g38_34','g46_38','g42_36_6','g46_38_7']:
        order=solver(name,CONFIG).ids
        for fold,tr in FOLDS.items():
            f,p,u,g=predict(name,tr)
            sample=[0,3,7,13,19,24,29]
            shifts=[]
            for i in sample:
                b,t,_,_=tilted(disk,blocks,name,P0,u[0,i],g[0,i])
                shifts.append((t-b)[order])
            shifts=PchipInterpolator(H[sample],shifts,axis=0)(H)
            val=(~tr if fold!='all' else tr)
            for flag in [False,True]:
                corrected=f+flag*shifts
                z,cost=match(corrected,tr)
                r=corrected[0][:,z[0]]-corrected[0,:,0,None]-Y
                e=r[val]
                rows.append(dict(name=name,train=fold,tilt=flag,offset_rmse=rms(e),
                            first_rmse=rms(corrected[0,val,0]-F[val]),split_rmse=rms(e[:,0]-e[:,1]),
                            modes=' '.join(map(str,z[0]))))
            print(name,fold,rows[-1],flush=True)
            save('tilt_validation.csv',rows)
if __name__=='__main__':
    main()
