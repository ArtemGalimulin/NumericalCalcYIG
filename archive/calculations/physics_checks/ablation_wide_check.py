"""Проверка выбранных магнитных параметров без интерполяции по P."""
from copy import copy
import numpy as np
from scipy.optimize import linear_sum_assignment
from ablation_disk import Table,CENTER,ROOT,frequencies,problem
from ablation_tracks import trackfile,fast_first,calibrate,GT,P0,ANCHOR,H,F,line,WARM,FOLDS
from ablation_summary import take
from compare import save,BR,rms
from profiles import decompose
from response_test import TEMP,TEMPDATA,WARM as FACTOR,mggg,N

def check(side=193):
    """Пересчитать две частотные шкалы и профили на 3500 Э, включая полное равновесие."""
    disk,W,calc=problem(side)
    rows=[];thermal=[];tests=[]
    proj=np.load(ROOT/'arrays'/f'quadratic_{side}.npy')
    for model in ['ggg','ggg_my','ggg_stress']:
        suffix=model.split('_')[-1] if '_' in model else 'z'
        a='z' if suffix=='stress' else suffix
        tab=Table(side,a)
        with np.load(trackfile(side,suffix)) as file:data=dict(file)
        def offset(block):
            return data['1_nom_'+block+'_coeff'] if suffix=='stress' else np.zeros(2)
        def corrected(p,coeff):
            plus=copy(tab)
            plus.mat=tab.mat+np.einsum('a,aij->ij',coeff,proj)[tab.ids]/p
            return plus
        def convert(f):
            v=f[1]
            return v/np.linalg.norm(v,axis=0)
        x,g=data['1_nom_all_field'][:,ANCHOR]
        k=corrected(P0,offset('all')).matrices((x+CENTER*g)/P0,g/P0)[0]
        ref=convert(frequencies((k,0,None),0.,0.,26,True))
        for test in take('errors',model,side,key='wide')+[dict(P=P0,train='all')]:
            block=test['train']
            coeff=offset(block)
            p=float(test['P'])
            cold=corrected(p,coeff);hot=corrected(p*WARM,coeff)
            fc,fw=fast_first(cold),fast_first(hot)
            x,g,w=calibrate(lambda v,x,g:(fc if v==p else fw)(v,x,g),p,GT,True)
            if block=='all':
                for temp,factor,y in zip(TEMP[:-1],FACTOR[:-1],TEMPDATA[:-1]):
                    m=GT*mggg(x/GT,temp,N)
                    predicted=corrected(p*factor,coeff).solve(p*factor,x,m)[:,0]
                    thermal.append(dict(model=model,P=p,temp=temp,rmse=rms(predicted-y)))
            if p==P0:continue
            xx,gg=line(np.array([x,g]),FOLDS[block])
            modes=np.fromstring(test['indices'],dtype=int,sep=' ')
            estimated=np.sort(cold.solve(p,xx,gg,26),axis=1)
            pts=take('points',model,side,key='wide',train=block)
            errors=[]
            for point in pts:
                i=list(H).index(int(point['H']))
                z=modes[BR.index(point['line'])]
                errors.append(estimated[i,z]-estimated[i,0]-float(point['prediction']))
            tests.append(dict(model=model,train=block,P=p,interp=max(abs(np.array(errors)))))
            if block!='all':continue
            x,g=xx[ANCHOR],gg[ANCHOR]
            k,E,eq,field=calc((x+CENTER*g)/p,g/p,a,True,strain=coeff/p)
            f,v=frequencies((k,0,None),0,0,26,True)
            overlap=abs(ref.conj().T@convert((f,v)))**2
            order=linear_sum_assignment(-overlap)[1]
            for j in range(16):
                z=order[j]
                q,b=np.split(v[:,z],2)
                profile=np.einsum('ain,in->na',E[:2],np.stack([W@q,W@b]))
                info,grid=decompose(disk,profile)
                d=p*(f[z]-f[0])
                rows.append(dict(model=model,P=p,z=j,rank=z,overlap=overlap[j,z],offset=d,
                            full_minus_projected=d-estimated[ANCHOR,z]+estimated[ANCHOR,0],**info))
        print(model,tests[-3:],flush=True)
        for tag,out in [('warm',thermal),('checks',tests),('modes',rows)]:
            save(f'ablation_{side}_wide_{tag}.csv',out)
if __name__=='__main__':check()
