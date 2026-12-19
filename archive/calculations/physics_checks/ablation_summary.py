"""Ошибки на полях, исключённых из обучения, и проверка устойчивости назначений."""
import csv
from functools import lru_cache
import numpy as np
from compare import H,Y,BR,ROOT,save,rms
from ablation_inference import evidence,joint

MODELS=['bare','ggg','bare_my','ggg_my','bare_stress','ggg_stress']
TITLES=['Диск','ГГГ','Наклон','ГГГ + наклон','Анизотропия','ГГГ + анизотропия']
TESTS=['nom','M-','M+','g-','g+']

@lru_cache(None)
def read(side,tag,kind,prefix):
    """Сохранённые ошибки, профили и вероятности."""
    with open(ROOT/'results'/f'{prefix}ablation_{side}{tag}_{kind}.csv') as fp:
        return list(csv.DictReader(fp))

def take(kind,model,side=193,prefix='',**cond):
    """Каждый вариант хранится отдельно от альтернативного контура подложки."""
    tag='_stress' if 'stress' in model else ''
    if cond.get('key')=='wide':tag='_wide'
    return [r for r in read(side,tag,kind,prefix) if r['model']==model
            and all(r[k]==str(v) for k,v in cond.items())]

def summary(model,side=193,key='nom',prefix=''):
    """Соединить два блока по исходным наблюдениям с учётом пропущенных линий."""
    tests=[r for r in take('points',model,side,prefix,key=key) if r['train']!='all']
    err=np.full(Y.shape,np.nan)
    first=np.full(len(H),np.nan)
    inds=[]
    for r in tests:
        i=list(H).index(int(r['H']))
        j=BR.index(r['line'])
        assert not np.isfinite(err[i,j])
        assert (r['train']=='low')==(H[i]>=4350)
        err[i,j]=float(r['residual'])
        first[i]=float(r['first_error'])
    np.testing.assert_array_equal(np.isfinite(err),np.isfinite(Y))
    assert np.isfinite(first).all()
    res=dict(side=side,geometry=prefix.strip('_') or 'mount',model=model,key=key,
             rmse=rms(err),mae=np.nanmean(abs(err)),absolute=rms(err+first[:,None]),
             b1=rms(first),gap=rms(err[:,1]-err[:,0]),center=rms(err[:,:2].mean(1)),
             pair=rms(err[:,:2]),other=rms(err[:,2:]),**{b:rms(err[:,j]) for j,b in enumerate(BR)})
    for block in ('low','high'):
        r,=take('errors',model,side,prefix,key=key,train=block)
        inds.append(np.fromstring(r['indices'],dtype=int,sep=' '))
        for k in ['err','gap','P','indices']:res[k+'_'+block]=r[k]
    res['stable']=int(sum(inds[0]==inds[1]))
    return res

def stability(model):
    """Повторение одной и той же метки с обеих сторон при изменении констант."""
    out=[]
    rows=take('errors',model)
    sel=np.array([list(map(int,r['indices'].split())) for r in rows if r['train']!='all'
                  and r['key'] in TESTS])
    assert len(sel)==10
    for j,line in enumerate(BR):
        ids=np.unique(sel[:,j])
        em=sel[0,j]
        same=int(np.sum(sel[:,j]==em))
        r=dict(model=model,line=line,z_low=em,z_high=sel[1,j],same_of_10=same,
               choices=' '.join(map(str,ids)))
        for key in ['nom','scan']:
            for sigma,corr in [(.8,0),(1.6,0),(.8,200),(1.6,200),(3.2,0)]:
                t,=take('posterior',model,train='all',key=key,sigma=sigma,corr=corr,full=0)
                tag=f'{key}_{sigma}_{corr}'
                r['top_'+tag]=t[line+'_top']
                r['prob_'+tag]=float(t[line+'_pr'])
        out.append(r)
    return out

def verify():
    """Пересчитать малую задачу полным перебором без динамического программирования."""
    import itertools,math
    rng=np.random.default_rng(42)
    a=rng.normal(size=(4,3,5))
    for force in [False,True]:
        m,k,p,norm=evidence(a,full=force)
        pairs=0.
        ref=np.zeros_like(m);rk=np.zeros_like(k);rp=np.zeros_like(p)
        for t in range(len(a)):
            for labels in itertools.product(range(-1,5),repeat=3):
                active=[z for z in labels if z>=0]
                n=len(active)
                if len(set(active))!=n or (force and n!=3):continue
                mass=np.exp(sum(a[t,i,z] for i,z in enumerate(labels) if z>=0))
                mass/=4*math.comb(3,n)*math.perm(5,n)
                rp[t]+=mass;rk[n]+=mass
                if labels[:2]==(0,1):pairs+=mass
                for i,z in enumerate(labels):
                    if z>=0:ref[i,z]+=mass
        np.testing.assert_allclose([rk.sum(),rp.sum()],np.exp(norm))
        for result,truth in [(m,ref),(k,rk),(p,rp)]:np.testing.assert_allclose(result,truth/rk.sum())
        if not force:np.testing.assert_allclose(joint(a,norm),pairs/rk.sum())
    print('Проверено полным перебором')

def main():
    """Подготовить сводки и проверить нормировку и совпадение с цепочками."""
    verify()
    rows=[];st=[]
    for model in MODELS:
        for side in [193,129]:
            for key in TESTS+['scan','min','max','wide']:
                rows.append(summary(model,side,key))
        if 'stress' not in model:rows.append(summary(model,129,'nom','first_'))
        if model in ['ggg','ggg_my']:rows.append(summary(model,129,'wide','first_'))
        st+=stability(model)
        for r in take('mass',model):
            np.testing.assert_allclose(sum(map(float,list(r.values())[-21:])),1.,atol=1.e-7)
        rj=take('rj',model)+take('rj',model,key='wide')
        print(model,'max RJ discrepancy',max(float(r['max_deviation']) for r in rj))
    for q in read(65,'','errors',''):
        if q['train']=='all':rows.append(summary(q['model'],65))
    save('ablation_summary.csv',rows)
    save('ablation_stability.csv',st)
    for r in rows:
        if r['side']==193 and r['key'] in ['nom','scan']:
            print(r['model'],r['key'],*[round(float(r[k]),3) for k in
                ('rmse','mae','absolute','b1','gap','center','pair','other',*BR)],
                r['indices_low'],r['indices_high'])

if __name__=='__main__':main()
