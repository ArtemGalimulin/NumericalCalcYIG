"""Проверки, не использующие индивидуальных поправок к частотам."""
from summary import winners, read
from joint_check import SHAPES, MORE
from thermal import temp_scan
from compare import (np,H,F,F10,Y,P0,FOLDS,GEO,CONFIG,solver,predict,save,rms,
                     GAMMA,WARM,match,line,nz,mggg,prism,assess)


def warm_test():
    """Проверить все размеры на тёплом дублете и на абсолютной частоте B1."""
    rows=[]
    for name in (*SHAPES,*MORE):
        s=solver(name,CONFIG)
        c0=prism(0.,0.,.01274,GEO[name])[2]
        G10=GAMMA*1e4*c0*mggg(H*1e-4,10.,nz(GEO[name]))
        f10=s(P0*WARM,GAMMA*H+G10,G10)[:,0]
        warm=temp_scan(name)
        splits=[f[3,2]-f[3,1] for t,_,f,_ in warm if t%2==0]
        _,_,_,G=predict(name,H>0)
        rows.append(dict(name=name,**{f't{2*(j+1)}':v for j,v in enumerate(splits)},
                         change10minus2=splits[-1]-splits[0],exact10=rms(f10-F10),
                         G4000_mT=G[0,13]/(GAMMA*10),M4000_mT=G[0,13]/(GAMMA*10*c0),
                         Nzz=nz(GEO[name]),factor=c0))
    save('warm_shapes.csv',rows)
    print('10K > 2K',sum(r['change10minus2']>0 for r in rows),len(rows))
    print('exact at 10K',min(r['exact10'] for r in rows),max(r['exact10'] for r in rows))
    print('selected',next(r for r in rows if r['name']=='g42_36_6'))


def test_field():
    """Сохранить одинаковую процедуру определения суммарного поля для каждой модели."""
    rows=[]
    for key,tr in FOLDS.items():
        name=winners(key)['pair_train']['name']
        val=~tr if key!='all' else tr
        s=solver(name,CONFIG)
        _,_,_,g=predict(name,tr,mode='conditional')
        # Вход на проверке использует только H. Поле в центре вновь калибруем по B1 на обучении.
        for rule,G in [('constant',np.full_like(g,g[0,tr].mean())),
                       ('proportional',line(g,tr,zero=True)),('linear',line(g,tr))]:
            U=F[None,:]+.985*P0
            for _ in range(6):
                U+=F-s(P0,U,G)[...,0]
            U=line(U,tr)
            f=s(P0,U,G)
            z=match(f,tr)[0][0]
            err=(f[0][:,z]-f[0,:,:1]-Y)[val]
            e0=(f[0,:,0]-F)[val]
            rows.append(dict(train=key,shape=name,law=rule,offset=rms(err),
                             absolute=rms(err+e0[:,None]),split=rms(err[:,1]-err[:,0]),
                             first=rms(e0),modes=' '.join(map(str,z))))
    save('field_laws.csv',rows)
    for r in rows:print(r)


def test_refinement():
    """Проверить те же геометрии на густой сетке с замороженными и заново выбранными модами."""
    rows=[]
    for key,tr in FOLDS.items():
        val=~tr if key!='all' else tr
        for name in ('base',winners(key)['pair_train']['name']):
            labels=match(predict(name,tr)[0],tr)[0][0]
            for n,d in [(193,40),(257,48)]:
                f=predict(name,tr,config=(n,d,12.9))[0]
                picked=match(f,tr)[0][0]
                for rule,z in [('fixed',labels),('new',picked)]:
                    err=(f[0][:,z]-f[0,:,:1]-Y)[val]
                    rows.append(dict(train=key,shape=name,n=n,rule=rule,offset=rms(err),
                                split=rms(err[:,1]-err[:,0]),modes=' '.join(map(str,z))))
    save('refinement.csv',rows)
    for row in rows:
        if row['n']==257 and row['train']!='all':print(row)


if __name__=='__main__':
    warm_test()
    test_field()
    test_refinement()
