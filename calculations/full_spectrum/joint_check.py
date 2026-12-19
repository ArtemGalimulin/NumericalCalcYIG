"""Проверки общего расчёта по полям и таблица разброса между цепями."""
from diagnostics import ROOT, np, rhat
from validate import spectrum

def joint_data(name='states'):
    """Вернуть поля, состояния четырёх цепей, значения P и построчные RMSE."""
    with np.load(ROOT/'joint'/f'{name}.npz') as res, np.load(ROOT/'inputs/all.npz') as data:
        if float(data['alpha']) != float(res['alpha']):
            raise ValueError('У каталога и цепи разные коэффициенты Гильберта.')
        a=res['samples']
        h=res['fields']
        ix=a[:,:,0,0].astype(int)
        assert np.all(a[:,:,:,0]==ix[:,:,None])
        return h,a,data['q'][ix,-1],np.sqrt(a[:,:,:,4]/np.diff(data['offsets']))

def verify(name='states'):
    """Проверить неповторяющиеся номера и восстановить спектры на всех полях."""
    h,a,p,e=joint_data(name)
    z=a[:,:,:,8::4]
    assert np.all(z[:,:,:,0]==0) and np.all((z>0).sum(axis=-1)==a[:,:,:,1])
    assert not np.any(np.diff(np.sort(z,axis=-1),axis=-1)==0)
    with np.load(ROOT/'inputs/all.npz') as data:
        x,y,off,pred=[data[key] for key in ('x','y','offsets','pred')]
        for i in range(len(h)):
            u=slice(off[i],off[i+1])
            rows=a[:,:,i,:].reshape(-1,a.shape[-1])
            t,j=np.where(rows[:,8::4]>0)
            assert np.all(pred[i,rows[t,0].astype(int),rows[t,8+j*4].astype(int)-1]<=230)
            for row in rows[::87]:
                assert abs(np.sum((spectrum(x[u],row)-y[u])**2)-row[4])<1e-8
    print('Проверено полей',len(h))
    print('Различных узлов в цепях', [np.unique(v).size for v in p])
    print('P по цепям',p.mean(1),'Rhat',rhat(p))
    print('Номера узлов',a[:,-1,0,0], 'переходы',a[:,-1,0,7])
    for i,field in enumerate(h):
        k=a[:,:,i,1]
        print(field, k.mean(1).round(2), round(rhat(k),3), (e[:,:,i].mean(1)*1000).round(1))
if __name__=='__main__':
    verify()
    verify('block')
