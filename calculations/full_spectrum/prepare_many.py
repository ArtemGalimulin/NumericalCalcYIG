"""Спектры для совместной задачи. Прежние списки центров не читаем."""
from yig_disk_solver import DEFAULT_ALPHA
from prepare import *
FIELDS_ALL=np.r_[3350:4150:50,4350:5050:50]
def many():
    """Вычислить отстройки сразу на всех полях при одних параметрах образца."""
    with TemporaryDirectory() as d:
        path=Path(d)/'data.rar'
        with path.open('wb') as fp:
            for part in ARCHIVE_PARTS:
                with (DATA_DIR/part).open('rb') as f:copyfileobj(f,fp)
        extract_rar(path,d)
        run=load_run(Path(d)/COLD_TRAIN)
        xx,yy,first=zip(*(spectrum(run,h) for h in FIELDS_ALL))
    print(list(map(len,xx)),first,flush=True)
    offsets=np.cumsum([0]+list(map(len,xx))).astype('int32')
    scales=np.random.default_rng(572).uniform(5800,8200,4096)
    points=[]; freqs=[]
    for k in range(32):
        with np.load(ROOT.parent/'inversion'/f'arrays/geos_321_861_{k}.npz') as data:
            if float(data['alpha']) != DEFAULT_ALPHA:
                raise ValueError('Пересчитайте входные частоты с текущим α.')
            points.extend(data['q'])
            for a in data['f']:
                p=scales[len(freqs)]
                v=np.array(first)/p
                assert a[0,0]<v.min() and v.max()<a[-1,0]
                freqs.append(p*CubicSpline(np.log(a[:,0]),a[:,1:]-a[:,:1])(np.log(v)))
    pred=np.stack(freqs,axis=1)
    print("Порядок до сортировки",pred.min(),np.diff(pred,axis=2).min(), (np.diff(pred,axis=2)<0).sum(),flush=True)
    pred.sort(axis=2)
    assert pred.min()>5
    np.testing.assert_allclose(pred[3],np.load(DATA/'A3500.npz')['pred'])
    np.savez_compressed(DATA/'all.npz',alpha=DEFAULT_ALPHA,x=np.concatenate(xx),y=np.concatenate(yy),fields=FIELDS_ALL,
                        offsets=offsets,first=first,pred=pred,q=np.column_stack([points,scales]))
if __name__=='__main__':many()
