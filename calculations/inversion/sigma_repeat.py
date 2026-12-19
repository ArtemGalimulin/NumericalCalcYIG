"""Повторяемость отстроек по двум холодным записям с независимым выделением линий."""
import numpy as np
from measurements import (ARCHIVE_PARTS,DATA_DIR,TemporaryDirectory,Path,copyfileobj,
    extract_rar,load_run,extract_tracks,refit_pass,tracks,field_index,NAMES)
from yig_measurements import COLD_TEST,COLD_TRAIN
from inputs import H,save

def process(run):
    """Воспроизвести правило отбора основной инверсии в одном проходе."""
    f,y=refit_pass(run,H,*extract_tracks(run,H))
    rows=[field_index(run,v) for v in H]
    weak=tracks(run['frequency'][rows]-f[:,None],run['normalized'][rows],.015,H,y)
    return np.c_[f,y[:,:6],weak]

if __name__=='__main__':
    with TemporaryDirectory() as d:
        path=Path(d)/'data.rar'
        with path.open('wb') as fp:
            for part in ARCHIVE_PARTS:
                with (DATA_DIR/part).open('rb') as f:copyfileobj(f,fp)
        extract_rar(path,d)
        a,b=[process(load_run(Path(d)/name)) for name in (COLD_TRAIN,COLD_TEST)]
    from geom_invert import obs,F
    np.testing.assert_allclose(a,np.c_[F,obs],atol=1e-5)
    rows=[]
    for j,key in enumerate(('B1',*NAMES)):
        diff=b[:,j]-a[:,j]
        x=diff[np.isfinite(diff)]
        print(key,len(x),np.round(x,3),flush=True)
        for h,u,v in zip(H,a[:,j],b[:,j]):
            if np.isfinite(u+v):rows.append(dict(line=key,H=h,first=u,second=v,diff=v-u))
    save('sigma_repeat.csv',rows)
