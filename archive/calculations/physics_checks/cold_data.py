"""Один холодный проход. Уточнить центры лоренцевых линий без маски второго прохода."""
from pathlib import Path
from tempfile import TemporaryDirectory
from shutil import copyfileobj
import numpy as np
from yig_measurements import COLD_TRAIN,ARCHIVE_PARTS,DATA_DIR,extract_rar,load_run
from yig_branch_posterior import extract_tracks,NAMES
from check_lorentz_profiles import refit_pass

def extract():
    """Взять S21 и собственную опорную запись только из 0,02 К."""
    with TemporaryDirectory() as d:
        path=Path(d)/'data.rar'
        with path.open('wb') as fp:
            for part in ARCHIVE_PARTS:
                with (DATA_DIR/part).open('rb') as f:copyfileobj(f,fp)
        extract_rar(path,d)
        run=load_run(Path(d)/COLD_TRAIN)
    h=np.r_[3350:4101:50,4350:5001:50]
    orig=extract_tracks(run,h)
    f,y=refit_pass(run,h,*orig)
    print(y.round(1),flush=True)
    np.savez('arrays/one_cold.npz',H=h,F=f,Y=y,rawfirst=orig[0],raw=orig[1],labels=NAMES)
if __name__=='__main__':extract()
