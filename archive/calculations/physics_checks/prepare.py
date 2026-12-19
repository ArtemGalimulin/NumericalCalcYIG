"""Центры на общей маске и независимая проверка по другим температурам."""
from pathlib import Path
import numpy as np
from check_lorentz_profiles import lorentz_measurements, fit_local
from yig_measurements import load_survey, field_index

ROOT = Path(__file__).parent

def extract():
    """Переоценить центры и получить повторы по исходным спектрам."""
    H, passes, runs, first, y = lorentz_measurements()
    np.savez(ROOT/"arrays"/'data.npz', H=H, first=first, y=y, repeat=np.array([p[1] for p in passes]),
             f_repeat=np.array([p[0] for p in passes]),current=np.array([r['current'] for r in runs]))
    survey=load_survey()
    temps,centers,all_offsets,names=[],[],[],[]
    for name,r in survey.items():
        temps.append(np.median(r['temperature']))
        names.append(name)
        rows=[field_index(r,h) for h in H]
        freq=r['peaks'][rows,:,0]
        all_offsets.append(freq[:,1:]-freq[:,:1])
        centers.append([fit_local(r['frequency'][row],r['normalized'][row],c[:1])[0]
                        if np.isfinite(c[0]) else np.nan for row,c in zip(rows,freq)])
    np.savez(ROOT/"arrays"/'warm.npz',temp=temps,first=centers,offsets=all_offsets,names=names)
if __name__=='__main__':
    extract()
