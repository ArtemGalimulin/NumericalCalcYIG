"""Вклад дальней грани ГГГ. Интерполяция по эффективной глубине отражения."""
import numpy as np
from ggg_feedback import mirror
from photo_modes import basis
from response_test import GEO,ROOT,read

def build(side,deg,r):
    """Проекции для второго и третьего изображений, узлы в переменной 1/√μ."""
    d=read(side)
    bas=basis(side,deg,r)
    nodes=np.linspace(.52,1.12,7)
    layers=[]
    for i in [1,2]:
        interpolated=[]
        for t in nodes:
            y=mirror(bas,side,.02548+2*i*GEO[2]/t)[1]
            interpolated.append(y)
            print(side,i,t,flush=True)
        layers.append(interpolated)
    C=np.linalg.solve(np.vander(nodes-.8,7,increasing=True),np.array(layers).swapaxes(0,1).reshape(7,-1))
    C=C.reshape(7,2,*d['energy'].shape)
    estimate=np.einsum('i,ijkm->jkm',.2**np.arange(7),C)
    assert np.max(abs(estimate-d['mirrors'][1:3,1]))<2e-9
    np.savez_compressed(ROOT/'arrays'/f'ac_layers_{side}.npz',coef=C)
if __name__=='__main__':
    build(81,18,22)
    build(129,28,36)
