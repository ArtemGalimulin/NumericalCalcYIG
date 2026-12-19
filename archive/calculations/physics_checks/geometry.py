"""Дискретные сценарии размеров подложки после обрезки."""
from prism import GEO
from refined import reduce_grid

SHAPES={f'g{i}_{j}':(i/10,j/10,.5) for i in (34,38,42,46,50,54)
        for j in range(28,min(i,46)+1,2)}
GEO.update(SHAPES)

if __name__=='__main__':
    reduce_grid(193,40,r=140,names=tuple(SHAPES))
