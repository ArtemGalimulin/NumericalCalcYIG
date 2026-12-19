"""Частоты первой линии и отстройки. Все частоты в МГц."""
from measurements import ROOT,tracks as find_tracks,np
import csv
with np.load(ROOT/'arrays/one_cold.npz') as data:
    H,F,Y,labels=(data[key] for key in ('H','F','Y','labels'))

def save(name,rows):
    """Сохранить таблицу со столбцами из первого словаря."""
    with (ROOT/"tables"/name).open('w',encoding='utf-8',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def tracks(f,y,threshold):
    """Извлечь три слабые ветви относительно B5."""
    return find_tracks(f,y,threshold,H,Y)
