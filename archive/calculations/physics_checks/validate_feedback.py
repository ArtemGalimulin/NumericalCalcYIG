"""Проверки разделения данных и результатов. Все частоты в МГц."""
import numpy as np
from feedback_figures import read_csv,subset,point_error,save
from response_test import H,SCAN,Y,HOT,rms

def heating(z,name):
    """Отделить изменение интервала от абсолютного значения интервала."""
    numbers=[]
    for h in np.unique(z['H']):
        a=np.sort(z[(z['H']==h)&np.isin(z['T'],[.0205,10])],order='T')
        if len(a)==2:
            numbers.append((np.diff(a['gap']).item(),np.diff(a['obshi']-a['obslo']).item()))
    x,y=np.array(numbers).T
    assert len(x)==16
    return dict(model=name,count=len(x),same_sign=int(sum(x*y>0)),rmse=rms(x-y),zero_change=rms(y))

def validate():
    """Проверить поля и температуры, агрегировать проверку с наклоном."""
    assert len(SCAN)==29*30
    z=read_csv('strain_points')
    for num in (0,2,3):
        data=subset(z,num)
        assert len(data)==len(set(zip(data['T'],data['H'])))==127
        assert np.all((data['train']=='left')==(data['H']>3600))
        assert np.max(abs(data['hi']-data['lo']-data['gap']))<1e-8
        assert max(data['interp_error'])<.05
        for row in data:
            i=list(H).index(row['H'])
            obs=Y[i,:2] if row['T']<1 else HOT[int(row['T'])-2,i]
            np.testing.assert_allclose(obs,[row['obslo'],row['obshi']],atol=1.e-10)
    controls=[heating(subset(z,n),f'heldout_{n}') for n in (0,2,3)]
    controls.append(heating(z[(z['train']=='all')&(z['side']==193)&(z['case']=='uniform')&(z['num']==2)],'calibration_all'))
    rows=[]
    for angle in [0.,-.5]:
        z=read_csv(f'relaxed_{angle}')
        for model in ['plain','rotated']:
            data=z[z['model']==model]
            controls.append(heating(data,f'{model}_{angle}'))
            assert len(data)==len(set(zip(data['T'],data['H'])))==127
            assert np.all((data['train']=='left')==(data['H']>3600))
            for t in [.0205,10,0]:
                v=data[data['T']==t] if t else data[(data['T']>=2)&(data['T']<=9)]
                pair,gap,mid=point_error(v)
                rows.append(dict(angle=angle,model=model,T=t if t else '2-9',count=len(v),
                             pair=pair,gap=gap,mid=mid))
    save('relaxed_summary.csv',rows)
    save('heating_control.csv',controls)
    ac=read_csv('ac_accuracy')
    assert np.max(ac['iter_error'])<.01 and np.max(ac['depth_error'])<.001
    tilt=read_csv('strain_tilt')
    assert np.allclose(tilt['obs'][(tilt['H']==3500)&(tilt['T']<1)],Y[3,1]-Y[3,0])
    print('Проверены разделение полей, число пар, отстройки и численные допуски.')

if __name__=='__main__':validate()
