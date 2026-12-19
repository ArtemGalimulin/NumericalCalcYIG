"""Проверка толщины по B1 и формы прямо по четырём вершинам с рис. 3a."""
import numpy as np
from photo_edges import CORNERS, ellipse, rect
from photo_modes import basis, project_field, test, geometries, prism, ROOT, save

def vertices(key):
    """Перейти из пикселей в плоскость с центром на оси диска, в мм."""
    pts=np.loadtxt(ROOT/'arrays'/f'rim_{key}.csv',delimiter=',',skiprows=1)
    c,T,_=ellipse(pts)
    v=(CORNERS[key]-c)@T.T
    phi=np.radians(rect(v)[4])
    return v@np.array([[np.cos(phi),-np.sin(phi)],[np.sin(phi),np.cos(phi)]])

def polygon(x,y,d,edges):
    """Нормальная компонента поля через телесные углы двух треугольников каждой грани."""
    def angle(z):
        vec=[np.stack(np.broadcast_arrays(a-x,b-y,z),axis=-1) for a,b in edges]
        a,b,c,e=[v/np.linalg.norm(v,axis=-1,keepdims=True) for v in vec]
        def dot(v,w):
            return np.sum(v*w,axis=-1)
        def triangle(l,m,n):
            return 2*np.arctan2(dot(l,np.cross(m,n)),1+dot(l,m)+dot(l,n)+dot(m,n))
        return triangle(a,b,c)+triangle(a,c,e)
    return (angle(.01274)-angle(.01274+d))/(4*np.pi)

def refine():
    """Выбрать D на обучающем блоке только по B1(T). Сравнить разные контуры."""
    bas=basis(193,40,48)
    results=[];predictions=[]
    x,y=bas[:2]
    for key,geo,dx,dy in geometries():
        if key not in ('mount','first','center') or geo[2]!=.5:continue
        a,b=geo[:2]
        check=np.array([[-a,-b],[a,-b],[a,b],[-a,b]])/2-[dx,dy]
        np.testing.assert_allclose(polygon(x,y,.5,check),prism(x+dx,y+dy,.01274,geo)[2],atol=1.e-10,rtol=0.)
        for raw in ([False,True] if key=='mount' else [False]):
            name='polygon' if raw else key
            for i in (range(54,65) if key=='first' else range(39,52)):
                d=i/100
                op=None
                if raw:
                    # Для средней размагничивающей поправки в законе Бриллюэна оставляем близкий прямоугольник.
                    v=vertices('3a')
                    c=polygon(0.,0.,d,v)
                    op=project_field(bas,polygon(x,y,d,v)/c-1,c)
                rows,pts=test(bas,name,(a,b,d),dx,dy,'scan',op)
                results.extend(rows);predictions.extend(pts)
                print(name,d,rows[-1]['Ttrain'],rows[-1]['gap3500'],flush=True)
            save('photo_scan.csv',results)
    winners=[]
    for name in ['mount','center','first','polygon']:
        for tr in ['low','high','all']:
            winner=min((r for r in results if r['case']==name and r['train']==tr),key=lambda r:r['Ttrain'])
            winners.append(winner)
    save('photo_thermal_selection.csv',winners)
    save('photo_thermal_fields.csv',[p for p in predictions if any(
         p['case']==r['case'] and p['D']==r['D'] and (p['train']==r['train'] or
         (p['train']=='T' and r['train']=='all')) for r in winners)])

if __name__=='__main__':
    refine()

