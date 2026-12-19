"""Какую долю ошибок даёт окрестность первой линии и помогает ли нечётная добавка."""
from diagnostics import ROOT, np
from joint_check import joint_data
from validate import spectrum
from scipy.optimize import least_squares

def anchor_controls():
    """Взять последний спектр каждой цепи. Не менять B₁, геометрию, наклон и остальные линии."""
    h,a,_,_=joint_data('block')
    with np.load(ROOT/'inputs/all.npz') as data:
        x,y,off=data['x'],data['y'],data['offsets']
    results=[]
    for i,field in enumerate(h):
        sl=slice(*off[i:i+2])
        f=x[sl]
        near=f<15
        for j,row in enumerate(a[:,-1,i]):
            prediction=spectrum(f,row)
            residual=y[sl]-prediction
            w,d=row[10:12]
            baseline=prediction+d/(1+(f/w)**2)
            def error(p):
                t=f/p[0]
                return baseline+(-p[1]+(p[2] if len(p)==3 else 0)*t)/(1+t*t)-y[sl]
            sym=least_squares(error,[w,d],bounds=([.6,0],[6,1]))
            asym=least_squares(error,[*sym.x,0],bounds=([.6,0,-.4],[6,1,.4]))
            assert sym.success and asym.success
            frac=np.sum(residual[near]**2)/np.sum(residual**2)
            results.append([field,j,frac,np.sqrt(np.mean(sym.fun**2)),np.sqrt(np.mean(asym.fun**2))])
    return np.array(results).reshape(len(h),4,5)

if __name__=='__main__':
    a=anchor_controls()
    for lo,hi in [(3350,4100),(4350,5000),(4450,4950)]:
        sample=a[(a[:,0,0]>=lo)&(a[:,0,0]<=hi),:,:]
        print(lo,hi,np.median(sample,axis=(0,1)))
