"""Один проход при 20,5 мК. Центры линий определяются без модели диска."""
import numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory
from shutil import copyfileobj
from scipy.optimize import least_squares
from yig_measurements import COLD_TRAIN,ARCHIVE_PARTS,DATA_DIR,extract_rar,load_run,dips,field_index
from yig_doublets import check_spectrum
ROOT=Path(__file__).resolve().parent
NAMES=("B2−","B2+","B3","B4−","B4+","B5","B6","B7","B8")
GROUPS=((0,1),(2,),(3,4),(5,),(6,),(7,),(8,))

def local_groups(run, row):
    """Найти пять групп по одному спектру вне полосы неподвижного фона."""
    f, y = run["frequency"][row], run["normalized"][row]
    peaks = dips(f, y, .015, 1., .6)
    lo_first, hi_first = (1400, 3450) if run["field"][row] <= 4100 else (3880, 5550)
    strong = peaks[(peaks[:, 0] > lo_first) & (peaks[:, 0] < hi_first)]
    if not len(strong):
        return None
    first = strong[strong[:, 1].argmax(), 0]
    neighbors = [first]
    for lo, hi in ((32., 60.), (77., 99.), (108., 137.), (139., 166.)):
        opts = peaks[(peaks[:, 0] >= first + lo) & (peaks[:, 0] < first + hi)]
        neighbors.append(opts[opts[:, 1].argmax(), 0] if len(opts) else np.nan)
    single = dict(frequency=[f], normalized=[y], s21=[run["s21"][row]],
                  peaks=np.array(neighbors)[None, :, None], crossing=[False])
    return check_spectrum(single, 0)

def extract_tracks(run, fields, checks=None):
    """Извлечь линии независимо на каждом поле, без расчётных частот диска."""
    first = np.full(len(fields), np.nan)
    offsets = np.full((len(fields), len(NAMES)), np.nan)
    for i, field in enumerate(fields):
        row = field_index(run, field)
        groups = local_groups(run, row) if checks is None else checks.get(field)
        if not groups or groups[0] is None:
            continue
        fit = groups[0].one
        first[i] = fit.center + fit.poles[0].item()
        peaks = dips(run["frequency"][row], run["normalized"][row], .015, 1.3, .5)
        peaks[:, 0] -= first[i]
        # Окна заданы по прослеженным в эксперименте группам.
        windows = [(2, 77, 99), (5, 139, 166), (6, 169, 183),
                   (7, 183, 199), (8, 200, 219)]
        for group, start in ((1, 0), (3, 3)):
            if groups[group] and groups[group].frequencies is not None:
                offsets[i, start:start+2] = np.asarray(groups[group].frequencies) - first[i]
            elif group == 3 and field >= 3450:
                # После смены глубин доминирует верхняя компонента B4.
                windows.append((4, 119, 137))
        for column, lo, hi in windows:
            candidates = peaks[(peaks[:, 0] >= lo) & (peaks[:, 0] < hi)]
            if len(candidates):
                offsets[i, column] = candidates[candidates[:, 1].argmax(), 0]
    return first, offsets

def fit_local(frequency, transfer, centers):
    """Уточнить центры при заданном числе линий, разрешив линейный фон."""
    low, high = min(centers)-7, max(centers)+7
    mask = (frequency >= low) & (frequency <= high)
    center = np.mean(centers)
    x, y = frequency[mask]-center, transfer[mask]
    centers = centers-center
    count = len(centers)
    halfway = (centers[:-1]+centers[1:])/2
    bounds = (
        np.r_[[-np.inf,-np.inf], np.maximum(centers-3, np.r_[-np.inf,halfway]),
              np.full(count,.35), np.zeros(count)],
        np.r_[[np.inf,np.inf], np.minimum(centers+3, np.r_[halfway,np.inf]),
              np.full(count,8.), np.full(count,np.inf)],
    )
    def residual(parameters):
        """Разность передачи для суммы лоренцевых провалов и измерения."""
        intercept, slope = parameters[:2]
        c,w,depth = parameters[2:].reshape(3,count)
        lines = depth/(1+((x[:,None]-c)/w)**2)
        return intercept+slope*x-lines.sum(axis=1)-y
    start = np.r_[np.median(y),0,centers,np.full(count,2.),
                  np.maximum(np.median(y)-np.interp(centers,x,y),.01)]
    fit = least_squares(residual,start,bounds=bounds,max_nfev=300)
    return fit.x[2:2+count]+center if fit.success else np.full(count,np.nan)

def refit_pass(run, fields, first, offsets):
    """Переоценить центры, сохранив набор линий исходного выделения."""
    new_first, new_offsets = np.full_like(first,np.nan), np.full_like(offsets,np.nan)
    for i, field in enumerate(fields):
        row = field_index(run,field)
        freq, transfer = run['frequency'][row],run['normalized'][row]
        new_first[i] = fit_local(freq,transfer,first[i:i+1]).item()
        for group in GROUPS:
            ids = [j for j in group if np.isfinite(offsets[i,j])]
            if ids:
                centers = first[i]+offsets[i,ids]
                new_offsets[i,ids] = fit_local(freq,transfer,centers)-new_first[i]
    return new_first,new_offsets

def tracks(f,y,threshold,H,Y):
    """Искать по расстоянию от B5. Удалять одиночные точки и неустойчивые центры."""
    a=np.full((len(H),3),np.nan)
    for i,(x,s,b) in enumerate(zip(f,y,Y[:,5])):
        peaks=dips(x,s,threshold,2.,.65)
        for j,(lo,hi) in enumerate([(25,35),(35,49),(55,68)]):
            opts=peaks[(peaks[:,0]>=b+lo)&(peaks[:,0]<b+hi)]
            if not len(opts):continue
            center=opts[opts[:,1].argmax(),0]
            w=fit_local(x,s,np.array([center]))[0]
            if abs(w-center)<2.9 and lo<=w-b<hi:a[i,j]=w
    diff=np.abs(a[:,None,:]-a[None,:,:])
    near=(abs(H[:,None]-H)==50)[:,:,None]
    return np.where(np.any(near&(diff<=3),axis=1),a,np.nan)

def extract():
    """Взять S21 и собственную опорную запись только из 0,02 К."""
    with TemporaryDirectory() as d:
        path=Path(d)/'data.rar'
        with path.open('wb') as fp:
            for part in ARCHIVE_PARTS:
                with (DATA_DIR/part).open('rb') as f:copyfileobj(f,fp)
        extract_rar(path,d)
        run=load_run(Path(d)/COLD_TRAIN)
    return run

if __name__=='__main__':
    run=extract()
    h=np.r_[3350:4101:50,4350:5001:50]
    orig=extract_tracks(run,h)
    f,y=refit_pass(run,h,*orig)
    rows=[field_index(run,v) for v in h]
    dest=ROOT/'arrays'
    dest.mkdir(exist_ok=True)
    np.savez(dest/'one_cold.npz',H=h,F=f,Y=y,rawfirst=orig[0],raw=orig[1],labels=NAMES)
    np.savez(dest/'weak_spectra.npz',f=run['frequency'][rows]-f[:,None],y=run['normalized'][rows])
