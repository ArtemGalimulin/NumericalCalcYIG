"""Сравнить назначения при симметричных и асимметричных формах провалов."""

import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from yig_measurements import field_index
from yig_rectangular_modes import RectTable
from yig_rectangular_rj import NAMES, TrackRJ, measurements, paired_tracks, split_rhat
from yig_spectrum_rj import SpectrumRJ


HERE = Path(__file__).resolve().parent
DATA = HERE / "rectangular_data"
GROUPS = ((0,1), (2,), (3,4), (5,), (6,), (7,), (8,))
FAMILIES = ((1,0), (1,0), (0,1), (3,0), (1,1), (4,0), (5,0), (3,1), (6,0))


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


def lorentz_measurements():
    """Вернуть лоренцевы центры на точках, воспроизводимых обоими способами."""
    fields, passes, runs = measurements()
    _, original = paired_tracks(*passes)
    refitted = [refit_pass(run, fields, first, offsets)
                for run, (first, offsets) in zip(runs, passes)]
    first, offsets = paired_tracks(*refitted)
    return fields, refitted, runs, first, np.where(np.isfinite(original), offsets, np.nan)


def branch_test():
    """Сравнить ветви на одинаковом наборе полей и записать веса семейств."""
    fields, passes, runs = measurements()
    original_first, original = paired_tracks(*passes)
    new_first, new = paired_tracks(*[refit_pass(run,fields,f,y) for run,(f,y) in zip(runs,passes)])
    common = np.isfinite(original) & np.isfinite(new)
    table = RectTable.load(DATA/'r193_48.npz')
    rows = []
    for name,f,y in (('original',original_first,original),
                     ('original_common',original_first,np.where(common,original,np.nan)),
                     ('lorentz_common',new_first,np.where(common,new,np.nan))):
        model = TrackRJ(table,fields,f,y)
        chain = model.draw(915,steps=50000)
        groups = model.families(model.probabilities(chain))
        print(name, np.median(model.P[chain.node]), chain.accepted.mean(),flush=True)
        for j,(branch,z) in enumerate(zip(NAMES,FAMILIES)):
            fit = common[:,j]
            delta = np.sqrt(np.mean((new[fit,j]-original[fit,j])**2))
            best = max(groups,key=lambda group:groups[group][j])
            rows.append((name,branch,np.isfinite(y[:,j]).sum(),delta,z,groups[z][j],
                         best,groups[best][j],groups[None][j]))
            print(rows[-1],flush=True)
    with (HERE/'lorentz_branch_comparison.csv').open('w',newline='',encoding='utf8') as file:
        writer = csv.writer(file)
        writer.writerow(['case','branch','fields','center_change_rmse_MHz','reference_family',
                         'reference_probability','best_family','best_probability','outside_probability'])
        writer.writerows(rows)


def spectrum_chain(job):
    """Прогнать одну цепь с нулевой дисперсионной частью."""
    record, seed, tau = job
    x,y = record['x'],record['y']
    model = SpectrumRJ(x[::2],y[::2],record['prediction'],record['catalog'][1:],
                       tau=tau,asymmetry_scale=0.)
    sweeps,warmup = (3500,300) if tau else (400,150)
    chain = model.draw(seed,sweeps=sweeps,warmup=warmup,full=(seed-55)%2==1)
    fit = model.predict(chain,x)
    winners = model.contributions(chain,record['points'],seed+100)
    centers = np.where(chain<0,np.nan,model.c[chain])
    return fit,winners,centers


def spectrum_test():
    """Сравнить на нечётных отсчётах, не меняя каталог и настройки цепи."""
    rows, assignments = [], []
    with ProcessPoolExecutor(4) as pool:
        for index in (0,1):
            for tau in (1.5,0.0):
                with np.load(DATA/f'spectrum_{index}_{tau}.npz') as raw:
                    record = dict(raw)
                seeds = range(55,55+len(record['fits']))
                fits,winners,centers = map(np.stack,zip(*pool.map(
                    spectrum_chain, [(record,seed,tau) for seed in seeds])))
                old_centers = np.where(record['samples']<0,np.nan,
                                       record['centers'][record['samples']])
                for name,pred,win,c in (('asymmetric',record['fits'],record['winners'],old_centers),
                                       ('lorentz',fits,winners,centers)):
                    n = np.isfinite(c[:,:,1:]).sum(axis=2)
                    both = np.isfinite(c[:,:,1:3]).all(axis=2)
                    pair = np.sort(c[:,:,1:3][both],axis=1)
                    shifts = np.median(pair,axis=0)-record['predicted'][1:3] if len(pair) else [np.nan,np.nan]
                    residual = pred.mean(0)[1::2]-record['y'][1::2]
                    b2 = (record['x'][1::2]>=34) & (record['x'][1::2]<=58)
                    rows.append((index+1,tau,name,np.sqrt(np.mean(residual**2)),
                                 np.sqrt(np.mean(residual[b2]**2)),n.mean(),split_rhat(n),
                                 np.ptp(np.isfinite(c[:,:,1:]).mean(1),axis=0).max(),
                                 both.mean(),*shifts))
                    print(rows[-1],flush=True)
                    for j,label in enumerate(FAMILIES[:8]):
                        ids = np.flatnonzero((abs(record['labels'])==label).all(axis=1))
                        probs = np.isin(win[:,:,j],ids).mean(axis=1)
                        assignments.append((index+1,tau,name,NAMES[j],label,
                                            probs.mean(),probs.min(),probs.max()))
    for suffix,header,body in (
        ('spectrum',['record','tau','profile','rmse_dB','B2_rmse_dB','mean_K','split_Rhat_K',
                     'max_chain_inclusion_gap','both_m1','B2_lower_shift_MHz','B2_upper_shift_MHz'],rows),
        ('spectrum_assignments',['record','tau','profile','branch','family','probability',
                                 'min_chain','max_chain'],assignments),
    ):
        with (HERE/f'lorentz_{suffix}_comparison.csv').open('w',newline='',encoding='utf8') as file:
            writer = csv.writer(file)
            writer.writerow(header)
            writer.writerows(body)


if __name__ == '__main__':
    import sys
    if len(sys.argv)==2 and sys.argv[1]=='branches':
        branch_test()
    elif len(sys.argv)==2 and sys.argv[1]=='spectrum':
        spectrum_test()
    else:
        raise SystemExit('Usage: python check_lorentz_profiles.py [branches|spectrum]')
