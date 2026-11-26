"""Voltage-space geometry. Only PCA fit/projection touches the unconstrained basis."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist


def fit_pca(x):
    samples = x.reshape(-1, x.shape[-1])
    center = samples.mean(axis=0)
    values, basis = np.linalg.eigh(np.cov(samples, rowvar=False))
    values, basis = np.maximum(values[::-1], 0), basis[:, ::-1]
    # A reproducible sign convention for plots and signed rotation within one fit.
    basis *= np.sign(basis[np.argmax(abs(basis), axis=0), np.arange(len(values))])
    return center, basis, values


def project(x, model, n):
    center, basis, _ = model
    return (x - center) @ basis[:, :n]


def at(t, x, q):
    """Interpolate within a native trace; never extrapolate endpoints."""
    q = np.atleast_1d(q)
    if q.min() < t[0] or q.max() > t[-1]:
        raise ValueError("Requested trajectory point outside sampled interval")
    i = np.searchsorted(t, q, side="right").clip(1,len(t)-1)
    w = ((q-t[i-1])/(t[i]-t[i-1]))[:,None]
    return (1-w)*x[i-1]+w*x[i]


def segment(t, x, a, b):
    ends = at(t, x, [a,b])
    return np.vstack((ends[0], x[(t>a)&(t<b)], ends[1]))


def measure(t, x, grid, first, stop, trial):
    rows = []
    for beat in range(first, stop):
        a,b = grid[beat:beat+2]
        points = segment(t, x, a, b)
        centered = points-points.mean(axis=0)
        radius = np.linalg.norm(centered, axis=1)
        length = np.linalg.norm(np.diff(points, axis=0),axis=1).sum()
        closure = np.linalg.norm(points[-1]-points[0])
        u,v = centered[:-1,:2], centered[1:,:2]
        delta = np.arctan2(u[:,0]*v[:,1]-u[:,1]*v[:,0], (u*v).sum(axis=1))
        total_angle = np.abs(delta).sum()
        rows.append(dict(trial=trial,beat=beat,start_s=a,duration_s=b-a,
                         mean_radius_uv=radius.mean(), rms_radius_uv=np.sqrt(np.mean(radius**2)),
                         path_uv=length, speed_uv_s=length/(b-a), closure_uv=closure,
                         closure_fraction=closure/length if length else np.nan,
                         angular_turns=delta.sum()/(2*np.pi),
                         direction_consistency=abs(delta.sum())/total_angle if total_angle else np.nan))
    return rows


def phase_cycles(t, x, grid, origin, end, period, bins):
    """Non-overlapping complete cycles. Each bin is the mean of its native samples."""
    starts = np.arange(origin, end-period+1e-9, period)
    coord = np.interp(t, grid, np.arange(len(grid)))
    indices = np.searchsorted(coord, starts[:,None]+period*np.linspace(0,1,bins+1))
    if (np.diff(indices,axis=1)==0).any():
        raise ValueError("Empty phase bin")
    sums = np.concatenate((np.zeros_like(x[:,:1]), np.cumsum(x,axis=1)),axis=1)
    return np.diff(sums[:,indices],axis=2)/np.diff(indices,axis=1)[None,:,:,None]


def organization(cycles, offsets=None):
    """Mean cross-trial dot product of centered profiles / mean within-cycle energy."""
    centered = cycles-cycles.mean(axis=2,keepdims=True)
    profile = centered.mean(axis=1)
    if offsets is not None:
        profile = np.stack([np.roll(p,s,axis=0) for p,s in zip(profile,offsets)])
    energy = np.mean(np.sum(centered**2,axis=-1))
    return np.mean([np.mean(np.sum(a*b,axis=-1)) for a,b in combinations(profile,2)])/energy


def fourier(x, rng):
    spectrum = np.fft.rfft(x,axis=1)
    angles = rng.uniform(0,2*np.pi,(*spectrum.shape[:2],1))
    angles[:,0] = 0
    if x.shape[1]%2 == 0:
        angles[:,-1] = 0
    return np.fft.irfft(spectrum*np.exp(1j*angles),n=x.shape[1],axis=1)


def recurrence(x, scores, t, grid, cfg, out):
    stride = cfg["recurrence_stride"]
    ix = np.flatnonzero((t>=grid[cfg["first_music_beat"]]) & (t<grid[-1]))[::stride]
    times = t[ix]
    archive = {"time_s":times}
    lags, aligned = [], []
    for name, data in (("EEG",x),("PC3",scores[:,:,:3]),("PC10",scores[:,:,:10])):
        mats = []
        for trial, trace in enumerate(data,1):
            sampled = trace[ix]
            mat = cdist(sampled,sampled)
            mats.append(mat.astype("float32"))
            for k in range(1,np.searchsorted(times-times[0],2.7)):
                lags.append((name,trial,times[k]-times[0],mat.diagonal(k).mean()))
            for period in (.5,1,2,4):
                for beat in range(cfg["first_music_beat"],len(grid)-1):
                    target = beat+period
                    if target+.125 > len(grid)-1:
                        continue
                    probes = np.interp([beat,target-.125,target,target+.125],np.arange(len(grid)),grid)
                    coords = at(t,trace,probes)
                    left,mid,right = np.linalg.norm(coords[1:]-coords[0],axis=1)
                    aligned.append((name,trial,beat,period,probes[2]-probes[0],mid,left,right,(left+right)/2-mid))
        archive[name] = np.stack(mats)
    np.savez_compressed(out/"recurrence.npz",**archive)
    lag = pd.DataFrame(lags,columns=["space","trial","lag_s","mean_distance_uv"])
    lag.to_csv(out/"lag_distances.csv",index=False)
    aligned = pd.DataFrame(aligned,columns=["space","trial","beat","period_beats","lag_s","distance_uv",
                                            "before_uv","after_uv","flank_mean_minus_target_uv"])
    aligned.to_csv(out/"midi_return_distances.csv",index=False)
    return archive, lag, aligned
