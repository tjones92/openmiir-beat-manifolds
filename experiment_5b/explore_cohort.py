"""EXPLORATORY cohort audit: do the v1 participants (P01-P07, stimuli v1) and the v2 participants (P09-P14) have
the same stimulus timing relative to the audio-onset event 1000?

Found while setting this up: for S01, S02, S11, S12 and S22 the v1 CUE files (audio/cues.v1, played in condition 2)
click at the v1 metadata tempo (S22 176 bpm), but the full.v1 files in the repository carry the v2 clicks (S22
166 bpm). The v1 metadata (cue length, total length) matches the v1 cues. If the v1 participants heard full stimuli
with the v1 cues, the music started at a different time than the hand grid (made on the v2 audio) assumes:
v1 cue_s - v2 cue_s = +18, +36, +16, +31, -136 ms for S01, S02, S11, S12, S22; 0 for the other seven.

Signal: 5A cleaning (0.5-30 Hz FIR, the participant's ocular ICA), average reference, then 20 Hz low-pass; the mean
of a fronto-central cluster (auditory N1/P2 maximum). Per participant and trial, cond 1 (perception) and cond 2
(cue clicks, then imagination), from 1000 - 0.5 s to the end of the stimulus + 0.5 s.

Measures
  first click   ERP to the first cue click (preceded by silence; same click time in every file): N1 (70-200 ms)
                and P2 (150-320 ms) latency of the participant average; per-trial lag by cross-correlation with the
                leave-one-out participant average (-100..400 ms, lag +-60 ms), robust SD of the lags.
  music lag     per participant and stimulus, the lag (+-300 ms) that best aligns the participant's cond-1 average
                over the music section (first music beat - 0.2 s to boundary beat) with the template = mean of the
                v2 participants (leave-one-out for v2 participants). Positive = this participant's response later.
  cue lag       the same for cond 2 over the cue section (first click to cue end + 0.4 s), where v1 participants
                certainly heard cues.v1: positive control that the lag is measurable.

  ..\\.venv\\Scripts\\python.exe explore_cohort.py --extract P04      (one participant, ~1-2 min)
  ..\\.venv\\Scripts\\python.exe explore_cohort.py --analyze
"""
import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd

from extract import Recording
from phase1_extract import grid
from stimuli import HERE, load_config, metadata

OUT = HERE / "exploratory" / "cohort"
OPENMIIR_EEG = (HERE / "../../OpenMiir/sstober-openmiir-daf0bbf/eeg/mne").resolve()
CLUSTER = ["Fz", "FC1", "FCz", "FC2", "Cz", "C1", "C2", "F1", "F2"]
V1 = ["P01", "P04", "P05", "P06", "P07"]
V2 = ["P09", "P11", "P12", "P13", "P14"]
FS_OUT = 256.0
SURFACE, INK, INK2, GRIDC = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def cue_offsets_ms():
    cfg = load_config()
    m1 = metadata(cfg)
    cfg["stimulus_version"] = "v2"
    m2 = metadata(cfg)
    return {sid: 1000 * (m1[sid]["cue_s"] - m2[sid]["cue_s"]) for sid in m1}, m1, m2


def recording(subj):
    cfg = load_config()
    if subj == "P01":
        return Recording(cfg)
    rep = json.loads((HERE / "exploratory" / "states" / f"{subj}_extract.json").read_text())
    cfg.update(subject=subj, raw=str(OPENMIIR_EEG / f"{subj}-raw.fif"),
               ica=str(HERE / "exploratory" / "ica" / f"{subj}-ocular-ica.fif"), ica_exclude=rep["ica"]["exclude"])
    return Recording(cfg)


def extract(subj):
    t0 = time.time()
    rec = recording(subj)
    cfg, fs, raw = rec.cfg, rec.fs, rec.raw
    pad = round(cfg["padding_s"] * fs)
    pre = round(0.5 * fs)
    chans = [c for c in CLUSTER if c in rec.channels]
    store, info = {}, {}
    _, m1, m2 = cue_offsets_ms()
    for sid in cfg["phase1"]["stimuli"]:
        g = grid(sid)
        for cond in (1, 2):
            dur = g[-1] + 0.5 if cond == 1 else max(m1[sid]["cue_s"], m2[sid]["cue_s"]) + 1.5
            n = pre + round(dur * fs)
            table = rec.trials(sid, cond)
            rows = []
            for _, tr in table.iterrows():
                a = int(tr.anchor_sample) - pre
                if a - pad < raw.first_samp or a + n - 1 + pad > raw.last_samp:
                    continue
                seg = raw.copy().crop((a - pad - raw.first_samp) / fs, (a + n - 1 + pad - raw.first_samp) / fs)
                seg.pick(rec.channels).load_data(verbose=False)
                seg.filter(*cfg["filter_hz"], picks="eeg", verbose=False)
                rec.ica.apply(seg, exclude=cfg["ica_exclude"], verbose=False)
                seg.set_eeg_reference("average", verbose=False)
                seg.filter(None, 20.0, picks="eeg", verbose=False)
                x = seg.get_data(picks=chans, start=pad, stop=pad + n, reject_by_annotation="NaN").mean(0) * 1e6
                if not np.isfinite(x).all():
                    continue
                rows.append(x[:: int(fs // FS_OUT)].astype("float32"))
            if rows:
                store[f"S{sid:02d}_c{cond}"] = np.stack(rows)
                info[f"S{sid:02d}_c{cond}"] = len(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{subj}.npz", fs=FS_OUT, pre_s=0.5, channels=np.array(chans), **store)
    print(f"{subj}: {sum(info.values())} trials, cluster {chans} ({time.time() - t0:.0f} s)", flush=True)


# --------------------------------------------------------------------------- analysis
def best_lag(x, y, fs, max_ms):
    """Lag (ms) maximizing corr(x shifted, y); positive = x later than y."""
    L = int(round(max_ms / 1000 * fs))
    n = min(len(x), len(y)) - 2 * L
    yy = y[L:L + n]
    best, arg = -2, 0
    for k in range(-L, L + 1):
        xx = x[L + k:L + k + n]
        r = np.corrcoef(xx, yy)[0, 1]
        if r > best:
            best, arg = r, k
    return 1000 * arg / fs, best


def analyze():
    offs, m1, m2 = cue_offsets_ms()
    D = {s: np.load(OUT / f"{s}.npz") for s in V1 + V2 if (OUT / f"{s}.npz").exists()}
    subs = list(D)
    fs, pre = float(D[subs[0]]["fs"]), float(D[subs[0]]["pre_s"])
    i0 = int(pre * fs)
    stim_ids = load_config()["phase1"]["stimuli"]
    # first click ERPs
    erp_rows, erps = [], {}
    tt = (np.arange(int(0.6 * fs)) - int(0.1 * fs)) / fs
    for s in subs:
        tr = np.concatenate([D[s][f"S{sid:02d}_c{c}"][:, i0 - int(0.1 * fs): i0 + int(0.5 * fs)]
                             for sid in stim_ids for c in (1, 2) if f"S{sid:02d}_c{c}" in D[s].files])
        tr = tr - tr[:, : int(0.1 * fs)].mean(1, keepdims=True)
        avg = tr.mean(0)
        erps[s] = avg
        win = lambda lo, hi: (tt >= lo) & (tt <= hi)
        n1 = tt[win(.07, .2)][np.argmin(avg[win(.07, .2)])]
        p2 = tt[win(.15, .32)][np.argmax(avg[win(.15, .32)])]
        lags = []
        for k in range(len(tr)):
            loo = (avg * len(tr) - tr[k]) / (len(tr) - 1)
            lags.append(best_lag(tr[k], loo, fs, 60)[0])
        lags = np.array(lags)
        mad = 1.4826 * np.median(np.abs(lags - np.median(lags)))
        erp_rows.append(dict(subject=s, cohort="v1" if s in V1 else "v2", trials=len(tr), n1_ms=1000 * n1,
                             n1_uv=float(avg[np.argmin(np.abs(tt - n1))]), p2_ms=1000 * p2,
                             p2_uv=float(avg[np.argmin(np.abs(tt - p2))]),
                             trial_lag_median_ms=float(np.median(lags)), trial_lag_robust_sd_ms=float(mad)))
    erp_df = pd.DataFrame(erp_rows)
    # music-section and cue-section lags against the v2 template
    lag_rows = []
    for sid in stim_ids:
        g = grid(sid)
        a = i0 + int((g[0] - 0.2) * fs)          # first music beat - 0.2 s (g[0] is the first music beat)
        b = i0 + int(g[-1] * fs)
        cue_end = i0 + int((max(m1[sid]["cue_s"], m2[sid]["cue_s"]) + 0.4) * fs)
        for cond, (lo, hi) in ((1, (a, b)), (2, (i0, cue_end))):
            key = f"S{sid:02d}_c{cond}"
            avgs = {s: D[s][key].mean(0)[lo - int(0.3 * fs): hi + int(0.3 * fs)] for s in subs if key in D[s].files}
            for s in avgs:
                tmpl = np.mean([avgs[o] for o in V2 if o in avgs and o != s], axis=0)
                lag, r = best_lag(avgs[s], tmpl, fs, 300)
                lag_rows.append(dict(subject=s, cohort="v1" if s in V1 else "v2", stimulus=sid, cond=cond,
                                     predicted_v1_ms=offs[sid] if s in V1 else 0.0, lag_ms=lag, r=r))
    lag_df = pd.DataFrame(lag_rows)
    erp_df.to_csv(OUT / "first_click_erp.csv", index=False)
    lag_df.to_csv(OUT / "lags.csv", index=False)
    pd.set_option("display.width", 220)
    print(erp_df.round(2).to_string(index=False))
    print(erp_df.groupby("cohort")[["n1_ms", "p2_ms", "n1_uv", "p2_uv", "trial_lag_robust_sd_ms"]].median().round(1))
    piv = lag_df.pivot_table(index=["cond", "stimulus"], columns="subject", values="lag_ms")
    print(piv.round(0).to_string())
    summ = (lag_df.assign(affected=lambda d: d.stimulus.isin([1, 2, 11, 12, 22]))
            .groupby(["cond", "cohort", "stimulus"]).agg(median_lag=("lag_ms", "median"), median_r=("r", "median"),
                                                       predicted=("predicted_v1_ms", "first")).round(1))
    print(summ.to_string())
    figure(erp_df, erps, tt, lag_df, offs)


def figure(erp_df, erps, tt, lag_df, offs):
    plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRIDC,
                         "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False})
    fig, ax = plt.subplots(1, 3, figsize=(15, 4), gridspec_kw=dict(width_ratios=[1, 1.3, 1.3]))
    for s, y in erps.items():
        ax[0].plot(1000 * tt, y, color="#eb6834" if s in V1 else "#2a78d6", lw=1.2, alpha=0.8)
    ax[0].axvline(0, color=INK2, lw=1)
    ax[0].set_xlabel("ms after first cue click (event 1000)")
    ax[0].set_ylabel("µV, fronto-central cluster, avg ref")
    ax[0].set_title("First-click ERP: v1 orange, v2 blue", loc="left", fontweight="bold")
    stims = sorted(lag_df.stimulus.unique())
    for k, cond in enumerate((1, 2)):
        a = ax[1 + k]
        d = lag_df[lag_df.cond == cond]
        for j, sid in enumerate(stims):
            for coh, c, dx in (("v1", "#eb6834", -0.15), ("v2", "#2a78d6", 0.15)):
                v = d[(d.stimulus == sid) & (d.cohort == coh)].lag_ms
                a.scatter(np.full(len(v), j + dx), v, color=c, s=14, alpha=0.8)
            a.scatter(j - 0.15, offs[sid], marker="_", s=300, color=INK, zorder=3)
        a.axhline(0, color=GRIDC, lw=1)
        a.set_xticks(range(len(stims)), [f"S{s:02d}" for s in stims], fontsize=7.5)
        a.set_ylabel("lag vs v2 template (ms; + = later)")
        a.set_title(("Perception, music section" if cond == 1 else "Cued imagination, cue section")
                    + "\nblack bar: v1 lag predicted if v1 heard the v1 cues", loc="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "cohort_audit.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extract")
    ap.add_argument("--analyze", action="store_true")
    a = ap.parse_args()
    if a.extract:
        extract(a.extract)
    if a.analyze:
        analyze()
