"""Experiment 5B Phase 0: beat grids for all OpenMIIR stimuli of one version (P01 = v1).

Sources, in order of preference:
  midi     - hand-made beat-map MIDI files (one note per beat, or per half note for S13), timing
             in the tempo map, MIDI time 0 = WAV onset. Since Phase 1 all 12 stimuli have one
             (../Midi, mapped by ear on the full.v2 WAVs, which are sample-aligned with full.v1).
             S23's 5A grid is regenerated from its map and must match beat_grids/S23.csv exactly.
  librosa  - OpenMIIR beats.<version> (librosa beat tracker), shifted by one constant so that
             acoustic onsets fall after the beat by the same median lag as in the MIDI-mapped
             stimuli. These grids are provisional.

Cue beats always come from cue clicks detected in the audio (or the MIDI map where it exists).
Cue and music beats are separated by time (music = map beats after the last detected cue click
plus half a click period), because some maps place the cue at a different note level (S11's cue
is mapped at half tempo). Cue beats come from the map when it has one per click, else from clicks.
Every grid gets the same automated acoustic checks. verified=1 marks beats placed by hand in a
MIDI map; interpolated beats (S13 midpoints) and librosa beats stay 0.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import find_peaks, stft

from stimuli import HERE, librosa_beats, load_config, metadata, resolve, sha256

sys.path.insert(0, str(HERE.parent / "experiment_5a"))
from project_timing import midi_timing  # noqa: E402

OUT = HERE / "beat_grids"
SURFACE, INK, INK2, GRIDC = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
CUE_C, MUSIC_C, FLUX_C = "#eb6834", "#2a78d6", "#52514e"


def read_audio(path):
    sr, x = wavfile.read(path)
    x = x.astype(float)
    if np.issubdtype(wavfile.read(path, mmap=True)[1].dtype, np.integer):
        x /= np.iinfo(wavfile.read(path, mmap=True)[1].dtype).max
    return sr, (x.mean(axis=1) if x.ndim == 2 else x)


def onset_flux(x, sr, cfg):
    n, hop = cfg["onset"]["stft_n"], cfg["onset"]["stft_hop"]
    _, t, z = stft(x, sr, nperseg=n, noverlap=n - hop)
    s = np.log1p(1e3 * np.abs(z) / np.abs(z).max())
    d = np.maximum(np.diff(s, axis=1), 0).sum(axis=0)
    return t[1:], d / np.percentile(d, 99)


def peaks(t, d, cfg, height=None):
    k, _ = find_peaks(d, height=height or cfg["onset"]["peak_height"],
                      distance=max(1, int(cfg["onset"]["peak_spacing_s"] / (t[1] - t[0]))))
    return t[k]


def cue_clicks(t, d, meta, cfg):
    n = meta["beats_per_bar"] * meta["cue_bars"]
    p = peaks(t, d, cfg, height=.3)
    p = p[p < meta["cue_s"] - .05][:n]
    if len(p) != n:
        raise ValueError(f"S{meta['id']:02d}: found {len(p)} cue clicks, expected {n}")
    return np.maximum(p - cfg["onset"]["click_flux_lag_s"], 0.0)


def midi_grid(meta, cfg):
    spec = cfg["midi_beat_maps"].get(str(meta["id"]))
    if spec is None:
        return None
    import mido
    path = resolve(cfg, spec["file"])
    mf = mido.MidiFile(str(path))
    nq = int(round(max(sum(m.time for m in tr) for tr in mf.tracks) / mf.ticks_per_beat)) + 2
    q = np.array([s for _, s in midi_timing(path, nq)])
    hand = np.ones(len(q), bool)
    if spec["beats_per_quarter"] == 2:                 # S13: one note per half note -> add midpoints
        mid = (q[:-1] + q[1:]) / 2
        order = np.argsort(np.concatenate([q, mid]), kind="stable")
        q = np.concatenate([q, mid])[order]
        hand = np.concatenate([hand, np.zeros(len(mid), bool)])[order]
    return q, path, hand


def lag_stats(grid, onsets, win):
    lags = []
    for g in grid:
        near = onsets[np.abs(onsets - g) <= win]
        lags.append(near[np.argmin(np.abs(near - g))] - g if len(near) else np.nan)
    lags = np.array(lags)
    ok = lags[np.isfinite(lags)]
    med = np.median(ok)
    return lags, dict(onset_matched=len(ok) / len(grid), lag_median_ms=1e3 * med,
                      lag_mad_ms=1e3 * np.median(np.abs(ok - med)),
                      within_30ms=float(np.mean(np.abs(lags - med) <= .03)))


def phase_scan(grid, t, d, steps):
    """Mean peak flux within +-25 ms of each beat, with the grid shifted by k/steps of a beat."""
    ioi = np.diff(grid)
    scores = []
    for k in range(steps):
        pts = grid[:-1] + ioi * k / steps
        scores.append(np.mean([d[(t >= p - .025) & (t <= p + .025)].max(initial=0) for p in pts]))
    return np.array(scores)


def build(sid, meta, cfg, calibration_ms=None):
    sr, x = read_audio(meta["audio"])
    dur = len(x) / sr
    t, d = onset_flux(x, sr, cfg)
    onsets = peaks(t, d, cfg)
    clicks = cue_clicks(t, d, meta, cfg)
    lib, lib_offset = librosa_beats(meta)
    mg = midi_grid(meta, cfg)
    n_cue = len(clicks)
    if mg is not None:
        times, src_path, hand = mg
        source = f"midi:{src_path.name}"
        keep_t = times <= dur + 1e-9
        times, hand = times[keep_t], hand[keep_t]
        split = clicks[-1] + np.median(np.diff(clicks)) / 2
        cue_midi = times[times < split]
        cue_times = cue_midi if len(cue_midi) == n_cue else clicks
        music = times[times >= split]
        hand_at = dict(zip(np.round(times, 9), hand))
    else:
        source = f"librosa:beats.{cfg['stimulus_version']}/{sid}_beats.txt"
        _, raw = lag_stats(lib, onsets, cfg["checks"]["match_window_s"])
        shift = (raw["lag_median_ms"] - calibration_ms) / 1e3
        music = lib + shift
        source += f"; shifted {1e3 * shift:+.1f} ms to the MIDI-calibrated onset lag"
        cue_times = clicks
        hand_at = {}
    # Music region: from the first beat at/after the cue end (less a quarter beat). The excerpts are
    # cut mid-phrase, so the boundary is the last beat at least a quarter beat before the WAV ends
    # (this reproduces the 5A S23 convention, where beat 20 falls 4 ms before the end).
    period = np.median(np.diff(music))
    music = music[music >= meta["cue_s"] - period / 4]
    if mg is None and music[-1] + period <= dur - period / 4:
        music = np.append(music, music[-1] + period)    # librosa lists stop early; extend one beat
    keep = music[music <= dur - period / 4]
    music, boundary = keep[:-1], keep[-1]
    n_music = len(music)
    last_onset = onsets[onsets < dur].max()
    times = np.concatenate([cue_times, music, [boundary]])
    n = len(times)
    frame = pd.DataFrame(dict(beat_index=np.arange(n), time_s=np.round(times, 6),
                              is_music=[int(n_cue <= i < n - 1) for i in range(n)],
                              is_boundary=[int(i == n - 1) for i in range(n)],
                              verified=[int(hand_at.get(round(v, 9), False)) for v in times],
                              annotation_source=source))
    grid_all = times[n_cue:]
    lags, stats = lag_stats(music, onsets, cfg["checks"]["match_window_s"])
    scan = phase_scan(grid_all, t, d, cfg["checks"]["phase_steps"])
    tempo_bpm = 60 / np.median(np.diff(grid_all))
    lib_diff = np.array([l - grid_all[np.argmin(np.abs(grid_all - l))] for l in lib if grid_all[0] - .2 <= l <= grid_all[-1] + .2])
    row = dict(stimulus=sid, title=meta["title"], source=source.split(":")[0], audio=meta["audio"].name,
               audio_sha256=sha256(meta["audio"])[:16], wav_s=dur, cue_s_meta=meta["cue_s"],
               cue_clicks=n_cue, cue_click_bpm=60 / np.median(np.diff(clicks)), cue_bpm_meta=meta["cue_bpm"],
               measured_bpm_meta=meta["measured_bpm"], grid_bpm=tempo_bpm, beats_per_bar=meta["beats_per_bar"],
               first_music_beat=n_cue, boundary_beat=n - 1, n_music_beats=n_music,
               first_music_s=music[0], boundary_s=boundary, last_onset_s=last_onset,
               first_music_minus_cue_ms=1e3 * (music[0] - meta["cue_s"]),
               next_click_minus_first_music_ms=1e3 * (clicks[-1] + np.median(np.diff(clicks)) - music[0]),
               librosa_minus_grid_median_ms=1e3 * np.median(lib_diff) if len(lib_diff) else np.nan,
               librosa_minus_grid_iqr_ms=1e3 * np.subtract(*np.percentile(lib_diff, [75, 25])) if len(lib_diff) else np.nan,
               **stats, phase_best_step=int(np.argmax(scan)), phase_contrast=float(scan[0] / np.median(scan)))
    c = cfg["checks"]
    row["check_tempo"] = abs(tempo_bpm / meta["measured_bpm"] - 1) <= c["tempo_tolerance"]
    row["check_phase"] = row["phase_best_step"] in (0, 1, c["phase_steps"] - 1)
    row["check_precision"] = (stats["lag_mad_ms"] <= c["lag_mad_max_ms"]) and (stats["within_30ms"] >= c["within_30ms_min"])
    row["automated_checks_pass"] = row["check_tempo"] and row["check_phase"] and row["check_precision"]
    return frame, row, dict(t=t, d=d, onsets=onsets, x=x, sr=sr, scan=scan, clicks=clicks)


def qc_figure(sid, frame, row, aux, path):
    plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRIDC,
                         "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 2.8), gridspec_kw=dict(width_ratios=[5, 1]))
    ax.plot(aux["t"], aux["d"], color=FLUX_C, lw=.6)
    for _, r in frame.iterrows():
        ax.axvline(r.time_s, color=MUSIC_C if r.is_music else CUE_C, lw=1 if r.is_music else .8,
                   ls="--" if r.is_boundary else "-", alpha=.8)
    ax.set(xlim=(0, row["wav_s"]), ylim=(0, 1.6), xlabel="Seconds from WAV start", ylabel="Onset flux")
    ax.set_title(f"S{sid:02d} {row['title']} · {row['source']} grid · {row['n_music_beats']} music beats · "
                 f"checks {'pass' if row['automated_checks_pass'] else 'FAIL'}", loc="left", fontsize=9, fontweight="bold")
    steps = len(aux["scan"])
    bx.bar(np.arange(steps) / steps, aux["scan"], width=.8 / steps, color=MUSIC_C)
    bx.set(xlabel="Grid shift (beats)", ylabel="Flux at beats", title="Phase scan")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def click_track(frame, aux, path):
    """Stimulus mixed with short clicks at grid beats (cue beats lower pitch), for listening checks."""
    x, sr = aux["x"], aux["sr"]
    y = .7 * x / max(np.abs(x).max(), 1e-9)
    n = int(.02 * sr)
    env = np.exp(-np.arange(n) / (.004 * sr))
    for _, r in frame.iterrows():
        i = int(round(r.time_s * sr))
        f = 2000 if r.is_music else 1000
        if r.is_boundary:
            f = 3000
        seg = .5 * env * np.sin(2 * np.pi * f * np.arange(n) / sr)
        y[i:i + n] += seg[:max(0, min(n, len(y) - i))]
    wavfile.write(path, sr, (np.clip(y, -1, 1) * 32767).astype(np.int16))


def main():
    cfg = load_config()
    meta = metadata(cfg)
    OUT.mkdir(exist_ok=True)
    (OUT / "qc").mkdir(exist_ok=True)
    built, rows = {}, []
    # MIDI-mapped stimuli first: they calibrate the onset lag used to place librosa grids.
    order = sorted(meta, key=lambda s: (str(s) not in cfg["midi_beat_maps"], s))
    calibration = None
    for sid in order:
        if str(sid) not in cfg["midi_beat_maps"] and calibration is None:
            midi_rows = [r for r in rows if r["source"] == "midi"]
            calibration = float(np.median([r["lag_median_ms"] for r in midi_rows]))
            print(f"Calibration: median onset lag after MIDI beats = {calibration:+.1f} ms "
                  f"({', '.join(f'S{r['stimulus']:02d} {r['lag_median_ms']:+.1f}' for r in midi_rows)})")
        frame, row, aux = build(sid, meta[sid], cfg, calibration)
        row["calibration_ms"] = calibration
        frame.to_csv(OUT / f"S{sid:02d}.csv", index=False)
        qc_figure(sid, frame, row, aux, OUT / "qc" / f"S{sid:02d}_grid_qc.png")
        click_track(frame, aux, OUT / "qc" / f"S{sid:02d}_clicks.wav")
        built[sid] = frame
        rows.append(row)
        print(f"S{sid:02d} {row['source']:7s} bpm {row['grid_bpm']:6.1f} (meta {row['measured_bpm_meta']:5.0f}) "
              f"music {row['n_music_beats']:2d}  lag {row['lag_median_ms']:+5.1f} ms MAD {row['lag_mad_ms']:4.1f} "
              f"w30 {row['within_30ms']:.2f}  phase step {row['phase_best_step']:2d}  "
              f"{'PASS' if row['automated_checks_pass'] else 'FAIL'}", flush=True)
    audit = pd.DataFrame(rows).sort_values("stimulus")
    audit.to_csv(OUT / "grid_audit.csv", index=False)
    # Regression: S23 must reproduce the 5A grid used by every earlier experiment.
    ref = pd.read_csv(resolve(cfg, cfg["reference_grid_5a"]))
    new = built[23]
    same = (len(ref) == len(new) and np.allclose(ref.time_s, new.time_s, atol=1e-6, rtol=0)
            and (ref.is_music.values == new.is_music.values).all() and (ref.is_boundary.values == new.is_boundary.values).all())
    print("S23 regression vs 5A grid:", "IDENTICAL" if same else "DIFFERENT")
    if not same:
        raise SystemExit("S23 grid differs from the 5A reference; inspect before using any 5B grid")
    return audit


if __name__ == "__main__":
    main()
