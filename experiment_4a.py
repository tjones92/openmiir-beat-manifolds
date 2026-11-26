"""Experiment 4A: frozen Cz beat-minus-half-beat generalization across OpenMIIR songs.

Run ``python experiment_4a.py --help`` for commands. See README_4A.md.
Analysis is exploratory-derived, NOT prospectively preregistered.
"""
from __future__ import annotations
import argparse
import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Freeze before opening new-song EEG results.
SUBJECT = 'P01'
STIMULI = {
    3: {'title': 'Jingle Bells (lyrics)', 'bpm': 200, 'meter': '4/4'},
    13: {'title': 'Jingle Bells (instrumental)', 'bpm': 200, 'meter': '4/4'},
    22: {'title': "Hedwig's Theme", 'bpm': 166, 'meter': '3/4'},
    23: {'title': 'Imperial March', 'bpm': 104, 'meter': '4/4'},
    24: {'title': 'Eine kleine Nachtmusik', 'bpm': 140, 'meter': '4/4'},
}
STIM_ORDER = [23, 22, 24, 3, 13]
WINDOW = (0.080, 0.250)
WAVE_LAGS = np.arange(-0.200, 0.40001, 0.010)
FILTER = (0.5, 30.0)
ICA_EXCLUDE = [0, 1]
BAD_CHANNELS = ['P8', 'P10', 'T8']
REQUIRED_GRID = ['beat_index', 'time_s', 'is_music', 'is_boundary', 'verified']
COLOR = {'Observed': '#2a435e', 'Positive': '#308f87'}


def yn(x):
    return str(x).strip().lower() in ('1', 'true', 'yes', 'y')


def grid_file(folder, sid):
    return Path(folder) / f'S{sid:02d}.csv'


def midi_timing(path, max_beat):
    import mido
    mf = mido.MidiFile(str(path))
    tempo_at = {}
    for track in mf.tracks:
        tick = 0
        for msg in track:
            tick += msg.time
            if msg.type == 'set_tempo':
                if tick in tempo_at and tempo_at[tick] != msg.tempo:
                    warnings.warn(f'Conflicting MIDI tempo events at tick {tick}; last wins')
                tempo_at[tick] = int(msg.tempo)
    tempo_events = sorted(tempo_at.items())
    output = []
    tick = 0
    seconds = 0.0
    current_tempo = 500000
    j = 0
    for beat in range(max_beat + 1):
        target = beat * mf.ticks_per_beat
        while j < len(tempo_events) and tempo_events[j][0] <= target:
            next_tick, next_tempo = tempo_events[j]
            seconds += (next_tick - tick) * current_tempo / (mf.ticks_per_beat * 1e6)
            tick = next_tick
            current_tempo = next_tempo
            j += 1
        value = seconds + (target - tick) * current_tempo / (mf.ticks_per_beat * 1e6)
        output.append((beat, value))
    return output


def save_grid(path, beats, first_music_beat, boundary_beat, verified=False, source=''):
    rows = []
    for idx, sec in beats:
        if idx > boundary_beat:
            break
        rows.append({'beat_index': idx, 'time_s': round(sec, 6),
                     'is_music': int(first_music_beat <= idx < boundary_beat),
                     'is_boundary': int(idx == boundary_beat),
                     'verified': int(verified), 'annotation_source': source})
    frame = pd.DataFrame(rows)
    path.parent.mkdir(exist_ok=True, parents=True)
    frame.to_csv(path, index=False)
    return frame


def load_grid(path, strict=True):
    if not path.exists():
        raise FileNotFoundError(f'Missing {path}. Create and verify beat annotations first.')
    g = pd.read_csv(path)
    missing = set(REQUIRED_GRID) - set(g.columns)
    if missing:
        raise ValueError(f'{path}: missing columns {sorted(missing)}')
    g['beat_index'] = pd.to_numeric(g['beat_index'], errors='raise').astype(int)
    g['time_s'] = pd.to_numeric(g['time_s'], errors='raise')
    for c in ('is_music', 'is_boundary', 'verified'):
        g[c] = g[c].map(yn)
    g = g.sort_values('time_s').reset_index(drop=True)
    if len(g) < 4 or not np.all(np.isfinite(g.time_s)) or (g.time_s < 0).any():
        raise ValueError(f'{path}: invalid or insufficient times')
    if np.any(np.diff(g.time_s) <= 0) or not g.beat_index.is_unique:
        raise ValueError(f'{path}: non-increasing time or duplicate beat indices')
    if not np.array_equal(np.diff(g.beat_index), np.ones(len(g)-1, dtype=int)):
        raise ValueError(f'{path}: beat indices must be consecutive; add missing beat positions')
    music = g.loc[g.is_music]
    if len(music) < 3:
        raise ValueError(f'{path}: requires at least 3 music beat markers')
    if g.is_boundary.sum() != 1 or not g.iloc[-1].is_boundary:
        raise ValueError(f'{path}: last row must be the one and only boundary beat')
    if g.iloc[-1].is_music:
        raise ValueError(f'{path}: boundary row must have is_music=0')
    if not np.all(np.diff(music.beat_index) == 1):
        raise ValueError(f'{path}: music beat positions must be consecutive')
    if g.iloc[-1].beat_index != music.iloc[-1].beat_index + 1:
        raise ValueError(f'{path}: final boundary must immediately follow last music beat')
    if strict and not g.verified.all():
        raise ValueError(f'{path}: grid is PROVISIONAL: inspect against exact audio, '
                         'then set verified=1 on every row. No EEG analysis was performed.')
    return g


def sample_mean(volts_uv, onset_sample, event_time_s, sfreq):
    i0 = int(onset_sample + np.ceil((event_time_s + WINDOW[0]) * sfreq - 1e-10))
    i1 = int(onset_sample + np.ceil((event_time_s + WINDOW[1]) * sfreq - 1e-10))
    if i0 < 0 or i1 > len(volts_uv) or i1 <= i0:
        return np.nan
    x = volts_uv[i0:i1]
    return float(np.mean(x)) if np.all(np.isfinite(x)) else np.nan


def get_event_pairs(events, sfreq, first_samp, stim_id):
    """Match code ID*10+1 with its immediately following audio start code 1000."""
    code = 10 * stim_id + 1
    pairs = []
    for i, ev in enumerate(events):
        if int(ev[2]) != code:
            continue
        if i+1 >= len(events):
            raise ValueError(f'S{stim_id}: event {code} at end; no audio trigger')
        candidate = events[i+1]
        delta = (int(candidate[0]) - int(ev[0])) / sfreq
        if int(candidate[2]) != 1000 or not (0 <= delta <= 0.20):
            raise ValueError(f'S{stim_id}: code {code} not followed immediately by '
                             f'audio onset 1000 within 200ms; next {candidate[2]}, delta {delta:.3f}s. '
                             'Stop and inspect event ordering instead of guessing.')
        pairs.append({'stimulus': stim_id, 'event_code': code,
                      'trial_marker_sample': int(ev[0]),
                      'audio_marker_sample': int(candidate[0]),
                      'audio_onset_idx': int(candidate[0]) - first_samp,
                      'marker_delay_ms': 1000 * delta})
    if not pairs:
        raise ValueError(f'S{stim_id}: no event code {code} found')
    for i, row in enumerate(pairs, 1):
        row['trial'] = i
    return pairs


def read_events(raw):
    import mne
    stim = 'STI 014' if 'STI 014' in raw.ch_names else None
    if not stim:
        raise ValueError('STI 014 not found in raw file. Cannot verify trial onset.')
    return mne.find_events(raw, stim_channel=stim, consecutive=True,
                           shortest_event=1, output='onset', verbose='ERROR')


def audit(args):
    import mne
    raw_path = Path(args.raw)
    raw = mne.io.read_raw_fif(str(raw_path), preload=False, verbose='ERROR')
    events = read_events(raw)
    count = pd.Series(events[:, 2]).value_counts().sort_index()
    print('Sample rate:', raw.info['sfreq'], 'Hz; first_samp:', raw.first_samp)
    print('EEG channels:', len(mne.pick_types(raw.info, eeg=True)), '; Cz:', 'Cz' in raw.ch_names)
    print('All trigger codes:', count.to_dict())
    rows = []
    for sid in STIM_ORDER:
        try:
            matches = get_event_pairs(events, raw.info['sfreq'], raw.first_samp, sid)
            rows.extend(matches)
            print(f'S{sid:02}: {len(matches)} listening trials; '
                  f'audio onset delays (ms): {[round(x["marker_delay_ms"],1) for x in matches]}')
        except ValueError as exc:
            print('CHECK:', exc)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / 'event_audit.csv', index=False)
    print('Saved:', out / 'event_audit.csv')


def prepare(args):
    sid = args.stimulus
    if sid not in STIMULI:
        raise ValueError(f'Choose one of {sorted(STIMULI)}')
    if args.from_midi:
        if args.first_music_beat is None or args.boundary_beat is None:
            raise ValueError('MIDI: --first-music-beat and --boundary-beat required')
        if args.boundary_beat <= args.first_music_beat + 2:
            raise ValueError('Boundary must follow at least 3 music beats')
        times = midi_timing(Path(args.from_midi), args.boundary_beat)
        src = f'midi:{Path(args.from_midi).name}; audio-offset={args.midi_offset_s:.6f}s'
        beats = [(idx, sec + args.midi_offset_s) for idx, sec in times]
        first = args.first_music_beat
        boundary = args.boundary_beat
    else:
        if args.first_music_s is None or args.n_music_beats is None:
            raise ValueError('BPM draft: --first-music-s and --n-music-beats required')
        if args.first_music_s < 0 or args.n_music_beats < 3:
            raise ValueError('Need positive first music time and >=3 music beats')
        bpm = args.bpm if args.bpm else STIMULI[sid]['bpm']
        if bpm <= 0:
            raise ValueError('BPM must be positive')
        first = 0
        boundary = args.n_music_beats
        beats = [(idx, args.first_music_s + idx * 60.0 / bpm)
                 for idx in range(boundary + 1)]
        src = f'provisional bpm:{bpm}; manually supplied first music beat time'
    if any(t < 0 for _, t in beats):
        raise ValueError('MIDI offset caused negative beat times')
    path = grid_file(args.grids, sid)
    if path.exists() and not args.overwrite:
        raise FileExistsError(f'{path} exists; use --overwrite only if intending to replace it')
    g = save_grid(path, beats, first, boundary, verified=False, source=src)
    print(f'DRAFT created: {path} ({len(g)} rows; {int(g.is_music.sum())} music beats)')
    print('IMPORTANT: This is not verified. Check EVERY beat against the exact full stimulus audio,')
    print('including cue clicks, the MIDI offset, and the boundary after the last music beat.')
    print('Only then edit verified column to 1. The analysis will reject unverified grids.')


def inspect_audio(args):
    import soundfile as sf
    signal, sr = sf.read(args.audio, always_2d=True)
    mono = signal.mean(axis=1)
    hop = max(int(sr * .010), 1)
    n = len(mono) // hop
    rms = np.sqrt(np.mean(mono[:n*hop].reshape(n,hop)**2,axis=1))
    x = (np.arange(n) + 0.5) * hop/sr
    g = load_grid(grid_file(args.grids, args.stimulus), strict=False)
    fig, ax = plt.subplots(figsize=(14,4))
    ax.plot(x, rms, lw=1, color='#334c60')
    for _, row in g.iterrows():
        is_music = bool(row.is_music)
        ax.axvline(row.time_s, color='#208c77' if is_music else '#d08b48',
                   lw=1.2 if is_music else 1, alpha=.85)
    ax.set(xlim=(0, len(mono)/sr), xlabel='Seconds from beginning of supplied WAV',
           ylabel='10 ms RMS', title=f'S{args.stimulus:02} beat-grid AUDIO QC (not proof of timing)')
    ax.grid(alpha=.2)
    fig.tight_layout()
    output = Path(args.out)
    output.mkdir(parents=True,exist_ok=True)
    dest=output/f'S{args.stimulus:02}_audio_grid_qc.png'
    fig.savefig(dest,dpi=150)
    plt.close(fig)
    print('Saved', dest, '; WAV duration:',round(len(mono)/sr,3),'s')
    if float(g.time_s.iloc[-1]) > len(mono)/sr:
        print('WARNING: boundary beat beyond supplied audio; verify whether the audio is full cue+music.')


def score_grid(signal_uv, onset_idx, g, sfreq, sid, trial):
    """Exclude first music beat; use each subsequent music beat with a known next beat."""
    music = g[g.is_music].copy().sort_values('beat_index').reset_index(drop=True)
    first_music = int(music.iloc[0].beat_index)
    lookup = g.set_index('beat_index')
    rows = []
    for _, b in music.iloc[1:].iterrows():
        beat = int(b.beat_index)
        nxt = beat + 1
        if nxt not in lookup.index:
            raise ValueError(f'S{sid}: no next beat timing after {beat}')
        t = float(b.time_s)
        period = float(lookup.loc[nxt,'time_s']) - t
        if period <= 0:
            raise ValueError('Nonpositive local beat duration')
        # This halfbeat requires the actual adjacent beat, not tempo extrapolation.
        t_half = t + .5*period
        v_beat = sample_mean(signal_uv, onset_idx, t, sfreq)
        v_half = sample_mean(signal_uv, onset_idx, t_half, sfreq)
        rows.append({'stimulus':sid, 'trial':trial, 'beat_index':beat,
                     'music_beat_ordinal':beat-first_music+1,
                     'beat_time_s':t, 'half_time_s':t_half, 'period_s':period,
                     'beat_uv':v_beat, 'halfbeat_uv':v_half,
                     'difference_uv':v_beat-v_half if np.isfinite(v_beat) and np.isfinite(v_half) else np.nan})
    return rows


def event_waveform(signal_uv, onset_idx, g, sfreq, sid, trial):
    music = g[g.is_music].sort_values('beat_index').iloc[1:]
    lookup = g.set_index('beat_index')
    rows = []
    # Linear interpolation at 10ms lag steps; do not extrapolate beyond recording.
    source_x = np.arange(len(signal_uv),dtype=float) / sfreq
    for lag in WAVE_LAGS:
        beat_samples, half_samples = [], []
        for _, r in music.iterrows():
            b = int(r.beat_index)
            t = float(r.time_s)
            period = float(lookup.loc[b+1,'time_s'])-t
            tb = (onset_idx/sfreq) + t + lag
            th = (onset_idx/sfreq) + t + period/2 + lag
            if 0 <= tb <= source_x[-1] and 0 <= th <= source_x[-1]:
                beat_samples.append(np.interp(tb, source_x, signal_uv))
                half_samples.append(np.interp(th, source_x, signal_uv))
        rows.append({'stimulus':sid,'trial':trial,'lag_ms':round(lag*1000,2),
                     'waveform_difference_uv':float(np.mean(beat_samples)-np.mean(half_samples))
                     if len(beat_samples) else np.nan, 'n_pairs':len(beat_samples)})
    return rows


def analyze(args):
    import mne
    from mne.preprocessing import read_ica
    raw_path = Path(args.raw)
    ica_path = Path(args.ica)
    if not raw_path.exists() or not ica_path.exists():
        raise FileNotFoundError('Original P01-raw.fif and fitted P01-ocular-ica.fif are REQUIRED; '
                                'do not refit ICA just for Experiment 4A.')
    ids = STIM_ORDER if args.stimuli == 'all' else [int(x) for x in args.stimuli.split(',')]
    if len(set(ids)) != len(ids) or any(i not in STIMULI for i in ids):
        raise ValueError('Invalid or duplicate stimulus IDs')
    grids = {sid:load_grid(grid_file(args.grids,sid)) for sid in ids}
    raw = mne.io.read_raw_fif(str(raw_path), preload=True, verbose='ERROR')
    sfreq = float(raw.info['sfreq'])
    if 'Cz' not in raw.ch_names:
        raise ValueError('Cz missing')
    events = read_events(raw)
    onset_map = {sid:get_event_pairs(events,sfreq,raw.first_samp,sid) for sid in ids}
    for sid, pairs in onset_map.items():
        if len(pairs) != 5:
            raise ValueError(f'S{sid}: found {len(pairs)} trials instead of 5. Audit before continuing.')
    if args.reference != 'none':
        raise ValueError('Experiment 4A locked to reference=none in this script. '
                         'If the prior pipeline used rereferencing, update the lock deliberately '
                         'before interpreting comparisons; do not switch based on EEG results.')
    raw.info['bads'] = sorted(set(raw.info['bads']) | {x for x in BAD_CHANNELS if x in raw.ch_names})
    print('Frozen settings: raw EEG, 0.5–30 Hz, ICA components 0/1 removed, '
          'Cz signed voltage in µV, no baseline, 80–250ms, no new reference')
    print('Original raw EEG reference/projections:',raw.info['projs'])
    print('Bad channels:',raw.info['bads'])
    print('Filtering EEG only...')
    raw.filter(l_freq=FILTER[0],h_freq=FILTER[1],picks='eeg',verbose='ERROR')
    ica = read_ica(str(ica_path),verbose='ERROR')
    if any(i >= ica.n_components_ for i in ICA_EXCLUDE):
        raise ValueError(f'ICA contains only {ica.n_components_} components; cannot remove 0 and 1')
    ica.exclude = list(ICA_EXCLUDE)
    ica.apply(raw,verbose='ERROR')
    signal_uv = raw.get_data(picks=['Cz'])[0] * 1e6
    sample_rows, waveform_rows, audit_rows = [], [], []
    for sid in ids:
        grid = grids[sid]
        for p in onset_map[sid]:
            result = score_grid(signal_uv,p['audio_onset_idx'],grid,sfreq,sid,p['trial'])
            sample_rows.extend(result)
            waveform_rows.extend(event_waveform(signal_uv,p['audio_onset_idx'],grid,sfreq,sid,p['trial']))
            audit_rows.append(p)
    out = Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    pairs = pd.DataFrame(sample_rows)
    waves = pd.DataFrame(waveform_rows)
    audit = pd.DataFrame(audit_rows)
    pairs.to_csv(out/'pair_level.csv',index=False)
    waves.to_csv(out/'waveforms.csv',index=False)
    audit.to_csv(out/'event_pairs.csv',index=False)
    valid = pairs[np.isfinite(pairs.difference_uv)].copy()
    if valid.empty:
        raise RuntimeError('No valid event windows; inspect annotations and trial offsets')
    by_trial = (valid.groupby(['stimulus','trial'],as_index=False)
                .agg(mean_difference_uv=('difference_uv','mean'),
                     n_valid_beats=('difference_uv','size'),
                     positive_beats=('difference_uv',lambda x:int((x>0).sum()))))
    by_trial.to_csv(out/'trial_means.csv',index=False)
    by_song = (by_trial.groupby('stimulus',as_index=False)
               .agg(mean_difference_uv=('mean_difference_uv','mean'),
                    sd_trial_means_uv=('mean_difference_uv','std'),
                    positive_trials=('mean_difference_uv',lambda x:int((x>0).sum())),
                    n_trials=('trial','size'),
                    n_valid_beats_total=('n_valid_beats','sum')))
    by_song['title'] = by_song.stimulus.map({k:v['title'] for k,v in STIMULI.items()})
    by_song.to_csv(out/'stimulus_summary.csv',index=False)
    # All-song mean = equal weighting of stimuli, NOT pooling unequal numbers of beat windows.
    manifest = {'status':'exploratory-derived frozen settings',
                'participant':SUBJECT,'stimuli':ids,'subject_independent_n':1,
                'primary_endpoint':'mean signed Cz beat minus halfbeat (80-250 ms), average beats per trial, trials per song',
                'song_comparison':'equal stimulus weight; no population-level inference',
                'first_music_beat_excluded':True,
                'filter_hz':list(FILTER),'reference':'none (requires matching prior pipeline)',
                'excluded_ica_components':ICA_EXCLUDE,'bad_channels':BAD_CHANNELS,
                'baseline':'none','waveform_lags_ms':[-200,400],
                'raw_file':str(raw_path),'ica_file':str(ica_path),
                'sfreq':sfreq,'grid_files':{f'S{i:02}':str(grid_file(args.grids,i)) for i in ids},
                'valid_pair_counts':{f'S{i:02}':int((valid.stimulus==i).sum()) for i in ids},
                'n_nonfinite_pairs':int(len(pairs)-len(valid))}
    (out/'analysis_manifest.json').write_text(json.dumps(manifest,indent=2))
    print('\nPRIMARY RESULTS (each song = trial mean of music-beat contrasts)')
    print(by_song[['stimulus','title','mean_difference_uv','sd_trial_means_uv','positive_trials','n_valid_beats_total']].to_string(index=False,float_format=lambda x:f'{x:+.3f}'))
    if len(ids)>1:
        print('\nEqual-song-weight mean across included songs:',
              f'{by_song.mean_difference_uv.mean():+.3f} µV (DESCRIPTIVE; one participant)')
    print('Excluded/incomplete beat windows:',int(len(pairs)-len(valid)))
    if len(pairs)-len(valid):
        pairs[pairs.difference_uv.isna()].to_csv(out/'excluded_pairs.csv',index=False)
        print('WARNING: event windows were missing. Review excluded_pairs.csv before interpreting results.')
    if 23 in ids:
        s23 = float(by_song.loc[by_song.stimulus==23,'mean_difference_uv'].iloc[0])
        print('S23 positive-control comparison: previously +1.678µV (Experiment 2C)')
        print('Current S23:',f'{s23:+.3f}µV; absolute difference {abs(s23-1.678):.3f}µV')
        if abs(s23-1.678)>0.4:
            print('WARNING: S23 replication differs >0.4µV. Review reference, full WAV onset, '
                  'beat grid, ICA preprocessing, and sample-rate conventions.')
    plot_outputs(valid,by_trial,by_song,waves,ids,out)
    print('Saved outputs in',out.resolve())


def plot_outputs(valid,trials,songs,waves,ids,out):
    names=[f'S{i:02}' for i in ids if i in set(songs.stimulus)]
    vals=[float(songs.loc[songs.stimulus==i,'mean_difference_uv'].iloc[0]) for i in ids if i in set(songs.stimulus)]
    fig,ax=plt.subplots(figsize=(max(7,len(names)*1.7),4.5))
    ax.axhline(0,color='grey',lw=1)
    ax.bar(names,vals,color=['#304961' if v>=0 else '#d08c4a' for v in vals])
    for i,v in enumerate(vals):ax.text(i,v,f'{v:+.2f}',ha='center',va='bottom' if v>=0 else 'top',fontsize=9)
    ax.set(ylabel='Cz beat − halfbeat (µV)',title='Experiment 4A: frozen window, across musical excerpts')
    fig.tight_layout();fig.savefig(out/'song_comparison.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(max(7,len(names)*1.7),4.5))
    for j,sid in enumerate(ids):
        sub=trials[trials.stimulus==sid].sort_values('trial')
        if sub.empty:continue
        ax.scatter([j+(-.17+.085*(t-1)) for t in sub.trial],sub.mean_difference_uv.values,
                   s=60,color='#2b7284',alpha=.75)
        ax.hlines(sub.mean_difference_uv.mean(),j-.27,j+.27,color='#c48642',linewidth=3)
    ax.axhline(0,color='grey',lw=1)
    ax.set(xticks=range(len(ids)),xticklabels=[f'S{i:02}' for i in ids],ylabel='Trial mean (µV)',
           title='Each dot is one listening trial; orange = song mean')
    fig.tight_layout();fig.savefig(out/'trial_means.png',dpi=160);plt.close(fig)
    for sid in ids:
        sub=valid[valid.stimulus==sid]
        pivot=sub.pivot(index='trial',columns='music_beat_ordinal',values='difference_uv')
        fig,ax=plt.subplots(figsize=(max(8,pivot.shape[1]*.42),3.8))
        limits=max(2,float(np.nanpercentile(np.abs(pivot.to_numpy()),95)))
        im=ax.imshow(pivot.to_numpy(),aspect='auto',cmap='RdBu_r',vmin=-limits,vmax=limits)
        ax.set(yticks=range(len(pivot.index)),yticklabels=[f'Trial {t}' for t in pivot.index],
               xlabel='Music beat ordinal (first musical beat excluded)',
               title=f'S{sid:02} {STIMULI[sid]["title"]}: observed contrasts')
        step=max(1,int(np.ceil(pivot.shape[1]/18)))
        ax.set_xticks(range(0,len(pivot.columns),step),pivot.columns[::step].astype(str))
        fig.colorbar(im,ax=ax,label='Beat − halfbeat (µV)')
        fig.tight_layout();fig.savefig(out/f'S{sid:02}_heatmap.png',dpi=160);plt.close(fig)
        w=waves[waves.stimulus==sid]
        fig,ax=plt.subplots(figsize=(9,4))
        for trial,g in w.groupby('trial'):
            ax.plot(g.lag_ms,g.waveform_difference_uv,alpha=.45,lw=1,label=f'Trial {trial}')
        pooled=w.groupby('lag_ms',as_index=False).waveform_difference_uv.mean()
        ax.plot(pooled.lag_ms,pooled.waveform_difference_uv,lw=2.5,color='black',label='Mean of trials')
        ax.axhline(0,color='grey',ls='--',lw=1)
        ax.axvline(0,color='grey',ls=':',lw=1)
        ax.axvspan(80,250,color='#348f86',alpha=.1,label='Frozen window')
        ax.set(xlabel='Time relative to marker (ms)',ylabel='Signed contrast (µV)',
               title=f'S{sid:02}: beat − halfbeat event-locked Cz')
        ax.legend(ncol=3,fontsize=8);fig.tight_layout()
        fig.savefig(out/f'S{sid:02}_waveforms.png',dpi=160);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('audit',help='Check trial / audio onset marker mapping before any analysis')
    p.add_argument('--raw',default='P01-raw.fif')
    p.add_argument('--out',default='experiment_4a_outputs')
    p.set_defaults(fn=audit)
    p=sub.add_parser('prepare-grid',help='Write UNVERIFIED music beat-grid from aligned MIDI or tempo draft')
    p.add_argument('--stimulus',type=int,required=True)
    p.add_argument('--grids',default='beat_grids')
    p.add_argument('--from-midi',default=None)
    p.add_argument('--first-music-beat',type=int,default=None)
    p.add_argument('--boundary-beat',type=int,default=None)
    p.add_argument('--midi-offset-s',type=float,default=0)
    p.add_argument('--first-music-s',type=float,default=None)
    p.add_argument('--n-music-beats',type=int,default=None)
    p.add_argument('--bpm',type=float,default=None)
    p.add_argument('--overwrite',action='store_true')
    p.set_defaults(fn=prepare)
    p=sub.add_parser('inspect-audio',help='Plot beat grid against EXACT audio RMS (visual QC only)')
    p.add_argument('--stimulus',type=int,required=True)
    p.add_argument('--audio',required=True)
    p.add_argument('--grids',default='beat_grids')
    p.add_argument('--out',default='experiment_4a_outputs')
    p.set_defaults(fn=inspect_audio)
    p=sub.add_parser('analyze',help='Run FROZEN analysis only on VERIFIED grids')
    p.add_argument('--raw',default='P01-raw.fif')
    p.add_argument('--ica',default='P01-ocular-ica.fif')
    p.add_argument('--reference',choices=['none'],default='none')
    p.add_argument('--stimuli',default='all',help='all or comma separated IDs e.g. 23,22')
    p.add_argument('--grids',default='beat_grids')
    p.add_argument('--out',default='experiment_4a_outputs')
    p.set_defaults(fn=analyze)
    args=parser.parse_args()
    try:args.fn(args)
    except Exception as exc:
        print(f'ERROR [{type(exc).__name__}]: {exc}',file=sys.stderr)
        sys.exit(1)

if __name__=='__main__':main()
