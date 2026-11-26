"""Experiment 5B Phase 1, step 1: cleaned perception EEG for every stimulus, in both candidate bands.

Per trial: one padded native-rate crop around the audio onset (code 1000), the 5A cleaning (0.5-30 Hz
FIR, ocular ICA without components 0 and 1, file reference = BioSemi CMS, microvolts), then

  bb  the cleaned segment as is (0.5-30 Hz)
  lp  the same cleaned segment low-passed again with MNE's default FIR at phase1.lowpass_hz

Both are cut to [audio onset - margin, boundary beat + margin], so later steps can bin the music
section without touching filter edges. Trials whose padded crop would leave the recording are skipped
and listed (S12 trial 1 starts ~1 s into the file).

This step only extracts. No beat-locked average, loop or geometry statistic is computed here.

Run from experiment_5b:  ..\\.venv\\Scripts\\python.exe phase1_extract.py
"""
import json
import time

import mne
import numpy as np
import pandas as pd

from extract import Recording
from stimuli import HERE, load_config

OUT = HERE / "phase1"


def grid(sid):
    g = pd.read_csv(HERE / "beat_grids" / f"S{sid:02d}.csv")
    music = g.time_s[g.is_music == 1].to_numpy()
    boundary = float(g.time_s[g.is_boundary == 1].iloc[0])
    return np.append(music, boundary)          # music beats then the boundary beat, seconds from audio onset


def main():
    cfg = load_config()
    p1 = cfg["phase1"]
    rec = Recording(cfg)
    fs, raw, pad = rec.fs, rec.raw, round(cfg["padding_s"] * rec.fs)
    margin = round(p1["margin_s"] * fs)
    OUT.mkdir(exist_ok=True)
    store, rows, skipped = {}, [], []
    start = time.time()
    for sid in p1["stimuli"]:
        g = grid(sid)
        n = round(g[-1] * fs) + 2 * margin + 1
        table = rec.trials(sid, 1)
        bb, lp, kept = [], [], []
        for _, tr in table.iterrows():
            a = int(tr.anchor_sample) - margin                     # window start sample
            if tr.next_event_gap_s * fs <= n - margin:
                raise ValueError(f"S{sid:02d} trial {tr.trial}: next event inside the window")
            if a - pad < raw.first_samp or a + n - 1 + pad > raw.last_samp:
                skipped.append(dict(stimulus=sid, trial=int(tr.trial), reason="padded crop leaves the recording"))
                continue
            seg = raw.copy().crop((a - pad - raw.first_samp) / fs, (a + n - 1 + pad - raw.first_samp) / fs)
            seg.pick(rec.channels).load_data(verbose=False)
            seg.filter(*cfg["filter_hz"], picks="eeg", verbose=False)
            rec.ica.apply(seg, exclude=cfg["ica_exclude"], verbose=False)
            x = seg.get_data(start=pad, stop=pad + n, reject_by_annotation="NaN").T * 1e6
            low = seg.copy().filter(None, p1["lowpass_hz"], picks="eeg", verbose=False)
            y = low.get_data(start=pad, stop=pad + n, reject_by_annotation="NaN").T * 1e6
            if not (np.isfinite(x).all() and np.isfinite(y).all()):
                raise ValueError(f"S{sid:02d} trial {tr.trial}: bad annotation or nonfinite data")
            bb.append(x.astype("float32"))
            lp.append(y.astype("float32"))
            kept.append(int(tr.trial))
        store[f"S{sid:02d}_bb"] = np.stack(bb)
        store[f"S{sid:02d}_lp"] = np.stack(lp)
        store[f"S{sid:02d}_grid_s"] = g
        store[f"S{sid:02d}_trials"] = np.array(kept)
        rows.append(dict(stimulus=sid, trials=len(kept), window_s=n / fs, music_beats=len(g) - 1,
                         cycles_per_trial=len(g) - 2, bpm=60 / np.median(np.diff(g))))
        print(f"S{sid:02d}: {len(kept)} trials, {n / fs:.1f} s window  ({time.time() - start:.0f} s)", flush=True)
    np.savez(OUT / "perception_states.npz", channels=np.array(rec.channels), fs_hz=fs,
             margin_s=p1["margin_s"], **store)
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "extraction.csv", index=False)
    (OUT / "extraction_skipped.json").write_text(json.dumps(skipped, indent=2))
    print(summary.to_string(index=False))
    print("skipped:", skipped)
    print("total cycles:", int((summary.trials * summary.cycles_per_trial).sum()))


if __name__ == "__main__":
    main()
