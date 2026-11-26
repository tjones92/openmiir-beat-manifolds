"""Reconstruct broadband listening epochs from the original recording and ICA fit."""
import hashlib
import json
import platform
import wave
from importlib.metadata import version
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from project_timing import get_event_pairs, midi_timing, read_events


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def extract(cfg, root, out):
    paths = {key: (root / cfg[key]).resolve() for key in ("raw", "ica", "midi", "wav", "grid_csv")}
    hashes = {key: digest(path) for key, path in paths.items()}
    if hashes["wav"] != cfg["wav_sha256"]:
        raise ValueError("WAV differs from the verified full-length S23 archive stimulus")
    with wave.open(str(paths["wav"])) as wav:
        duration = wav.getnframes() / wav.getframerate()
    grid = np.array([s for _, s in midi_timing(paths["midi"], cfg["boundary_beat"])])
    csv = pd.read_csv(paths["grid_csv"])
    first, boundary = cfg["first_music_beat"], cfg["boundary_beat"]
    if (not np.array_equal(csv.beat_index, np.arange(len(grid))) or
            not np.allclose(grid, csv.time_s, atol=0.000001, rtol=0) or
            not np.array_equal(csv.beat_index[csv.is_music == 1], np.arange(first, boundary)) or
            csv.beat_index[csv.is_boundary == 1].tolist() != [boundary] or
            np.any(np.diff(grid) <= 0) or grid[-1] >= duration):
        raise ValueError("Inconsistent MIDI, beat-grid CSV, or WAV boundary")
    for index, expected in cfg["checkpoints_s"].items():
        if abs(grid[int(index)] - expected) > 0.00051:
            raise ValueError(f"Beat {index} contradicts synchronization checkpoint")
    notes = []
    if not csv.verified.astype(bool).all():
        notes.append("CSV is flagged provisional. MIDI reproduces all CSV rows and four supplied checkpoints; boundary 19 extends the final tempo.")
    raw = mne.io.read_raw_fif(paths["raw"], preload=False, verbose=False)
    ica = mne.preprocessing.read_ica(paths["ica"], verbose=False)
    fs = float(raw.info["sfreq"])
    events = read_events(raw)
    pairs = get_event_pairs(events, fs, raw.first_samp, 23)
    if len(pairs) != 5:
        raise ValueError(f"Expected five complete listening trials, found {len(pairs)}")
    channels = [raw.ch_names[i] for i in mne.pick_types(raw.info, eeg=True, exclude="bads")
                if not raw.ch_names[i].upper().startswith(("EXG", "EOG", "REF"))]
    if set(channels) != set(ica.ch_names):
        raise ValueError(f"Scalp channel/ICA mismatch: {set(channels) ^ set(ica.ch_names)}")
    if len(channels) != 61:
        notes.append(f"Expected 61 usable scalp channels, found {len(channels)}")
    if (sorted(map(int, ica.exclude)) != cfg["ica_exclude"] or raw.info["highpass"] != 0 or
            raw.info["lowpass"] != 104 or any(p["active"] for p in raw.info["projs"]) or
            int(raw.info["custom_ref_applied"]) != 0):
        raise ValueError("Unexpected filter, reference, or ICA history; inspect before processing")
    t = np.arange(int(np.ceil(duration * fs))) / fs
    # Match post-playback segments to exactly the same native samples as beats 5-8.
    origin = cfg["phase_origin_beat"]
    match = (t >= grid[origin] - 1/fs) & (t <= grid[origin + 4] + 1/fs)
    base_offset = int(np.ceil((duration + cfg["baseline_gap_s"]) * fs))
    base_n = int(match.sum())
    trials, baseline = [], []
    for pair in pairs:
        anchor = pair["audio_marker_sample"]
        after = events[events[:, 0] > anchor, 0]
        if not after.size or after[0] <= anchor + len(t):
            raise ValueError(f"Incomplete or overlapping WAV for trial {pair['trial']}")
        use_base = anchor + base_offset + base_n + int(.25*fs) < after[0]
        last = anchor + (base_offset + base_n - 1 if use_base else len(t) - 1)
        pad = round(cfg["padding_s"] * fs)
        if anchor-pad < raw.first_samp or last+pad > raw.last_samp:
            raise ValueError("Incomplete padded trial")
        segment = raw.copy().crop((anchor-pad-raw.first_samp)/fs, (last+pad-raw.first_samp)/fs)
        segment.pick(channels).load_data(verbose=False)
        segment.filter(*cfg["filter_hz"], picks="eeg", verbose=False)
        ica.apply(segment, exclude=cfg["ica_exclude"], verbose=False)
        def data(start, stop):
            x = segment.get_data(start=start, stop=stop, reject_by_annotation="NaN").T * 1e6
            if not np.isfinite(x).all():
                raise ValueError("Nonfinite data or bad annotation intersects an analysis interval")
            return x
        trials.append(data(pad, pad+len(t)))
        if use_base:
            baseline.append(data(pad+base_offset, pad+base_offset+base_n))
        else:
            notes.append(f"Trial {pair['trial']} has insufficient event-free post-WAV time for baseline")
        pair.update(next_event_sample=int(after[0]), baseline_start_sample=anchor+base_offset if use_base else None)
        print(f"Trial {pair['trial']}: audio sample {anchor}, delay {pair['marker_delay_ms']:.2f} ms, baseline {use_base}", flush=True)
    pd.DataFrame(pairs).to_csv(out/"event_pairs.csv", index=False)
    audit = dict(paths={k:str(v) for k,v in paths.items()}, sha256=hashes, python=platform.python_version(),
                 packages={k:version(k) for k in ("mne","numpy","scipy","pandas","matplotlib","mido")},
                 raw_header_filter_hz=[raw.info["highpass"],raw.info["lowpass"]], first_sample=raw.first_samp,
                 sampling_hz=fs, wav_duration_s=duration, reference_flag=int(raw.info["custom_ref_applied"]),
                 projectors=[dict(name=p["desc"], active=bool(p["active"])) for p in raw.info["projs"]],
                 reference_action="File reference retained. Average reference projector inactive.",
                 annotation_count=len(raw.annotations), bad_channels=raw.info["bads"], channels=channels,
                 excluded_channels={n:ty for n,ty in zip(raw.ch_names,raw.get_channel_types()) if n not in channels},
                 fitted_ica_components=int(ica.n_components_), excluded_ica=cfg["ica_exclude"],
                 preprocessing="Padded native-rate crops, MNE default zero-phase FIR once, fitted ICA applied once, volts converted to microvolts. No rereference, interpolation, resampling or trial normalization.",
                 config=cfg, notes=notes)
    (out/"preprocessing.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    for note in notes:
        print("WARNING:", note)
    base_ids = np.array([p["trial"]-1 for p in pairs if p["baseline_start_sample"] is not None], int)
    return np.array(trials), t, grid, channels, pairs, np.array(baseline), match, base_ids
