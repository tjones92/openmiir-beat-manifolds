"""Experiment 5B Phase 0: stimulus- and condition-generic EEG extraction (5A preprocessing).

Conditions (OpenMIIR presentation script and event timing in P01):
  1 perception        trigger stim*10+1, then code 1000 (audio onset) ~12 ms later. Anchor = 1000.
  2 cued imagination  trigger stim*10+2, then 1000 at the cue-click onset. Anchor = 1000.
                      Only the cue is played; the music is imagined after it.
  3 uncued imagery    trigger stim*10+3 at the fixation cross; 1111 marks the noise burst that
                      ends the trial (song length + overhead later). Anchor = trigger.
  4 uncued imagery,   trigger stim*10+4 at the fixation cross (block 2, followed by a correctness
    block 2           key press); 2001 follows 80-86 ms later. Anchor = trigger.
Conditions 3 and 4 have no external timing: beat phase there is not anchored to anything.

Preprocessing is exactly 5A's: padded native-rate crop, MNE default zero-phase FIR (0.5-30 Hz),
the fitted ocular ICA with components 0 and 1 removed, file reference kept, microvolts.
"""
import sys

import mne
import numpy as np
import pandas as pd

from stimuli import HERE, load_config, resolve

sys.path.insert(0, str(HERE.parent / "experiment_5a"))
from project_timing import read_events  # noqa: E402

FOLLOW = {1: (1000, 0.0, 0.2), 2: (1000, 0.0, 0.2), 3: (1111, 5.0, 30.0), 4: (2001, 0.0, 0.2)}


class Recording:
    def __init__(self, cfg):
        self.cfg = cfg
        self.raw = mne.io.read_raw_fif(resolve(cfg, cfg["raw"]), preload=False, verbose=False)
        self.ica = mne.preprocessing.read_ica(resolve(cfg, cfg["ica"]), verbose=False)
        self.fs = float(self.raw.info["sfreq"])
        self.events = read_events(self.raw)
        self.channels = [self.raw.ch_names[i] for i in mne.pick_types(self.raw.info, eeg=True, exclude="bads")
                         if not self.raw.ch_names[i].upper().startswith(("EXG", "EOG", "REF"))]
        if set(self.channels) != set(self.ica.ch_names):
            raise ValueError("Scalp channels differ from the ICA channel set")
        if sorted(map(int, self.ica.exclude)) != cfg["ica_exclude"]:
            raise ValueError("ICA exclusion list differs from config")

    def trials(self, sid, cond):
        """One row per trial: trigger, anchor, the paired follow-up event, and the next other event."""
        code, (follow, lo, hi) = 10 * sid + cond, FOLLOW[cond]
        ev, rows = self.events, []
        for i in np.flatnonzero(ev[:, 2] == code):
            if i + 1 >= len(ev) or int(ev[i + 1, 2]) != follow:
                raise ValueError(f"S{sid:02d} cond {cond}: trigger at {ev[i, 0]} not followed by {follow}")
            gap = (ev[i + 1, 0] - ev[i, 0]) / self.fs
            if not lo <= gap <= hi:
                raise ValueError(f"S{sid:02d} cond {cond}: {follow} after {gap:.3f} s (expected {lo}-{hi} s)")
            anchor = int(ev[i + 1, 0]) if follow == 1000 else int(ev[i, 0])
            later = ev[(ev[:, 0] > anchor) & (ev[:, 2] != follow)]
            rows.append(dict(stimulus=sid, condition=cond, trigger_sample=int(ev[i, 0]), anchor_sample=anchor,
                             anchor_event="audio onset 1000" if follow == 1000 else f"trigger {code}",
                             follow_code=follow, follow_gap_s=gap,
                             next_event_code=int(later[0, 2]) if len(later) else -1,
                             next_event_gap_s=(later[0, 0] - anchor) / self.fs if len(later) else np.inf))
        frame = pd.DataFrame(rows)
        frame.insert(2, "trial", np.arange(1, len(frame) + 1))
        return frame

    def extract(self, sid, cond, n_samples, allow_overlap=False):
        """Cleaned EEG (trials x n_samples x channels, uV) from each anchor, plus the trial table."""
        cfg, raw, fs = self.cfg, self.raw, self.fs
        table = self.trials(sid, cond)
        pad = round(cfg["padding_s"] * fs)
        out = []
        for _, tr in table.iterrows():
            a = int(tr.anchor_sample)
            if not allow_overlap and tr.next_event_gap_s * fs <= n_samples:
                raise ValueError(f"S{sid:02d} cond {cond} trial {tr.trial}: next event inside the window")
            if a - pad < raw.first_samp or a + n_samples - 1 + pad > raw.last_samp:
                raise ValueError("Padded window exceeds the recording")
            seg = raw.copy().crop((a - pad - raw.first_samp) / fs, (a + n_samples - 1 + pad - raw.first_samp) / fs)
            seg.pick(self.channels).load_data(verbose=False)
            seg.filter(*cfg["filter_hz"], picks="eeg", verbose=False)
            self.ica.apply(seg, exclude=cfg["ica_exclude"], verbose=False)
            x = seg.get_data(start=pad, stop=pad + n_samples, reject_by_annotation="NaN").T * 1e6
            if not np.isfinite(x).all():
                raise ValueError(f"S{sid:02d} cond {cond} trial {tr.trial}: bad annotation or nonfinite data")
            out.append(x)
        return np.stack(out), np.arange(n_samples) / fs, table


def event_audit(rec):
    """Every trial of every stimulus and condition, with its anchors and neighbours."""
    sids = sorted({int(c) // 10 for c in rec.events[:, 2] if c < 1000})
    return pd.concat([rec.trials(s, c) for s in sids for c in (1, 2, 3, 4)], ignore_index=True)


if __name__ == "__main__":
    rec = Recording(load_config())
    audit = event_audit(rec)
    audit.to_csv(HERE / "event_audit.csv", index=False)
    print(audit.groupby("condition").agg(trials=("trial", "size"), follow_gap_min=("follow_gap_s", "min"),
                                         follow_gap_max=("follow_gap_s", "max"),
                                         next_gap_min=("next_event_gap_s", "min")).round(3))
