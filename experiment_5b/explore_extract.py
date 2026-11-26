"""EXPLORATORY (after Phase 2): perception EEG for any OpenMIIR participant, prepared exactly as Phase 1
prepared P01, so the frozen pipeline can be run on other participants.

Per participant:
  1. Ocular ICA with the recipe used for P01 (ICA test 4/5.py): 1-40 Hz copy of the whole recording,
     FastICA, n_components = 0.99, random_state = 97, decim = 4, reject 250 uV, EEG channels minus the
     file's bads. P01's components 0 and 1 were chosen by eye after find_bads_eog; here the excluded
     components are chosen automatically: |r| >= 0.5 with any of EXG1-EXG4 (find_bads_eog scores). That
     reproduces P01's [0, 1]; find_bads_eog's own z > 3 flag would also take component 3 (|r| 0.28),
     which was looked at and kept for P01. `--check` refits P01 and compares with data/P01-ocular-ica.fif.
  2. Perception trials of the 12 stimuli, cleaned and cut exactly as phase1_extract.py (0.5-30 Hz FIR,
     ICA, then 8 Hz low-pass; [audio onset - margin, boundary beat + margin]), using the same hand-mapped
     beat grids. Trials whose padded crop leaves the recording, or whose window contains another event,
     are skipped and listed.

Nothing hashed in phase1/decision_rule.json is read for writing. Outputs: exploratory/ica/<P>-ocular-ica.fif,
exploratory/states/<P>.npz, exploratory/states/<P>_extract.json.

  ..\\.venv\\Scripts\\python.exe explore_extract.py --subject P04
  ..\\.venv\\Scripts\\python.exe explore_extract.py --subject P01 --check
"""
import argparse
import json
import time

import mne
import numpy as np

from extract import Recording
from phase1_extract import grid
from stimuli import HERE, load_config

OPENMIIR_EEG = (HERE / "../../OpenMiir/sstober-openmiir-daf0bbf/eeg/mne").resolve()
OUT = HERE / "exploratory"
EOG = ["EXG1", "EXG2", "EXG3", "EXG4"]
R_MIN = 0.5      # exclude components with |r| >= 0.5 to any EOG channel; reproduces P01's hand choice [0, 1]


def fit_ica(raw_path, out_path):
    ica_raw = mne.io.read_raw_fif(raw_path, preload=False, verbose=False)  # filtered in place (no copy: 7 GB RAM)
    ica_raw.pick(["eeg", "eog"], exclude=[])           # only what the fit and EOG scores use; bads stay marked
    ica_raw.load_data(verbose=False)
    # P09-P14 carry EXG5/EXG6 typed 'eeg' (not scalp); fit on scalp channels only, as for P01-P07
    extra = {c: "misc" for c, t in zip(ica_raw.ch_names, ica_raw.get_channel_types())
             if t == "eeg" and c.upper().startswith(("EXG", "EOG", "REF"))}
    if extra:
        if any(p["active"] for p in ica_raw.info["projs"]):
            raise RuntimeError("active projector: data would change")
        ica_raw.del_proj()                              # inactive avg-ref projector lists EXG5/6; data unchanged
        ica_raw.set_channel_types(extra, verbose=False)
    raw = ica_raw
    ica_raw.set_montage("biosemi64", on_missing="ignore")
    ica_raw.filter(l_freq=1.0, h_freq=40.0, picks="eeg", verbose=False)
    ica = mne.preprocessing.ICA(n_components=0.99, method="fastica", random_state=97, max_iter="auto")
    ica.fit(ica_raw, picks="eeg", decim=4, reject=dict(eeg=250e-6), verbose=False)
    zflag, scores = set(), {}
    for ch in [c for c in EOG if c in ica_raw.ch_names]:
        idx, sc = ica.find_bads_eog(ica_raw, ch_name=ch, verbose=False)
        zflag |= {int(i) for i in idx}
        scores[ch] = np.asarray(sc, float)
    maxr = np.max(np.abs(np.stack(list(scores.values()))), axis=0)
    ica.exclude = [int(i) for i in np.flatnonzero(maxr >= R_MIN)]
    scores = {ch: [round(float(s), 3) for s in sc[:6]] for ch, sc in scores.items()}
    scores["zscore_flagged"] = sorted(zflag)
    scores["max_abs_r_top"] = {int(i): round(float(maxr[i]), 3) for i in np.argsort(-maxr)[:6]}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ica.save(out_path, overwrite=True, verbose=False)
    return ica, dict(n_components=int(ica.n_components_), exclude=ica.exclude, eog_r_first6=scores,
                     bads=raw.info["bads"])


def extract(cfg, out_path, cond=1):
    p1 = cfg["phase1"]
    rec = Recording(cfg)
    fs, raw, pad = rec.fs, rec.raw, round(cfg["padding_s"] * rec.fs)
    margin = round(p1["margin_s"] * fs)
    store, skipped, counts = {}, [], {}
    for sid in p1["stimuli"]:
        g = grid(sid)
        n = round(g[-1] * fs) + 2 * margin + 1
        try:
            table = rec.trials(sid, cond)
        except ValueError as e:
            skipped.append(dict(stimulus=sid, trial=None, reason=f"trial table: {e}"))
            continue
        lp, kept = [], []
        for _, tr in table.iterrows():
            a = int(tr.anchor_sample) - margin
            if tr.next_event_gap_s * fs <= n - margin:
                skipped.append(dict(stimulus=sid, trial=int(tr.trial), reason="next event inside the window"))
                continue
            if a - pad < raw.first_samp or a + n - 1 + pad > raw.last_samp:
                skipped.append(dict(stimulus=sid, trial=int(tr.trial), reason="padded crop leaves the recording"))
                continue
            seg = raw.copy().crop((a - pad - raw.first_samp) / fs, (a + n - 1 + pad - raw.first_samp) / fs)
            seg.pick(rec.channels).load_data(verbose=False)
            seg.filter(*cfg["filter_hz"], picks="eeg", verbose=False)
            rec.ica.apply(seg, exclude=cfg["ica_exclude"], verbose=False)
            low = seg.copy().filter(None, p1["lowpass_hz"], picks="eeg", verbose=False)
            y = low.get_data(start=pad, stop=pad + n, reject_by_annotation="NaN").T * 1e6
            if not np.isfinite(y).all():
                skipped.append(dict(stimulus=sid, trial=int(tr.trial), reason="bad annotation or nonfinite data"))
                continue
            lp.append(y.astype("float32"))
            kept.append(int(tr.trial))
        if len(kept) < 2:
            skipped.append(dict(stimulus=sid, trial=None, reason=f"only {len(kept)} usable trials; stimulus dropped"))
            continue
        store[f"S{sid:02d}_lp"] = np.stack(lp)
        store[f"S{sid:02d}_grid_s"] = g
        store[f"S{sid:02d}_trials"] = np.array(kept)
        counts[sid] = len(kept)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, channels=np.array(rec.channels), fs_hz=fs, margin_s=p1["margin_s"],
             stimuli=np.array(sorted(counts)), **store)
    return counts, skipped


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subject", required=True)
    ap.add_argument("--check", action="store_true", help="P01 only: compare refit ICA and extraction with Phase 1")
    ap.add_argument("--cond", type=int, default=1, choices=[1, 2],
                    help="2 = cued imagination: reuses the participant's saved ICA, writes states/<P>_c2.npz")
    a = ap.parse_args()
    t0 = time.time()
    subj = a.subject
    raw_path = OPENMIIR_EEG / f"{subj}-raw.fif"
    ica_path = OUT / "ica" / f"{subj}-ocular-ica.fif"
    if a.cond == 2:
        info = json.loads((OUT / "states" / f"{subj}_extract.json").read_text())["ica"]
        cfg = load_config()
        cfg.update(subject=subj, raw=str(raw_path), ica=str(ica_path), ica_exclude=info["exclude"])
        counts, skipped = extract(cfg, OUT / "states" / f"{subj}_c2.npz", cond=2)
        rep = dict(subject=subj, condition=2, ica_exclude=info["exclude"], trials=counts,
                   total_trials=int(sum(counts.values())), skipped=skipped, minutes=(time.time() - t0) / 60)
        (OUT / "states" / f"{subj}_c2_extract.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(f"{subj} cond 2: {rep['total_trials']} trials, {len(skipped)} skipped ({rep['minutes']:.1f} min)")
        return
    ica, info = fit_ica(raw_path, ica_path)
    print(f"{subj}: ICA {info['n_components']} components, exclude {info['exclude']} ({time.time() - t0:.0f} s)",
          flush=True)
    report = dict(subject=subj, ica=info)
    if a.check:
        ref = mne.preprocessing.read_ica(HERE / "../data/P01-ocular-ica.fif", verbose=False)
        same = (ref.n_components_ == ica.n_components_ and ref.ch_names == ica.ch_names)
        report["check_ica"] = dict(
            same_shape_and_channels=bool(same),
            max_abs_unmixing_diff=float(np.max(np.abs(ref.unmixing_matrix_ - ica.unmixing_matrix_))) if same else None,
            reference_exclude=[int(i) for i in ref.exclude], refit_exclude=info["exclude"])
        print("check:", report["check_ica"], flush=True)
    cfg = load_config()
    cfg.update(subject=subj, raw=str(raw_path), ica=str(ica_path), ica_exclude=info["exclude"])
    counts, skipped = extract(cfg, OUT / "states" / f"{subj}.npz")
    report.update(trials=counts, total_trials=int(sum(counts.values())), skipped=skipped,
                  minutes=(time.time() - t0) / 60)
    if a.check:
        ph1 = np.load(HERE / "phase1" / "perception_states.npz")
        new = np.load(OUT / "states" / f"{subj}.npz")
        diffs = {k: float(np.max(np.abs(ph1[k] - new[k]))) for k in ph1.files
                 if k.endswith("_lp") and k in new.files and ph1[k].shape == new[k].shape}
        report["check_extraction_max_abs_uv"] = max(diffs.values()) if diffs else None
        print("extraction vs phase1 (max |diff| uV):", report["check_extraction_max_abs_uv"])
    (OUT / "states" / f"{subj}_extract.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{subj}: {report['total_trials']} trials, {len(skipped)} skipped ({report['minutes']:.1f} min)")


if __name__ == "__main__":
    main()
