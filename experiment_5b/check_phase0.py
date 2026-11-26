"""Phase 0 checks: 5A regression, event audit, and extraction of every condition-1/2 trial.

1. extract(S23, condition 1) must equal the 5A states.npz EEG to floating-point precision.
2. Every perception (1) and cued-imagery (2) trial of every stimulus with a beat grid must extract
   over the full cue+song window with no bad annotations and no intervening events.
"""
import json

import numpy as np
import pandas as pd

from extract import Recording, event_audit
from stimuli import HERE, load_config, metadata, resolve


def main():
    cfg = load_config()
    rec = Recording(cfg)
    meta = metadata(cfg)
    report = {}

    audit = event_audit(rec)
    audit.to_csv(HERE / "event_audit.csv", index=False)
    report["event_audit"] = {int(c): dict(trials=int(len(g)), anchor=g.anchor_event.iloc[0],
                                          follow_gap_s=[round(float(g.follow_gap_s.min()), 4), round(float(g.follow_gap_s.max()), 4)])
                             for c, g in audit.groupby("condition")}

    ref = np.load(resolve(cfg, cfg["reference_states_5a"]), allow_pickle=False)
    x, t, table = rec.extract(23, 1, ref["eeg_uv"].shape[1])
    same_ch = list(map(str, ref["channels"])) == rec.channels
    err = float(np.abs(x - ref["eeg_uv"]).max())
    anchors = (table.anchor_sample.values == ref["audio_sample"]).all()
    report["regression_5a"] = dict(max_abs_diff_uv=err, channels_identical=same_ch, anchors_identical=bool(anchors))
    print(f"5A regression: max |diff| {err:.2e} uV, channels identical {same_ch}, anchors identical {anchors}")
    if err > 1e-6 or not same_ch or not anchors:
        raise SystemExit("Generic extractor does not reproduce 5A")

    grids = pd.read_csv(HERE / "beat_grids" / "grid_audit.csv").set_index("stimulus")
    rows = []
    for sid in sorted(meta):
        n = int(np.ceil(grids.loc[sid, "wav_s"] * rec.fs))
        for cond in (1, 2):
            try:
                data, _, tab = rec.extract(sid, cond, n)
                rows.append(dict(stimulus=sid, condition=cond, trials=len(tab), samples=n, ok=True,
                                 rms_uv=float(np.sqrt(np.mean(data ** 2))), min_next_event_gap_s=float(tab.next_event_gap_s.min()),
                                 note=""))
            except ValueError as exc:
                rows.append(dict(stimulus=sid, condition=cond, trials=np.nan, samples=n, ok=False, rms_uv=np.nan,
                                 min_next_event_gap_s=np.nan, note=str(exc)))
            print(rows[-1], flush=True)
    windows = pd.DataFrame(rows)
    windows.to_csv(HERE / "extraction_check.csv", index=False)
    report["extraction"] = dict(windows=len(windows), ok=int(windows.ok.sum()))
    (HERE / "phase0_checks.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
