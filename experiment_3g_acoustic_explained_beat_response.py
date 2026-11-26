"""Internal Metronome — Experiment 3G: acoustic-predicted vs residual beat response.

NO MODEL FITTING. This script uses the *held-out music-time* rich-acoustic
predictions saved by Experiment 3F, not its in-sample fit or its rich+beat model.

For each of five trials and MIDI beats 5–18:
  D_obs  = mean[observed Cz at beat + 80..250 ms]
           - mean[observed Cz at half-beat + 80..250 ms]
  D_pred = identical difference, computed from 3F rich-acoustic OOF prediction
  D_res  = identical difference, computed from observed - predicted

Because the same exact samples are used, D_obs = D_pred + D_res (up to rounding).
An unexplained residual is NOT automatically neural rhythm prediction;
unmodeled sound features, imperfect models, noise and artifacts remain.

The 3F predictions are at 100 Hz. The original 2C EEG analysis was computed at
higher sample rate: numerical agreement will be approximate, not identical.
This analysis uses one participant, one stimulus repeated five times. Do not
interpret the 70 beat pairs as independent participants. Trials and music
positions are dependent. No p-values or claims of entrainment.

Inputs (default paths beside this script):
  experiment_3f_outputs/experiment_3f_oof_predictions.csv
  notes.mid                      (synchronized tempo map)
  experiment_2c_beat_pairs.csv   (optional original-data comparison)

Run:
  python experiment_3g_acoustic_explained_beat_response.py
or:
  python experiment_3g_acoustic_explained_beat_response.py --predictions PATH --midi PATH

Requires: numpy pandas matplotlib mido. No raw FIF, ICA rerun, GPU, or Colab.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mido
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
FIRST_BEAT, LAST_BEAT = 5, 18
WINDOW_START_S, WINDOW_END_S = .080, .250
EXPECTED_TRIALS = 5
EXPECTED_FS = 100.0
FOLDS = 4             # As in Experiment 3E / 3F
EPOCH_LAGS = np.arange(-.200, .4001, .010)


def midi_grid(path: Path, last_beat: int) -> np.ndarray:
    """Replicates Experiment 3C's MIDI tempo-map seconds, including extrapolation.

    The manual MIDI->WAV offset was frozen at 0.0 s in previous experiments.
    """
    mid = mido.MidiFile(str(path))
    tpq = mid.ticks_per_beat
    tick = 0
    seconds = 0.0
    tempo = 500000
    changes = [(0, tempo, 0.0)]
    for msg in mido.merge_tracks(mid.tracks):
        delta = int(msg.time)
        seconds += delta * tempo / (tpq * 1_000_000)
        tick += delta
        if msg.type == "set_tempo":
            point = (tick, msg.tempo, seconds)
            if changes[-1][0] == tick:
                changes[-1] = point
            else:
                changes.append(point)
            tempo = msg.tempo

    def at_beat(i):
        target_tick = int(i * tpq)
        possible = [c for c in changes if c[0] <= target_tick]
        if not possible:
            raise ValueError(f"No MIDI tempo exists for beat {i}")
        base_tick, base_tempo, base_s = possible[-1]
        return base_s + ((target_tick - base_tick) * base_tempo /
                         (tpq * 1_000_000))

    return np.asarray([at_beat(i) for i in range(last_beat + 1)], dtype=float)


def load_predictions(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}\nRun Experiment 3F first and keep its "
            "experiment_3f_oof_predictions.csv output."
        )
    src = pd.read_csv(path)
    needed = {"trial", "time_s", "cz_uv", "oof_rich_uv"}
    missing = sorted(needed - set(src.columns))
    if missing:
        raise ValueError(f"3F OOF CSV missing {missing}. Found {list(src.columns)}")
    data = src[["trial", "time_s", "cz_uv", "oof_rich_uv"]].copy()
    for key in data.columns:
        data[key] = pd.to_numeric(data[key], errors="raise")
    if not np.isfinite(data.to_numpy(dtype=float)).all():
        raise ValueError("Missing or nonfinite observed/OOF prediction values")
    if not np.all(data["trial"].astype(int) == data["trial"]):
        raise ValueError("Trial numbers must be integers")
    data["trial"] = data["trial"].astype(int)
    data = data.sort_values(["trial", "time_s"]).reset_index(drop=True)
    trials = sorted(data.trial.unique())
    if trials != list(range(1, EXPECTED_TRIALS + 1)):
        raise ValueError(f"Expected trials 1–5, found {trials}")
    if data.duplicated(["trial", "time_s"]).any():
        raise ValueError("Duplicate trial/time samples")

    arrays = []
    ref_t = None
    for trial in trials:
        part = data[data.trial == trial]
        t = part.time_s.to_numpy()
        if ref_t is None:
            ref_t = t
        elif len(t) != len(ref_t) or not np.allclose(t, ref_t, atol=1e-8, rtol=0):
            raise ValueError("Trial time grids differ; do not silently align")
        arrays.append(part[["cz_uv", "oof_rich_uv"]].to_numpy())
    dt = np.diff(ref_t)
    if not (np.all(dt > 0) and np.allclose(dt, 1 / EXPECTED_FS, atol=1e-7)):
        raise ValueError("Expected regular 100-Hz 3F time grid")
    obs = np.stack([arr[:, 0] for arr in arrays])
    pred = np.stack([arr[:, 1] for arr in arrays])
    residual = obs - pred
    return ref_t, obs, pred, residual


def window_indices(t, marker):
    # Exact same 100-Hz samples for observed, predicted and residual signals.
    # Small tolerance only protects floating-point representation of boundaries.
    sel = np.flatnonzero((t >= marker + WINDOW_START_S - 1e-9) &
                         (t <= marker + WINDOW_END_S + 1e-9))
    if not 15 <= len(sel) <= 19:
        raise RuntimeError(
            f"Expected 15–19 samples in 80–250 ms window at marker "
            f"{marker:.4f}s, found {len(sel)}; check 3F time coverage."
        )
    return sel


def measure_pairs(t, obs, pred, residual, beat_grid):
    beat_times = beat_grid[FIRST_BEAT:LAST_BEAT + 1]
    next_times = beat_grid[FIRST_BEAT + 1:LAST_BEAT + 2]
    half_times = (beat_times + next_times) / 2
    if not np.all(np.diff(beat_times) > 0):
        raise ValueError("MIDI beat times are non-increasing")
    # The time-mask folds are defined on the sample timeline in 3E/3F.
    edges = np.linspace(t[0], t[-1] + 1e-8, FOLDS + 1)
    fold_of_sample = np.minimum(np.searchsorted(edges, t, side="right") - 1,
                                FOLDS - 1)

    rows = []
    for j, (beat, half) in enumerate(zip(beat_times, half_times)):
        bi = window_indices(t, beat)
        hi = window_indices(t, half)
        all_idx = np.r_[bi, hi]
        fold_ids = np.unique(fold_of_sample[all_idx])
        for i in range(len(obs)):
            rec = {
                "trial": i + 1, "beat": FIRST_BEAT + j,
                "beat_time_s": beat, "halfbeat_time_s": half,
                "n_beat_samples": len(bi), "n_halfbeat_samples": len(hi),
                "within_single_oof_fold": len(fold_ids) == 1,
                "folds_touched": ";".join(str(int(f+1)) for f in fold_ids),
            }
            for name, trace in (("observed", obs[i]),
                                ("predicted", pred[i]),
                                ("residual", residual[i])):
                b = float(np.mean(trace[bi]))
                h = float(np.mean(trace[hi]))
                rec[name + "_beat_uv"] = b
                rec[name + "_halfbeat_uv"] = h
                rec[name + "_difference_uv"] = b - h
            rec["identity_error_uv"] = (
                rec["observed_difference_uv"]
                - rec["predicted_difference_uv"]
                - rec["residual_difference_uv"])
            rows.append(rec)
    pairs = pd.DataFrame(rows)
    if len(pairs) != EXPECTED_TRIALS * (LAST_BEAT-FIRST_BEAT+1):
        raise AssertionError("Expected 70 trial/beat pairs")
    if pairs.identity_error_uv.abs().max() > 1e-10:
        raise AssertionError("Observed != predicted + residual: numerical mismatch")
    return pairs


def summarize_pairs(pairs, by):
    dcols = [f"{name}_difference_uv" for name in ("observed", "predicted", "residual")]
    summary = pairs.groupby(by)[dcols].mean().reset_index()
    if isinstance(by, str) and by == "trial":
        counts = pairs.groupby("trial").agg(
            n_positive_observed=("observed_difference_uv", lambda x: int((x > 0).sum())),
            n_positive_predicted=("predicted_difference_uv", lambda x: int((x > 0).sum())),
            n_positive_residual=("residual_difference_uv", lambda x: int((x > 0).sum()))
        ).reset_index()
        summary = summary.merge(counts, on="trial")
    return summary


def plot_components(trials, grand, path):
    labels = [f"Trial {int(x)}" for x in trials.trial] + ["Overall"]
    obs = list(trials.observed_difference_uv) + [grand["observed"]]
    pred = list(trials.predicted_difference_uv) + [grand["predicted"]]
    res = list(trials.residual_difference_uv) + [grand["residual"]]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    w = .25
    ax.bar(x-w, obs, width=w, label="Observed", color="#293d53")
    ax.bar(x, pred, width=w, label="OOF rich-acoustic prediction", color="#318f88")
    ax.bar(x+w, res, width=w, label="Residual (observed − prediction)", color="#cb8c49")
    ax.axhline(0, color="gray", linewidth=.8)
    ax.set_xticks(x, labels)
    ax.set_ylabel("80–250 ms beat − half-beat mean (µV)")
    ax.set_title("Experiment 3G — Original Cz effect decomposed by trial")
    ax.legend(loc="best", fontsize=9)
    ax.grid(axis="y", alpha=.2)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plot_beat_positions(by_beat, path):
    fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
    colors = {"observed": "#293d53", "predicted": "#318f88", "residual": "#cb8c49"}
    for name in colors:
        ax.plot(by_beat.beat, by_beat[f"{name}_difference_uv"],
                marker="o", lw=1.8, color=colors[name], label=name.title())
    ax.axhline(0, color="gray", ls="--", lw=.8)
    ax.set_xticks(range(FIRST_BEAT, LAST_BEAT+1))
    ax.set_xlabel("Musical beat position")
    ax.set_ylabel("Beat − half-beat voltage (µV; 5-trial mean)")
    ax.set_title("Experiment 3G — Which musical positions are acoustically modeled?")
    ax.legend()
    ax.grid(alpha=.2)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def event_waveforms(t, obs, pred, residual, beat_grid, path, csv_path):
    """Epoch-average waveforms with explicit missing-edge handling.

    Uses interpolation solely for illustrative temporal curves; all primary
    80–250-ms contrast statistics are from actual 100-Hz samples above.
    """
    beat_times = beat_grid[FIRST_BEAT:LAST_BEAT+1]
    half_times = (beat_times + beat_grid[FIRST_BEAT+1:LAST_BEAT+2]) / 2
    pooled = {}
    for name, data in (("observed", obs), ("predicted", pred),
                       ("residual", residual)):
        epoch_diffs = []
        for trace in data:
            for bt, ht in zip(beat_times, half_times):
                beat_targets = bt + EPOCH_LAGS
                half_targets = ht + EPOCH_LAGS
                beat_s = np.interp(beat_targets, t, trace, left=np.nan, right=np.nan)
                half_s = np.interp(half_targets, t, trace, left=np.nan, right=np.nan)
                epoch_diffs.append(beat_s - half_s)
        a = np.array(epoch_diffs)
        valid = np.isfinite(a)
        n = np.sum(valid, axis=0)
        mean = np.divide(np.nansum(a, axis=0), n, out=np.full(n.shape, np.nan, float),
                         where=n > 0)
        pooled[name] = (mean, n)
    wf = pd.DataFrame({"lag_ms": EPOCH_LAGS * 1000,
                       **{name + "_difference_uv": pooled[name][0] for name in pooled},
                       "n_pairs_available": pooled["observed"][1]})
    wf.to_csv(csv_path, index=False)
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    for name, color in (("observed", "#293d53"),
                        ("predicted", "#318f88"),
                        ("residual", "#cb8c49")):
        ax.plot(wf.lag_ms, wf[name + "_difference_uv"], label=name.title(),
                color=color, lw=2)
    ax.axvspan(80, 250, color="#8dbd9c", alpha=.14,
               label="Original 80–250 ms window")
    ax.axvline(0, color="gray", ls=":", lw=1)
    ax.axhline(0, color="gray", ls="--", lw=.8)
    ax.set_title("Beat − half-beat event-locked difference: observed / predicted / residual")
    ax.set_xlabel("Time from each musical beat or half-beat marker (ms)")
    ax.set_ylabel("Signed Cz voltage difference (µV)")
    ax.legend()
    ax.grid(alpha=.2)
    fig.savefig(path, dpi=170)
    plt.close(fig)
    print(f"Event-waveform coverage: {int(wf.n_pairs_available.min())}–"
          f"{int(wf.n_pairs_available.max())} of 70 pairs per lag "
          "(edge coverage varies; 80–250 ms primary analysis unchanged).")


def compare_original(pairs, original_csv):
    if not original_csv.exists():
        print("Original 2C CSV not present: skipping per-pair reproducibility check.")
        return
    original = pd.read_csv(original_csv)
    required = {"trial", "beat", "after_beat", "after_offbeat"}
    if not required.issubset(original):
        print("Original 2C CSV has different columns; reproducibility check skipped.")
        return
    merged = pairs.merge(original[list(required)], on=["trial", "beat"], how="inner")
    if len(merged) != len(pairs):
        print(f"WARNING: Only {len(merged)}/{len(pairs)} pairs matched 2C!")
    errors = np.r_[merged.observed_beat_uv - merged.after_beat,
                   merged.observed_halfbeat_uv - merged.after_offbeat]
    print("Agreement with 2C at original higher sample rate (absolute errors):")
    print(f"  Median: {np.median(np.abs(errors)):.3f} µV; "
          f"maximum: {np.max(np.abs(errors)):.3f} µV")
    if np.median(np.abs(errors)) > .25:
        print("WARNING: Larger than expected 2C discrepancy; check timing/filters/CSV.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", type=Path,
                   default=ROOT / "experiment_3f_outputs" / "experiment_3f_oof_predictions.csv")
    p.add_argument("--midi", type=Path, default=ROOT / "notes.mid")
    p.add_argument("--original-2c", type=Path, default=ROOT / "experiment_2c_beat_pairs.csv")
    p.add_argument("--output-dir", type=Path, default=ROOT / "experiment_3g_outputs")
    args = p.parse_args()
    if not args.midi.exists():
        raise FileNotFoundError(f"MIDI file missing: {args.midi}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    t, obs, pred, resid = load_predictions(args.predictions)
    beat_grid = midi_grid(args.midi, LAST_BEAT + 1)
    if abs(beat_grid[5] - 2.895) > .025 or abs(beat_grid[18] - 10.385) > .025:
        raise RuntimeError("MIDI timings do not match validated Experiment 3C mapping")

    print("Experiment 3G — decomposing the original Cz beat-phase contrast")
    print("Source: saved out-of-fold RICH-ACOUSTIC 3F predictions (no fitting)")
    print(f"5 trials × {len(t)} samples; time {t[0]:.3f}–{t[-1]:.3f} s")
    print("Cz at 100 Hz, same 80–250 ms event windows for all three signals")
    pairs = measure_pairs(t, obs, pred, resid, beat_grid)
    trial_summary = summarize_pairs(pairs, "trial")
    beat_summary = summarize_pairs(pairs, "beat")
    all_means = {key: float(pairs[key + "_difference_uv"].mean())
                 for key in ("observed", "predicted", "residual")}

    pairs.to_csv(args.output_dir / "experiment_3g_pair_decomposition.csv", index=False)
    trial_summary.to_csv(args.output_dir / "experiment_3g_trial_summary.csv", index=False)
    beat_summary.to_csv(args.output_dir / "experiment_3g_beat_summary.csv", index=False)
    pd.DataFrame([all_means]).to_csv(args.output_dir / "experiment_3g_grand_summary.csv", index=False)

    print("\n=== ORIGINAL EFFECT: OBSERVED = ACOUSTIC PREDICTION + RESIDUAL ===")
    print(f"Observed:               {all_means['observed']:+.4f} µV")
    print(f"Predicted by rich audio: {all_means['predicted']:+.4f} µV")
    print(f"Residual:               {all_means['residual']:+.4f} µV")
    if abs(all_means["observed"]) > .1:
        print(f"Signed predicted / observed ratio: "
              f"{all_means['predicted']/all_means['observed']:.3f} "
              "(NOT a causal 'percent explained')")
    print("\n=== BY LISTENING TRIAL (µV) ===")
    print(trial_summary.round(3).to_string(index=False))
    print("\n=== BY MUSICAL BEAT (five-trial means, µV) ===")
    print(beat_summary.round(3).to_string(index=False))

    fold_safe = pairs[pairs.within_single_oof_fold]
    print(f"\nFold-boundary diagnostic: {len(fold_safe)}/{len(pairs)} pairs have "
          "both windows wholly within one out-of-fold time block")
    if not fold_safe.empty:
        print("Fold-contained subset (descriptive sensitivity, not random sample):")
        print(fold_safe[["observed_difference_uv", "predicted_difference_uv",
                         "residual_difference_uv"]].mean().round(4).to_string())

    compare_original(pairs, args.original_2c)
    if abs(all_means["observed"] - 1.678) > .25:
        print("WARNING: observed 3G effect differs >0.25 µV from established 2C "
              "+1.678 µV. Inspect MIDI alignment and 3F time/prediction input.")

    plot_components(trial_summary, all_means,
                    args.output_dir / "experiment_3g_decomposition_by_trial.png")
    plot_beat_positions(beat_summary,
                        args.output_dir / "experiment_3g_decomposition_by_beat.png")
    event_waveforms(t, obs, pred, resid, beat_grid,
                    args.output_dir / "experiment_3g_event_locked_decomposition.png",
                    args.output_dir / "experiment_3g_event_locked_waveforms.csv")
    print("\nAll outputs:", args.output_dir.resolve())
    print("IMPORTANT: This model's residual is NOT a measure of internal metronome activity.")
    print("One P01 song, repeated 5 times; CV held out portions of the SAME song.")
    print("Predictions are out-of-fold by sample, but epochs near fold edges can "
          "span multiple models.")
    print("Zero-phase filtering and unmodeled acoustic features remain limitations.")


if __name__ == "__main__":
    main()
