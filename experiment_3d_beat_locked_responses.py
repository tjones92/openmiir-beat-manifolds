"""OpenMIIR — Internal Metronome — Experiment 3D.

Beat- and half-beat-locked continuous Cz event-related waveforms,
local phase/timing controls, and descriptive acoustic lag correlations.

DATA/DEPENDENCIES
-----------------
Put this file in the SAME folder as `experiment_3c_continuous_cz.py`.
Experiment 3D reuses its frozen preprocessing and accurate MIDI mapping:
  * P01-raw.fif
  * P01-ocular-ica.fif
  * notes.mid
  * P01 S23_Star_Wars Theme.wav
  * experiment_2c_beat_pairs.csv (optional consistency check)

Run: python experiment_3d_beat_locked_responses.py

Environment: mne, numpy, scipy, pandas, matplotlib, mido

No new ICA fit; excludes only ICA components 0 and 1. Uses 0.5–30 Hz,
actual audio-onset event 1000, beats 5–18, no epoch baseline correction.

INTERPRETATION
--------------
The 14 beat positions and 5 repetitions are DEPENDENT observations from
one participant and one repeating excerpt. Timing shifts and lag scans are
exploratory controls, not calibrated tests or evidence of entrainment.
An evoked response can result from acoustic onsets, overlapping sounds,
metrical expectations, or some combination.
"""
from pathlib import Path
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import mne

# Reuse EXACTLY the processing and beat mapping from our validated 3C script.
try:
    import experiment_3c_continuous_cz as exp3c
except ImportError as exc:
    raise SystemExit(
        "Please place experiment_3d_beat_locked_responses.py beside "
        "experiment_3c_continuous_cz.py, and install its dependencies."
    ) from exc

# ======================== CONFIG ==============================
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "experiment_3d_outputs"
FIRST_BEAT, LAST_BEAT = 5, 18
EPOCH_TMIN, EPOCH_TMAX = -0.200, 0.400    # seconds relative to an event
MEASURE_START, MEASURE_END = 0.080, 0.250
# Shifts move BOTH musical beat and half-beat measurement markers together.
# Here shifts are fractions of each local musical beat interval.
PHASE_SHIFTS = np.array([-0.25, -0.1875, -0.125, -0.0625,
                         0.0, 0.0625, 0.125, 0.1875, 0.25])
ACOUSTIC_LAGS_MS = np.arange(0, 351, 10)  # auditory feature LEADS EEG
SHOW_PLOTS = True    # set False to save files without popping up windows
# ==============================================================


def check_inputs():
    files = [exp3c.RAW_PATH, exp3c.ICA_PATH, exp3c.MIDI_PATH,
             exp3c.WAV_PATH]
    missing = [str(p) for p in files if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing Experiment 3C input files:\n" +
                                "\n".join(missing))
    if exp3c.ICA_EXCLUDE != [0, 1] or (exp3c.LOW_HZ, exp3c.HIGH_HZ) != (0.5, 30.0):
        raise ValueError("Experiment 3C's frozen ICA/filter parameters changed. "
                         "Inspect them before using Experiment 3D.")
    if exp3c.MIDI_TO_WAV_OFFSET != 0.0:
        raise ValueError("Check changed MIDI/WAV alignment before continuing")
    OUT.mkdir(parents=True, exist_ok=True)


def save(fig, filename):
    fig.savefig(OUT / filename, dpi=180, bbox_inches="tight")
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)


def interp_epochs(traces, time, centers, lags):
    """Events as 3D matrix: trial × musical position × time relative to event.

    Use linear interpolation on the continuous EEG, not shifting EEG relative
    to the audio. Epochs MAY overlap; this is a visualization, not independent
    event counting. Requires requested samples to lie in the preloaded trace.
    """
    centers = np.asarray(centers, dtype=float)
    required = centers[:, None] + lags[None, :]
    if required.min() < time[0] or required.max() > time[-1]:
        raise RuntimeError("The continuous trial crop does not cover all epochs")
    return np.asarray([
        np.asarray([np.interp(t, time, tr) for t in required])
        for tr in traces
    ])


def measure_windows(traces, time, beat_centers, offbeat_centers):
    """Keep Experiment 3C's 80–250 ms unbaselined window measurement."""
    n_trials = len(traces)
    n_beats = len(beat_centers)
    beat_v = np.empty((n_trials, n_beats))
    offbeat_v = np.empty((n_trials, n_beats))
    for trial_i, tr in enumerate(traces):
        for bi, (beat, off) in enumerate(zip(beat_centers, offbeat_centers)):
            beat_v[trial_i, bi] = exp3c.measure(tr, time, beat)
            offbeat_v[trial_i, bi] = exp3c.measure(tr, time, off)
    return beat_v, offbeat_v


def trial_summary(beat_v, offbeat_v):
    rows = []
    for i in range(beat_v.shape[0]):
        rows.append({
            "trial": i + 1,
            "mean_beat_uv": beat_v[i].mean(),
            "mean_halfbeat_uv": offbeat_v[i].mean(),
            "difference_uv": (beat_v[i] - offbeat_v[i]).mean(),
            "positive_positions": int(((beat_v[i] - offbeat_v[i]) > 0).sum())
        })
    return pd.DataFrame(rows)


def plot_event_waveforms(beat_epochs, off_epochs, lag_s):
    beat_trials = beat_epochs.mean(axis=1)  # 5 trial means, each from 14 beats
    off_trials = off_epochs.mean(axis=1)
    diff_trials = beat_trials - off_trials
    grand_b, grand_o = beat_trials.mean(axis=0), off_trials.mean(axis=0)
    grand_d = diff_trials.mean(axis=0)
    sd_b = beat_trials.std(axis=0, ddof=1)
    sd_o = off_trials.std(axis=0, ddof=1)
    sd_d = diff_trials.std(axis=0, ddof=1)

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True,
                             layout="constrained")
    ax = axes[0]
    ax.plot(lag_s * 1000, grand_b, lw=2.3, color="#2677ae", label="Beat")
    ax.plot(lag_s * 1000, grand_o, lw=2.3, color="#c57940", label="Half-beat")
    ax.fill_between(lag_s * 1000, grand_b - sd_b, grand_b + sd_b,
                    color="#2677ae", alpha=0.13)
    ax.fill_between(lag_s * 1000, grand_o - sd_o, grand_o + sd_o,
                    color="#c57940", alpha=0.13)
    ax.set_ylabel("Unbaselined Cz (µV)")
    ax.set_title("Event-locked Cz (5 trial means; shaded ±1 trial SD)")
    ax.legend()
    ax = axes[1]
    ax.plot(lag_s * 1000, grand_d, color="black", lw=2.2,
            label="Beat minus half-beat")
    ax.fill_between(lag_s * 1000, grand_d - sd_d, grand_d + sd_d,
                    color="gray", alpha=0.17)
    ax.axhline(0, color="gray", ls="--", lw=1)
    ax.set_ylabel("Signed difference (µV)")
    ax.set_title("Difference waveform; *not* a direct entrainment measure")
    ax.set_xlabel("Time from each marker (ms)")
    for a in axes:
        a.axvline(0, color="gray", ls=":", lw=1)
        a.axvspan(MEASURE_START * 1000, MEASURE_END * 1000,
                  color="#83b98b", alpha=0.16,
                  label="Original 80–250 ms window")
        a.grid(alpha=0.15)
    save(fig, "experiment_3d_event_locked_grand_average.png")

    fig, axes = plt.subplots(5, 1, figsize=(11, 12), sharex=True,
                             layout="constrained")
    for i, ax in enumerate(axes):
        ax.plot(lag_s * 1000, beat_trials[i], color="#2677ae",
                lw=1.6, label="Beat")
        ax.plot(lag_s * 1000, off_trials[i], color="#c57940",
                lw=1.6, label="Half-beat")
        ax.plot(lag_s * 1000, diff_trials[i], color="black",
                lw=1.5, label="Difference")
        ax.axvline(0, color="gray", ls=":", lw=0.8)
        ax.axhline(0, color="gray", ls="--", lw=0.8)
        ax.axvspan(MEASURE_START * 1000, MEASURE_END * 1000,
                   color="#83b98b", alpha=0.12)
        ax.set_ylabel(f"Trial {i+1}\nµV")
        ax.grid(alpha=0.13)
    axes[0].legend(loc="upper right", ncol=3, fontsize=9)
    axes[0].set_title("Per-trial event-locked mean Cz: 14 positions per trial")
    axes[-1].set_xlabel("Time from marker (ms)")
    save(fig, "experiment_3d_event_locked_by_trial.png")

    # Average within each beat index across the 5 trials, not across beat indices.
    position_diff = (beat_epochs - off_epochs).mean(axis=0)
    scale = np.nanpercentile(np.abs(position_diff), 97)
    scale = float(scale) if scale > 0 else 1.0
    fig, ax = plt.subplots(figsize=(12, 6), layout="constrained")
    im = ax.imshow(position_diff, origin="lower", aspect="auto",
                   cmap="RdBu_r", vmin=-scale, vmax=scale,
                   extent=[lag_s[0]*1000, lag_s[-1]*1000,
                           FIRST_BEAT - 0.5, LAST_BEAT + 0.5])
    ax.set_yticks(np.arange(FIRST_BEAT, LAST_BEAT + 1))
    ax.axvline(0, ls=":", color="black", alpha=.65, lw=1)
    ax.axvline(MEASURE_START*1000, ls="--", color="black", alpha=.6)
    ax.axvline(MEASURE_END*1000, ls="--", color="black", alpha=.6)
    ax.set_title("Beat − half-beat waveform by musical position (mean of 5 trials)")
    ax.set_xlabel("Time relative to each marker (ms)")
    ax.set_ylabel("Musical beat index")
    fig.colorbar(im, ax=ax, label="Signed Cz difference (µV)")
    save(fig, "experiment_3d_beat_position_heatmap.png")

    return beat_trials, off_trials, diff_trials


def plot_phase_controls(traces, time, beats, halfbeats, intervals):
    shifted = []
    for phase in PHASE_SHIFTS:
        shifted_beats = beats + phase * intervals
        shifted_offbeats = halfbeats + phase * intervals
        bv, ov = measure_windows(traces, time, shifted_beats, shifted_offbeats)
        shifted.append((bv - ov).mean(axis=1))  # each of 5 trials
    curves = np.asarray(shifted).T
    avg = curves.mean(axis=0)
    sd = curves.std(axis=0, ddof=1)
    results = pd.DataFrame({
        "phase_shift_beats": PHASE_SHIFTS,
        "mean_difference_uv": avg,
        "trial_sd_uv": sd
    })
    for i in range(curves.shape[0]):
        results[f"trial_{i+1}_uv"] = curves[i]
    results.to_csv(OUT / "experiment_3d_phase_shift_controls.csv", index=False)
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    x = 100 * PHASE_SHIFTS
    for tr_i, curve in enumerate(curves):
        ax.plot(x, curve, lw=1, alpha=.5, marker=".",
                label=f"Trial {tr_i+1}")
    ax.plot(x, avg, lw=3, color="black", marker="o",
            label="Five-trial mean")
    ax.fill_between(x, avg - sd, avg + sd, color="gray", alpha=.15)
    ax.axvline(0, color="#2c8b57", lw=1.5, ls="--",
               label="Actual MIDI timing")
    ax.axhline(0, color="gray", lw=.8, ls=":")
    ax.set_xlabel("Shift of BOTH beat & half-beat markers (% of local beat)")
    ax.set_ylabel("Mean beat-minus-half-beat voltage (µV)")
    ax.set_title("Timing sensitivity, not a permutation null distribution")
    ax.grid(alpha=.17)
    ax.legend(loc="best", fontsize=8, ncol=2)
    save(fig, "experiment_3d_timing_shift_sensitivity.png")
    return results


def safe_corr(a, b):
    """Pearson correlation if both series have nonzero variance."""
    good = np.isfinite(a) & np.isfinite(b)
    if good.sum() < 100:
        return np.nan
    x, y = a[good], b[good]
    if x.std() < 1e-12 or y.std() < 1e-12:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def plot_audio_lags(traces, time, view_start, view_stop):
    # Reuses exactly the Experiment 3C acoustic feature definitions.
    rms_t, rms, flux_t, flux = exp3c.load_audio_features(exp3c.WAV_PATH)
    mask = (time >= view_start) & (time <= view_stop)
    eeg = traces[:, mask]
    eeg_t = time[mask]
    results = []
    for feature, feature_t, feature_v in [
        ("RMS", rms_t, rms),
        ("spectral_flux", flux_t, flux)
    ]:
        for lag_ms in ACOUSTIC_LAGS_MS:
            # Positive lag: audio precedes EEG by lag_ms milliseconds.
            earlier = eeg_t - lag_ms / 1000
            a = np.interp(earlier, feature_t, feature_v,
                          left=np.nan, right=np.nan)
            trial_rs = [safe_corr(tr, a) for tr in eeg]
            # Also correlate the average waveform to describe stimulus-locked
            # similarity; *not* an independent validation of the five trials.
            mean_r = safe_corr(eeg.mean(axis=0), a)
            results.append({
                "feature": feature,
                "audio_leads_eeg_ms": lag_ms,
                "r_with_mean_eeg": mean_r,
                "mean_trial_r": float(np.nanmean(trial_rs)),
                **{f"trial_{i+1}_r": r for i, r in enumerate(trial_rs)}
            })
    result = pd.DataFrame(results)
    result.to_csv(OUT / "experiment_3d_audio_lag_correlations.csv", index=False)
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True,
                             layout="constrained")
    for ax, feature in zip(axes, ["RMS", "spectral_flux"]):
        block = result[result.feature == feature]
        x = block.audio_leads_eeg_ms.to_numpy()
        for i in range(5):
            ax.plot(x, block[f"trial_{i+1}_r"], lw=1, alpha=.38)
        ax.plot(x, block["mean_trial_r"], lw=2.2, color="#24689b",
                label="Mean within-trial correlation")
        ax.plot(x, block["r_with_mean_eeg"], lw=2.2, color="black",
                label="Correlation with averaged Cz")
        ax.axhline(0, color="gray", ls="--", lw=1)
        ax.set_ylabel("Pearson r")
        ax.set_title(feature.replace("_", " ").upper())
        ax.grid(alpha=.15)
        ax.legend(fontsize=9)
    axes[-1].set_xlabel("Time acoustic feature leads Cz (ms)")
    fig.suptitle("Exploratory acoustic/Cz lag associations (not predictive)")
    save(fig, "experiment_3d_acoustic_lag_correlations.png")

    print("\nACOUSTIC LAG SCAN (descriptive, not significance tests):")
    for feature in ["RMS", "spectral_flux"]:
        block = result[result.feature == feature]
        best = block.iloc[np.nanargmax(np.abs(block.r_with_mean_eeg.to_numpy()))]
        print(f"  {feature:14s}: largest |r| with mean Cz = "
              f"{best.r_with_mean_eeg:+.3f} at lag "
              f"{int(best.audio_leads_eeg_ms)} ms")
    print("  CAUTION: Maximum selected after scanning 36 lags;"
          " it is not an out-of-sample result.")
    return result


def main():
    check_inputs()
    grid = exp3c.midi_grid(exp3c.MIDI_PATH, LAST_BEAT + 1)
    beats = grid[FIRST_BEAT:LAST_BEAT+1]
    next_beats = grid[FIRST_BEAT+1:LAST_BEAT+2]
    intervals = next_beats - beats
    halfbeats = (beats + next_beats) / 2
    if not np.all(intervals > 0):
        raise ValueError("Non-increasing MIDI beat grid")
    print("MIDI beat times (s):", np.round(beats, 4))
    print("Local beat intervals (s):", np.round(intervals, 4))
    print("Half-beat 18 (s):", round(halfbeats[-1], 4))

    # Include padding for the most extreme timing-shift measurement window
    # and the epoch around both actual beat and half-beat markers.
    max_timing_shift = float(np.max(np.abs(PHASE_SHIFTS)) * np.max(intervals))
    left = float(beats[0] + EPOCH_TMIN - max_timing_shift - .04)
    right = float(halfbeats[-1] + EPOCH_TMAX + max_timing_shift + .04)

    print("\nReading raw EEG and frozen ICA...")
    raw = mne.io.read_raw_fif(exp3c.RAW_PATH, preload=False, verbose="ERROR")
    sfreq = float(raw.info["sfreq"])
    ica = mne.preprocessing.read_ica(exp3c.ICA_PATH, verbose="ERROR")
    if "Cz" not in ica.ch_names:
        raise ValueError("Cz not found in ICA channels")
    anchors = exp3c.audio_onset_samples(raw)
    offsets = np.arange(round(left*sfreq), round(right*sfreq)+1)
    time = offsets / sfreq
    traces = np.asarray([
        exp3c.cleaned_cz_trial(raw, ica, onset, offsets)
        for onset in anchors
    ])
    print("Cleaned traces:", traces.shape,
          "(trials × samples), EEG Hz:", sfreq)

    # Original scalar measurement consistency; baseline correction deliberately OFF.
    bv, ov = measure_windows(traces, time, beats, halfbeats)
    checks = []
    for tr in range(len(anchors)):
        for j, beat in enumerate(range(FIRST_BEAT, LAST_BEAT+1)):
            checks.append({"trial":tr+1, "beat":beat,
                           "after_beat_3d":bv[tr,j],
                           "after_offbeat_3d":ov[tr,j],
                           "after_diff_3d":bv[tr,j]-ov[tr,j]})
    check_df = pd.DataFrame(checks)
    if exp3c.CHECK_PATH.exists():
        original = pd.read_csv(exp3c.CHECK_PATH)
        required = {"trial","beat","after_beat","after_offbeat"}
        if required.issubset(original.columns):
            check_df = check_df.merge(original[list(required)],
                                      on=["trial","beat"], how="left",
                                      validate="one_to_one")
            errors = np.concatenate([
                (check_df["after_beat_3d"] - check_df["after_beat"]).abs(),
                (check_df["after_offbeat_3d"] - check_df["after_offbeat"]).abs()
            ])
            if np.all(np.isnan(errors)):
                raise ValueError("The 2C comparison has no matched trial/beat pairs")
            print("Experiment 2C agreement: median |error| =",
                  round(float(np.nanmedian(errors)), 3), "µV; max =",
                  round(float(np.nanmax(errors)), 3), "µV")
            if np.nanmax(errors) > .5:
                print("WARNING: pipeline agreement >0.5 µV! "
                      "Do not interpret timing results until checked.")
        else:
            print("2C CSV found without expected columns; comparison skipped")
    check_df.to_csv(OUT / "experiment_3d_2c_consistency.csv", index=False)

    summary = trial_summary(bv, ov)
    summary.to_csv(OUT / "experiment_3d_trial_summary.csv", index=False)
    print("\nUNBASELINED BEAT MINUS HALF-BEAT 80–250 ms (µV)")
    print(summary.round(3).to_string(index=False))
    print("Grand mean difference:", round(float((bv-ov).mean()), 3), "µV")

    lag_samples = np.arange(round(EPOCH_TMIN*sfreq),
                            round(EPOCH_TMAX*sfreq)+1)
    lag_s = lag_samples / sfreq
    beat_epochs = interp_epochs(traces, time, beats, lag_s)
    off_epochs = interp_epochs(traces, time, halfbeats, lag_s)
    # Save one row per trial / musical position / latency as compact NPZ to
    # allow transparent follow-up without re-running MNE each time.
    np.savez_compressed(
        OUT / "experiment_3d_epoch_arrays.npz",
        beat_epochs_uv=beat_epochs,
        halfbeat_epochs_uv=off_epochs,
        latency_s=lag_s,
        trial_ids=np.arange(1, len(anchors)+1),
        beat_indices=np.arange(FIRST_BEAT, LAST_BEAT+1),
        beat_times_s=beats,
        halfbeat_times_s=halfbeats
    )
    print("\nCreating event-locked figures...")
    plot_event_waveforms(beat_epochs, off_epochs, lag_s)
    print("Creating local time-shift sensitivity figure...")
    phase_results = plot_phase_controls(traces, time, beats,
                                        halfbeats, intervals)
    print("\nTIMING SHIFT CONTROL (fraction of beat):")
    print(phase_results[["phase_shift_beats", "mean_difference_uv"]]
          .round(3).to_string(index=False))
    print("\nCreating descriptive acoustic-lag figures...")
    plot_audio_lags(traces, time, view_start=float(beats[0]),
                    view_stop=float(halfbeats[-1] + MEASURE_END))

    print("\nFinished. Outputs:", OUT.resolve())
    print("METHOD NOTE: Overlapping epochs, one participant, 5 repeats of "
          "one excerpt. No independent participant-level inferential p-values.")
    print("METHOD NOTE: The 0.5-Hz high-pass attenuates a ~0.43-Hz "
          "four-beat component; this script is not a direct entrainment test.")


if __name__ == "__main__":
    main()
