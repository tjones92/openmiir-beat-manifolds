"""OpenMIIR Internal Metronome — Experiment 3C: continuous Cz dynamics.

Uses the saved ICA solution (components 0, 1 excluded), actual audio-onset
markers (1000) after Imperial March listening markers (231), and the manually
synchronized MIDI tempo map. Requires MNE, NumPy, SciPy, Matplotlib, pandas, mido.

Place this script beside P01-raw.fif, P01-ocular-ica.fif, notes.mid, and
P01 S23_Star_Wars Theme.wav (or edit the paths below). The original Experiment
2C CSV is optional but highly recommended for a consistency check.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import mido
import mne
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.signal import stft

# ------------------------ CONFIGURATION ------------------------
ROOT = Path(__file__).resolve().parent
RAW_PATH = ROOT / "data\P01-raw.fif"
ICA_PATH = ROOT / "data\P01-ocular-ica.fif"
MIDI_PATH = ROOT / "notes.mid"
WAV_PATH = ROOT / "audio\P01 S23_Star_Wars Theme.wav"
CHECK_PATH = ROOT / "experiment_2c_beat_pairs.csv"
OUT_DIR = ROOT / "experiment_3c_outputs"

STIM_CHANNEL = "STI 014"
LISTENING_EVENT = 231
AUDIO_ONSET_EVENT = 1000
ICA_EXCLUDE = [0, 1]  # Keep the previously justified exclusion decision
LOW_HZ, HIGH_HZ = 0.5, 30.0  # Match Experiment 2C
PAD_SECONDS = 10.0  # Edge protection for filtering cropped trials
MIDI_TO_WAV_OFFSET = 0.0
FIRST_BEAT, LAST_BEAT = 5, 18
MEASURE_START, MEASURE_END = 0.080, 0.250  # seconds after marker
# ----------------------------------------------------------------


def midi_grid(path, last_beat_plus_one):
    """Map quarter-note indices to seconds using all MIDI tempo events.

    Crucially, allows extrapolation beyond the last MIDI event at beat 18;
    this is needed to locate the halfway control following beat 18.
    """
    mid = mido.MidiFile(path)
    tpq = mid.ticks_per_beat
    tick = 0
    seconds = 0.0
    tempo = 500000  # default: microseconds per quarter note
    changes = [(0, tempo, 0.0)]
    for msg in mido.merge_tracks(mid.tracks):
        delta = int(msg.time)
        seconds += delta * tempo / (tpq * 1_000_000)
        tick += delta
        if msg.type == "set_tempo":
            tempo = msg.tempo
            point = (tick, tempo, seconds)
            if changes[-1][0] == tick:
                changes[-1] = point
            else:
                changes.append(point)

    def at_beat(beat):
        target_tick = beat * tpq
        ix = max(i for i, entry in enumerate(changes)
                 if entry[0] <= target_tick)
        base_tick, current_tempo, base_seconds = changes[ix]
        return base_seconds + ((target_tick - base_tick) * current_tempo
                               / (tpq * 1_000_000))

    return np.array([at_beat(b) + MIDI_TO_WAV_OFFSET
                     for b in range(last_beat_plus_one + 1)])


def audio_onset_samples(raw):
    """Pair each event 231 with the next event 1000 within 200 ms."""
    ev = mne.find_events(raw, stim_channel=STIM_CHANNEL, consecutive=True,
                         shortest_event=1, verbose=False)
    starts = ev[ev[:, 2] == LISTENING_EVENT, 0]
    audio = ev[ev[:, 2] == AUDIO_ONSET_EVENT, 0]
    anchors = []
    for start in starts:
        possible = audio[(audio >= start) &
                         ((audio - start) / raw.info["sfreq"] <= 0.20)]
        if len(possible) == 1:
            anchors.append(int(possible[0]))
        elif len(possible) > 1:
            raise ValueError(f"More than one audio marker near event {start}")
        else:
            print(f"Warning: no nearby audio marker for event sample {start}")
    if len(anchors) != 5:
        raise ValueError(f"Expected 5 listening trials, found {len(anchors)}. "
                         "Inspect events before continuing.")
    if len(set(anchors)) != len(anchors):
        raise ValueError("Duplicate audio anchors found")
    print("Audio onset anchors (absolute recording samples):", anchors)
    return anchors


def cleaned_cz_trial(raw, ica, onset_sample, offsets):
    """Filter a padded trial crop, apply frozen ICA, then sample Cz exactly."""
    sfreq = raw.info["sfreq"]
    onset_time = (onset_sample - raw.first_samp) / sfreq
    t0 = max(0, onset_time + offsets[0] / sfreq - PAD_SECONDS)
    t1 = min(raw.times[-1], onset_time + offsets[-1] / sfreq + PAD_SECONDS)

    # ICA needs every EEG channel used when it was fitted, not just Cz.
    segment = (raw.copy().crop(tmin=t0, tmax=t1)
               .pick(ica.ch_names).load_data())
    segment.filter(l_freq=LOW_HZ, h_freq=HIGH_HZ,
                   picks="eeg", verbose="ERROR")
    ica.apply(segment, exclude=ICA_EXCLUDE, verbose="ERROR")

    indices = onset_sample + offsets - segment.first_samp
    if indices.min() < 0 or indices.max() >= segment.n_times:
        raise RuntimeError("Requested samples fall outside padded crop")
    return segment.get_data(picks=["Cz"])[0, indices] * 1e6  # µV


def add_markers(ax, beat_times, offbeat_times, labels=False):
    for bt in beat_times:
        ax.axvline(bt, color="#2d9b60", alpha=0.32, lw=0.8)
    for ot in offbeat_times:
        ax.axvline(ot, color="#d46f56", alpha=0.24, lw=0.8,
                   linestyle="--")
    if labels:
        for i, bt in enumerate(beat_times):
            ax.text(bt, 1.02, str(FIRST_BEAT + i), fontsize=8,
                    ha="center", color="#287f50",
                    transform=ax.get_xaxis_transform())


def measure(trace, time, marker):
    selected = ((time >= marker + MEASURE_START) &
                (time <= marker + MEASURE_END))
    if not np.any(selected):
        raise ValueError("Measurement window outside the plotted segment")
    return float(trace[selected].mean())


def load_audio_features(path):
    sr, audio = wavfile.read(path)
    if np.issubdtype(audio.dtype, np.integer):
        info = np.iinfo(audio.dtype)
        if info.min == 0:  # unsigned integer audio
            audio = (audio.astype(np.float64) - (info.max + 1) / 2)
            audio = audio / ((info.max + 1) / 2)
        else:
            audio = audio.astype(np.float64) / max(abs(info.min), info.max)
    else:
        audio = audio.astype(np.float64)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    # 30-ms RMS centered on samples, evaluated every ~10 ms.
    rms_win = max(1, round(sr * 0.030))
    hop = max(1, round(sr * 0.010))
    rms_all = np.sqrt(np.maximum(0, uniform_filter1d(
        audio * audio, size=rms_win, mode="nearest")))
    sample_ix = np.arange(0, len(audio), hop)
    rms_time = sample_ix / sr
    rms = rms_all[sample_ix]

    # Log-compressed positive spectral flux, as in Experiment 3A (illustrative).
    _, flux_time, z = stft(audio, fs=sr, nperseg=2048,
                           noverlap=1536, boundary=None, padded=False)
    logmag = np.log1p(100 * np.abs(z))
    flux = np.r_[0, np.maximum(0, np.diff(logmag, axis=1)).sum(axis=0)]
    flux = gaussian_filter1d(flux, sigma=1)
    scale = np.percentile(flux, 99)
    if scale > 0:
        flux = flux / scale
    return rms_time, rms, flux_time, flux


def main():
    for required in (RAW_PATH, ICA_PATH, MIDI_PATH, WAV_PATH):
        if not required.exists():
            raise FileNotFoundError(f"Missing required input: {required}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    grid = midi_grid(MIDI_PATH, LAST_BEAT + 1)
    beat_times = grid[FIRST_BEAT: LAST_BEAT + 1]
    offbeat_times = (grid[FIRST_BEAT: LAST_BEAT + 1] +
                     grid[FIRST_BEAT + 1: LAST_BEAT + 2]) / 2

    # Include the complete measurement windows plus a little visual context.
    left = float(beat_times[0] - 0.30)
    right = float(offbeat_times[-1] + MEASURE_END + 0.20)

    print("MIDI beat times 5, 9, 13, 17, 18 (seconds):",
          np.round(grid[[5, 9, 13, 17, 18]], 4))
    print("Viewing time relative to WAV start:", round(left, 3),
          "to", round(right, 3), "seconds")

    raw = mne.io.read_raw_fif(RAW_PATH, preload=False, verbose="ERROR")
    sfreq = float(raw.info["sfreq"])
    ica = mne.preprocessing.read_ica(ICA_PATH, verbose="ERROR")
    if "Cz" not in ica.ch_names:
        raise ValueError("Cz is not in the fitted ICA channels")
    anchors = audio_onset_samples(raw)

    offsets = np.arange(round(left * sfreq), round(right * sfreq) + 1)
    time = offsets / sfreq
    traces = []
    for i, onset in enumerate(anchors, start=1):
        print(f"Processing listening trial {i}/5 ...")
        traces.append(cleaned_cz_trial(raw, ica, onset, offsets))
    traces = np.asarray(traces)
    mean = traces.mean(axis=0)
    sd = traces.std(axis=0, ddof=1)

    # 1) The genuinely continuous, independently cleaned Cz time series.
    fig, axes = plt.subplots(len(traces), 1, figsize=(15, 10),
                             sharex=True, layout="constrained")
    for i, ax in enumerate(axes):
        ax.plot(time, traces[i], lw=0.9, color="#24669d")
        add_markers(ax, beat_times, offbeat_times)
        ax.axhline(0, color="gray", lw=0.7, ls=":")
        ax.set_ylabel(f"Trial {i+1}\nµV")
        ax.grid(alpha=0.14)
    axes[0].set_title("Experiment 3C — Continuous ICA-cleaned Cz by listening trial\n"
                      "Green = beat; orange dashed = halfway control")
    axes[-1].set_xlabel("Seconds from actual audio onset (event 1000)")
    axes[-1].set_xlim(left, right)
    fig.savefig(OUT_DIR / "experiment_3c_continuous_trials.png", dpi=180)
    plt.show()

    # 2) Trial-average activity, including the spread across repetitions.
    fig, ax = plt.subplots(figsize=(15, 5), layout="constrained")
    for tr in traces:
        ax.plot(time, tr, color="#5f9dc9", alpha=0.25, lw=0.75)
    ax.fill_between(time, mean - sd, mean + sd, color="#9e9e9e",
                    alpha=0.18, label="±1 trial SD (descriptive)")
    ax.plot(time, mean, color="black", lw=2.0, label="Five-trial mean")
    add_markers(ax, beat_times, offbeat_times, labels=True)
    ax.axhline(0, color="gray", lw=0.75, ls="--")
    ax.set_xlim(left, right)
    ax.set_title("Continuous Cz — five trials aligned to actual WAV onset")
    ax.set_xlabel("Seconds from audio onset")
    ax.set_ylabel("Cz voltage (µV; 0.5–30 Hz)")
    ax.grid(alpha=0.16)
    ax.legend(loc="lower left")
    fig.savefig(OUT_DIR / "experiment_3c_trial_mean.png", dpi=180)
    plt.show()

    # 3) Acoustic features and EEG on the same unshifted time axis.
    rms_t, rms, flux_t, flux = load_audio_features(WAV_PATH)
    fig, axes = plt.subplots(3, 1, figsize=(15, 9), sharex=True,
                             layout="constrained")
    axes[0].plot(rms_t, rms, lw=1, color="#3f78b8")
    axes[0].set_ylabel("30-ms audio RMS")
    axes[1].plot(flux_t, flux, lw=1, color="#a36b32")
    axes[1].set_ylabel("Normalized spectral flux")
    axes[2].plot(time, mean, lw=1.5, color="black")
    axes[2].set_ylabel("Mean cleaned Cz (µV)")
    axes[2].set_xlabel("Seconds from WAV start / EEG audio onset")
    for ax in axes:
        add_markers(ax, beat_times, offbeat_times)
        ax.grid(alpha=0.15)
        ax.set_xlim(left, right)
    axes[0].set_title("Acoustics versus continuous Cz (no EEG lag correction)")
    fig.savefig(OUT_DIR / "experiment_3c_audio_eeg_timeline.png", dpi=180)
    plt.show()

    # 4) Recreate the Experiment 2C windows to catch pipeline misalignment.
    rows = []
    for trial, tr in enumerate(traces, start=1):
        for beat_i, bt, ob in zip(range(FIRST_BEAT, LAST_BEAT + 1),
                                  beat_times, offbeat_times):
            bv = measure(tr, time, bt)
            ov = measure(tr, time, ob)
            rows.append({"trial": trial, "beat": beat_i,
                         "recheck_after_beat": bv,
                         "recheck_after_offbeat": ov,
                         "recheck_after_diff": bv - ov})
    check = pd.DataFrame(rows)
    if CHECK_PATH.exists():
        original = pd.read_csv(CHECK_PATH)
        needed = {"trial", "beat", "after_beat", "after_offbeat"}
        if needed.issubset(original.columns):
            original = original[list(needed)].copy()
            check = check.merge(original, on=["trial", "beat"],
                                how="left", validate="one_to_one")
            for suffix in ("beat", "offbeat"):
                check[f"error_{suffix}_uv"] = (
                    check[f"recheck_after_{suffix}"] - check[f"after_{suffix}"])
            vals = check[["error_beat_uv", "error_offbeat_uv"]].abs()
            print("\nExperiment 2C consistency check:")
            print("Median absolute voltage discrepancy (µV):",
                  vals.stack().median().round(3))
            print("Maximum absolute discrepancy (µV):",
                  vals.stack().max().round(3))
            if vals.stack().max() > 0.5:
                print("WARNING: noticeable disagreement with Experiment 2C. "
                      "Check filtering, event alignment, and ICA before "
                      "interpreting timing features.")
        else:
            print("2C CSV column names differ; skipped numerical comparison.")
    else:
        print("Experiment 2C CSV absent: saved fresh measurements only.")
    check.to_csv(OUT_DIR / "experiment_3c_measurement_recheck.csv",
                 index=False)

    # These are exploratory descriptions, NOT a test of neural entrainment.
    print("\nAverage beat-minus-halfbeat difference (µV):",
          round(check["recheck_after_diff"].mean(), 3))
    print("Trial-pair waveform correlations over shown interval:")
    corr = np.corrcoef(traces)
    upper = corr[np.triu_indices(len(traces), k=1)]
    print("Median pairwise correlation:", round(float(np.median(upper)), 3))
    print("Range:", np.round([upper.min(), upper.max()], 3))
    print("\nSaved plots/CSV under", OUT_DIR)
    print("NOTE: 0.5-Hz high-pass attenuates ~0.43-Hz four-beat cycles;")
    print("      the short excerpt and overlapping auditory responses prevent")
    print("      interpreting visual periodicity as neural entrainment.")


if __name__ == "__main__":
    main()
