
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mido

from scipy.io import wavfile
from scipy.signal import stft
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.stats import spearmanr

# ===========================================
# EXPERIMENT 3A — ACOUSTIC ONSETS VS EEG
# ===========================================

WAV_FILE = "audio\P01 S23_Star_Wars Theme.wav"
MIDI_FILE = "notes.mid"
EEG_CSV = "experiment_2c_beat_pairs.csv"

FIRST_BEAT = 5
LAST_BEAT = 18

# Previously established WAV/MIDI alignment.
MIDI_TO_WAV_OFFSET = 0.0

# Local search window around each beat/control.
ONSET_RADIUS = 0.075  # +/- 75 milliseconds

# -------------------------------------------
# 1. Load audio
# -------------------------------------------

sr, pcm = wavfile.read(WAV_FILE)

if np.issubdtype(pcm.dtype, np.integer):
    info = np.iinfo(pcm.dtype)
    if info.min == 0:
        audio = (pcm.astype(float) - info.max / 2) / (info.max / 2)
    else:
        audio = pcm.astype(float) / max(abs(info.min), info.max)
else:
    audio = pcm.astype(float)

if audio.ndim == 2:
    audio = audio.mean(axis=1)

duration = len(audio) / sr

print(f"Audio sample rate: {sr} Hz")
print(f"Duration: {duration:.3f} s")

# -------------------------------------------
# 2. Reconstruct MIDI tempo map
# -------------------------------------------

midi = mido.MidiFile(MIDI_FILE)
ticks_per_beat = midi.ticks_per_beat

tempo_changes = []
absolute_tick = 0

for msg in midi.merged_track:
    absolute_tick += msg.time
    if msg.type == "set_tempo":
        tempo_changes.append(
            (absolute_tick, msg.tempo)
        )


def ticks_to_seconds(target_tick):
    elapsed = 0.0
    previous_tick = 0
    tempo = 500000

    for tick, new_tempo in tempo_changes:
        if tick > target_tick:
            break

        elapsed += mido.tick2second(
            tick - previous_tick,
            ticks_per_beat,
            tempo
        )
        previous_tick = tick
        tempo = new_tempo

    elapsed += mido.tick2second(
        target_tick - previous_tick,
        ticks_per_beat,
        tempo
    )
    return elapsed


beats = np.arange(FIRST_BEAT, LAST_BEAT + 1)

# Include the following beat for the final
# half-beat control.
all_beat_times = np.array([
    ticks_to_seconds(i * ticks_per_beat)
    + MIDI_TO_WAV_OFFSET
    for i in range(LAST_BEAT + 2)
])

beat_times = all_beat_times[beats]

offbeat_times = (
    all_beat_times[beats]
    + all_beat_times[beats + 1]
) / 2

if offbeat_times[-1] + ONSET_RADIUS >= duration:
    raise ValueError(
        "Audio ends before the final offbeat window."
    )

# -------------------------------------------
# 3. RMS amplitude: short-term sound strength
# -------------------------------------------

rms_window = max(1, int(sr * 0.030))

rms = np.sqrt(
    np.maximum(
        uniform_filter1d(
            audio ** 2,
            size=rms_window
        ),
        0
    )
)

# Downsample RMS for plotting and measurements.
hop = 512
rms_times = np.arange(0, len(audio), hop) / sr
rms_values = rms[::hop]

# -------------------------------------------
# 4. Spectral flux: acoustic onset strength
# -------------------------------------------

frequencies, flux_times, spectrum = stft(
    audio,
    fs=sr,
    window="hann",
    nperseg=2048,
    noverlap=1536,
    boundary="zeros",
    padded=True
)

magnitude = np.abs(spectrum)

# Log compression reduces domination by
# the strongest spectral components.
log_magnitude = np.log1p(100 * magnitude)

# Keep only positive spectral changes.
positive_changes = np.maximum(
    np.diff(
        log_magnitude,
        axis=1,
        prepend=log_magnitude[:, :1]
    ),
    0
)

flux = positive_changes.mean(axis=0)

# Light smoothing across neighboring frames.
flux = gaussian_filter1d(flux, sigma=1)

# Normalize for visualization, not EEG units.
scale = np.percentile(flux, 99)
if scale > 0:
    flux = flux / scale

# -------------------------------------------
# 5. Measure audio features near MIDI events
# -------------------------------------------

def local_onset_strength(time):
    mask = (
        (flux_times >= time - ONSET_RADIUS)
        & (flux_times <= time + ONSET_RADIUS)
    )

    if not mask.any():
        raise ValueError(f"No onset data near {time:.3f}s")

    return float(flux[mask].max())


def local_rms(time):
    mask = (
        (rms_times >= time)
        & (rms_times < time + 0.150)
    )
    return float(rms_values[mask].mean())


records = []

for beat, bt, ot in zip(
    beats, beat_times, offbeat_times
):
    beat_onset = local_onset_strength(bt)
    offbeat_onset = local_onset_strength(ot)

    records.append({
        "beat": beat,
        "beat_time": bt,
        "offbeat_time": ot,
        "beat_onset": beat_onset,
        "offbeat_onset": offbeat_onset,
        "onset_diff": beat_onset - offbeat_onset,
        "beat_rms": local_rms(bt),
        "offbeat_rms": local_rms(ot)
    })

acoustic = pd.DataFrame(records)

# -------------------------------------------
# 6. Load our ICA-cleaned EEG results
# -------------------------------------------

eeg = pd.read_csv(EEG_CSV)

required = {"trial", "beat", "after_diff"}
assert required.issubset(eeg.columns)

eeg = eeg[
    eeg["beat"].between(FIRST_BEAT, LAST_BEAT)
]

assert len(eeg) == 70
assert eeg.groupby("beat")["trial"].nunique().eq(5).all()

# Five repetitions of each musical position.
eeg_summary = eeg.groupby("beat").agg(
    eeg_mean=("after_diff", "mean"),
    eeg_median=("after_diff", "median")
).reset_index()

combined = acoustic.merge(
    eeg_summary,
    on="beat",
    validate="one_to_one"
)

print("\n=== ACOUSTIC AND EEG COMPARISON ===")
print(
    combined[
        [
            "beat", "beat_onset", "offbeat_onset",
            "onset_diff", "eeg_mean", "eeg_median"
        ]
    ].round(3).to_string(index=False)
)

print("\nMean acoustic onset difference:",
      round(combined["onset_diff"].mean(), 3))

print("Beats with stronger onset than offbeat:",
      int((combined["onset_diff"] > 0).sum()),
      "of 14")

rho_mean, _ = spearmanr(
    combined["onset_diff"],
    combined["eeg_mean"]
)

rho_median, _ = spearmanr(
    combined["onset_diff"],
    combined["eeg_median"]
)

print(f"\nExploratory Spearman rho (EEG mean): {rho_mean:+.3f}")
print(f"Exploratory Spearman rho (EEG median): {rho_median:+.3f}")

# -------------------------------------------
# 7. Plot acoustic features and MIDI alignment
# -------------------------------------------

fig, axes = plt.subplots(
    2, 1, figsize=(13, 7), sharex=True
)

axes[0].plot(
    rms_times, rms_values, linewidth=1
)
axes[0].set_ylabel("RMS amplitude")
axes[0].set_title("Imperial March — Audio and Musical Beat Grid")

axes[1].plot(
    flux_times, flux, linewidth=1
)
axes[1].set_ylabel("Spectral flux (normalized)")
axes[1].set_xlabel("Time from WAV start (s)")

for ax in axes:
    for i, t in enumerate(beat_times):
        ax.axvline(
            t, color="green", alpha=0.35,
            label="Musical beat" if i == 0 else None
        )
    for i, t in enumerate(offbeat_times):
        ax.axvline(
            t, color="red", linestyle="--",
            alpha=0.25,
            label="Half-beat" if i == 0 else None
        )

axes[1].legend()
axes[1].set_xlim(
    beat_times[0] - 0.3,
    offbeat_times[-1] + 0.3
)

fig.tight_layout()
fig.savefig("experiment_3a_audio_alignment.png", dpi=150)

# -------------------------------------------
# 8. Plot EEG vs acoustic onset differences
# -------------------------------------------

fig2, ax = plt.subplots(figsize=(9, 6))

ax.scatter(
    combined["onset_diff"],
    combined["eeg_mean"],
    s=65
)

for _, r in combined.iterrows():
    ax.annotate(
        str(int(r["beat"])),
        (r["onset_diff"], r["eeg_mean"]),
        xytext=(5, 5),
        textcoords="offset points"
    )

ax.axhline(0, color="gray", linestyle="--")
ax.axvline(0, color="gray", linestyle="--")

ax.set(
    title="Acoustic Onset vs Cleaned Cz Beat Response",
    xlabel="Beat − offbeat spectral flux (normalized)",
    ylabel="Beat − offbeat Cz voltage (µV)"
)

ax.grid(alpha=0.2)
fig2.tight_layout()
fig2.savefig("experiment_3a_audio_eeg_scatter.png", dpi=150)

# -------------------------------------------
# 9. Plot beat-level acoustic and EEG patterns
# -------------------------------------------

fig3, axes3 = plt.subplots(
    2, 1, figsize=(11, 7), sharex=True
)

axes3[0].plot(
    combined["beat"], combined["onset_diff"], "o-"
)
axes3[0].axhline(0, color="gray", linestyle="--")
axes3[0].set_ylabel("Acoustic onset difference")

axes3[1].plot(
    combined["beat"], combined["eeg_mean"], "o-"
)
axes3[1].axhline(0, color="gray", linestyle="--")
axes3[1].set(
    xlabel="Musical beat index",
    ylabel="Cleaned Cz difference (µV)"
)

axes3[0].set_title(
    "Acoustic vs EEG Differences by Musical Beat"
)

fig3.tight_layout()
fig3.savefig("experiment_3a_beat_patterns.png", dpi=150)

combined.to_csv(
    "experiment_3a_audio_vs_eeg.csv",
    index=False
)

plt.show()
print("\nExperiment 3A complete.")
