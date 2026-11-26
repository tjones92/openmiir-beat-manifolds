
from pathlib import Path

import mne
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------
# 1. LOAD DATA AND FIND EVENTS
# ---------------------------------------

project_dir = Path(__file__).resolve().parent
file_path = project_dir / "data" / "P01-raw.fif"

raw = mne.io.read_raw_fif(file_path, preload=False)
sfreq = raw.info["sfreq"]

stim_channels = [
    name for name, kind in zip(
        raw.ch_names, raw.get_channel_types()
    )
    if kind == "stim"
]

if not stim_channels:
    raise RuntimeError("No stimulus channel found.")

events = mne.find_events(
    raw,
    stim_channel=stim_channels[0],
    shortest_event=1
)

# ---------------------------------------
# 2. FIND ALL IMPERIAL MARCH TRIALS
# ---------------------------------------

trial_code = 231
trial_starts = events[events[:, 2] == trial_code]

onset_samples = []

for trial in trial_starts:
    # Find the audio-onset trigger within 250 ms
    candidates = events[
        (events[:, 2] == 1000)
        & (events[:, 0] > trial[0])
        & (events[:, 0] - trial[0] < 0.25 * sfreq)
    ]

    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected one audio onset after sample "
            f"{trial[0]}, found {len(candidates)}"
        )

    onset_samples.append(int(candidates[0, 0]))

print(f"Found {len(onset_samples)} listening trials.")

if not onset_samples:
    raise RuntimeError("No matching trials found.")

# Construct MNE events aligned to audio onset
aligned_events = np.column_stack([
    onset_samples,
    np.zeros(len(onset_samples), dtype=int),
    np.full(len(onset_samples), trial_code, dtype=int)
])

# ---------------------------------------
# 3. FILTER SELECTED EEG CHANNELS
# ---------------------------------------

channels = ["Cz", "Pz", "O1"]

# Load only three channels to reduce memory usage
filtered = raw.copy().pick(channels).load_data()

# Band-pass filter: 0.5–30 Hz
filtered.filter(
    l_freq=0.5,
    h_freq=30.0,
    verbose=False
)

# ---------------------------------------
# 4. EXTRACT ALL LISTENING EPOCHS
# ---------------------------------------

epochs = mne.Epochs(
    filtered,
    events=aligned_events,
    event_id={"Listening": trial_code},
    tmin=-0.5,
    tmax=11.6,
    baseline=None,
    preload=True,
    verbose=False
)

data = epochs.get_data() * 1e6  # Volts -> microvolts
times = epochs.times

print(f"Epochs retained: {len(epochs)}")
print(f"Data shape: {data.shape}")
print(f"Channels: {epochs.ch_names}")

# Average across trials
average = data.mean(axis=0)

# ---------------------------------------
# 5. PLOT INDIVIDUAL TRIALS + AVERAGE
# ---------------------------------------

fig, axes = plt.subplots(
    len(channels),
    1,
    figsize=(14, 9),
    sharex=True,
    constrained_layout=True
)

for ch_idx, ax in enumerate(axes):
    # Plot each individual listening trial
    for trial_idx in range(len(data)):
        ax.plot(
            times,
            data[trial_idx, ch_idx],
            alpha=0.5,
            linewidth=0.8,
            label=f"Trial {trial_idx + 1}"
        )

    # Plot the averaged response
    ax.plot(
        times,
        average[ch_idx],
        color="black",
        linewidth=2,
        label="Average"
    )

    ax.axvline(
        0, color="red", linestyle="--",
        alpha=0.7
    )

    # Approximate beginning of music after cue clicks
    ax.axvline(
        2.0, color="orange",
        linestyle=":", alpha=0.7
    )

    ax.set_ylabel(f"{channels[ch_idx]} (µV)")
    ax.grid(alpha=0.2)

axes[0].legend(loc="upper right", ncol=3)
axes[-1].set_xlabel("Time from audio onset (seconds)")

fig.suptitle(
    "P01 — Imperial March — Five Listening Trials\n"
    "Band-pass: 0.5–30 Hz | Black = Trial Average",
    fontsize=14
)

output = project_dir / "imperial_march_5_trials.png"
plt.savefig(output, dpi=160, bbox_inches="tight")
plt.show()

print(f"Saved plot to: {output}")


# Zoom in on the response to the first cue click

fig, axes = plt.subplots(
    3, 1,
    figsize=(12, 8),
    sharex=True,
    constrained_layout=True
)

for ch_idx, channel in enumerate(channels):
    ax = axes[ch_idx]

    # Individual trials
    for trial in data[:, ch_idx]:
        ax.plot(times, trial, alpha=0.3, linewidth=0.8)

    # Trial average
    ax.plot(
        times,
        average[ch_idx],
        color="black",
        linewidth=2.5
    )

    ax.axvline(0, color="red", linestyle="--")
    ax.set_xlim(-0.5, 1.25)
    ax.set_ylabel(f"{channel} (µV)")
    ax.grid(alpha=0.2)

axes[-1].set_xlabel("Time from first cue click (seconds)")
fig.suptitle("P01 — EEG Response Around First Cue Click")

plt.show()


# ---------------------------------------
# 6. MEASURE TRIAL-TO-TRIAL VARIABILITY
# ---------------------------------------

# Standard deviation across the five trials
# Shape: (channels, time samples)
spread = np.std(data, axis=0, ddof=1)

# Two equal-duration comparison windows
before = (times >= -0.40) & (times < -0.05)
after = (times >= 0.10) & (times < 0.45)

fig, axes = plt.subplots(
    len(channels), 1,
    figsize=(12, 8),
    sharex=True,
    constrained_layout=True
)

for i, channel in enumerate(channels):
    ax = axes[i]

    ax.plot(times, spread[i], linewidth=1.5)
    ax.axvline(0, color="red", linestyle="--")

    ax.set_xlim(-0.5, 0.6)
    ax.set_ylabel(f"{channel}\nSD (µV)")
    ax.grid(alpha=0.25)

    pre_sd = np.mean(spread[i, before])
    post_sd = np.mean(spread[i, after])

    print(f"\n{channel}")
    print(f"  Before click: {pre_sd:.2f} µV")
    print(f"  After click:  {post_sd:.2f} µV")
    print(f"  Ratio:        {post_sd / pre_sd:.2f}x")

axes[-1].set_xlabel("Time from first cue click (s)")
fig.suptitle("Variability Across Five Listening Trials")

plt.savefig(
    "trial_variability.png",
    dpi=160,
    bbox_inches="tight"
)

plt.show()


from scipy.signal import periodogram

# ---------------------------------------
# 7. LOOK FOR BEAT-RELATED FREQUENCIES
# ---------------------------------------

beat_bpm = 104
beat_hz = beat_bpm / 60

# Approximate music-only segment:
# Exclude the opening cue clicks.
music_window = (times >= 2.3) & (times <= 10.8)

music_data = data[:, :, music_window]

# Compute PSD separately for each trial and channel.
# data shape: trials x channels x time
freqs, psd = periodogram(
    music_data,
    fs=sfreq,
    window="hann",
    detrend="linear",
    scaling="density",
    axis=-1
)

# Average power spectra, NOT the EEG waveforms.
mean_psd = psd.mean(axis=0)

# Focus on musically relevant low frequencies
display = (freqs >= 0.6) & (freqs <= 6.0)

fig, axes = plt.subplots(
    len(channels), 1,
    figsize=(12, 9),
    sharex=True,
    constrained_layout=True
)

for ch_idx, channel in enumerate(channels):
    ax = axes[ch_idx]

    # Individual trial spectra
    for trial_idx in range(len(data)):
        ax.semilogy(
            freqs[display],
            psd[trial_idx, ch_idx, display],
            alpha=0.25,
            linewidth=1
        )

    # Average spectrum
    ax.semilogy(
        freqs[display],
        mean_psd[ch_idx, display],
        color="black",
        linewidth=2,
        label="Mean spectrum"
    )

    # Our known musical rhythm
    ax.axvline(
        beat_hz,
        color="red",
        linestyle="--",
        linewidth=2,
        label="104 BPM beat"
    )

    # Half-time and double-time
    ax.axvline(
        beat_hz / 2,
        color="orange",
        linestyle=":",
        label="Half-time"
    )

    ax.axvline(
        beat_hz * 2,
        color="green",
        linestyle=":",
        label="Double-time"
    )

    ax.set_ylabel(f"{channel}\nµV²/Hz")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)

axes[-1].set_xlabel("Frequency (Hz)")

fig.suptitle(
    "P01 — Imperial March\n"
    "EEG Power Spectrum During Music"
)

plt.savefig(
    "imperial_march_beat_spectrum.png",
    dpi=160,
    bbox_inches="tight"
)

print(
    f"Frequency resolution: "
    f"{freqs[1] - freqs[0]:.3f} Hz"
)

plt.show()


# ---------------------------------------
# 8. ALIGN MANUALLY CHARTED MIDI BEATS
# ---------------------------------------

import mido
from scipy.io import wavfile

midi_path = project_dir / "notes.mid"
wav_path = (
    project_dir / "audio" / "P01 S23_Star_Wars Theme.wav"
)

midi = mido.MidiFile(str(midi_path))

# Read all tempo changes and their absolute MIDI ticks
tempo_events = []
absolute_tick = 0

for msg in mido.merge_tracks(midi.tracks):
    absolute_tick += msg.time

    if msg.type == "set_tempo":
        tempo_events.append((absolute_tick, msg.tempo))

# Convert MIDI ticks to elapsed seconds.
# This integrates the tempo map piece by piece.
def tick_to_seconds(target_tick):
    seconds = 0.0
    previous_tick = 0
    current_tempo = 500000  # Default: 120 BPM

    for change_tick, new_tempo in tempo_events:
        if change_tick > target_tick:
            break

        seconds += mido.tick2second(
            change_tick - previous_tick,
            midi.ticks_per_beat,
            current_tempo
        )

        previous_tick = change_tick
        current_tempo = new_tempo

    seconds += mido.tick2second(
        target_tick - previous_tick,
        midi.ticks_per_beat,
        current_tempo
    )

    return seconds

# Calculate quarter-note beat positions.
# We extend beyond the last tempo event because the
# final tempo continues until another change.
beat_numbers = np.arange(40)

beat_times = np.array([
    tick_to_seconds(int(n * midi.ticks_per_beat))
    for n in beat_numbers
])

# Use zero only if MIDI t=0 corresponds to WAV t=0.
# Adjust if the MIDI chart has a different audio offset.
midi_to_wav_offset = 0.0

beat_times += midi_to_wav_offset

# Keep beats within the extracted EEG epoch
beat_times = beat_times[
    (beat_times >= times[0]) &
    (beat_times <= times[-1])
]

print("\nMIDI BEAT TIMES")
for i, t in enumerate(beat_times):
    print(f"Beat {i+1:2d}: {t:.4f} seconds")

# ---------------------------------------
# 9. VISUALIZE AUDIO + EEG + BEAT GRID
# ---------------------------------------

has_audio = wav_path.exists()
n_rows = len(channels) + int(has_audio)

fig, axes = plt.subplots(
    n_rows, 1,
    figsize=(15, 10),
    sharex=True,
    constrained_layout=True
)

axes = np.atleast_1d(axes)

row_offset = 0

if has_audio:
    sr, wav = wavfile.read(wav_path)

    if wav.ndim == 2:
        wav = wav.mean(axis=1)

    # Downsample for visualization only
    stride = max(1, sr // 1000)
    audio_times = np.arange(0, len(wav), stride) / sr

    axes[0].plot(
        audio_times,
        wav[::stride],
        color="gray",
        linewidth=0.7
    )
    axes[0].set_ylabel("Audio")
    row_offset = 1
else:
    print("WAV not found; plotting EEG only.")

for i, channel in enumerate(channels):
    ax = axes[i + row_offset]
    ax.plot(times, average[i], color="black", linewidth=1)
    ax.set_ylabel(f"{channel} (µV)")
    ax.grid(alpha=0.2)

# Draw manually mapped beats on every panel
for ax in axes:
    for t in beat_times:
        ax.axvline(
            t,
            color="green",
            alpha=0.35,
            linewidth=1
        )

    ax.axvline(
        0,
        color="red",
        linestyle="--",
        label="EEG audio marker"
    )

axes[-1].set_xlim(0, times[-1])
axes[-1].set_xlabel(
    "Seconds relative to EEG audio marker"
)

fig.suptitle(
    "P01 — S23 Imperial March\n"
    "Manually Mapped MIDI Beats + EEG"
)

plt.savefig(
    project_dir / "midi_eeg_alignment.png",
    dpi=160,
    bbox_inches="tight"
)

plt.show()
