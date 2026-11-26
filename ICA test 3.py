
import numpy as np
import pandas as pd
import mido
import mne
import matplotlib.pyplot as plt
import mne
from mne.preprocessing import ICA
mne.viz.set_browser_backend('qt')
from scipy.io import wavfile

# --------------------------------------------------
# 1. Settings
# --------------------------------------------------

EEG_PATH = "data\P01-raw.fif"
MIDI_PATH = "notes.mid"
WAV_PATH = "audio\P01 S23_Star_Wars Theme.wav"

CHANNELS = ["Cz", "Pz", "O1"]
TMIN = -0.2
TMAX = 0.4

# Exclude the four opening clicks (beats 0-3)
# and the first musical onset (beat 4).
FIRST_BEAT = 5

# --------------------------------------------------
# 2. Convert MIDI quarter notes into seconds
# --------------------------------------------------

midi = mido.MidiFile(MIDI_PATH)
tempo_changes = []
absolute_tick = 0

for msg in mido.merge_tracks(midi.tracks):
    absolute_tick += msg.time
    if msg.type == "set_tempo":
        tempo_changes.append((absolute_tick, msg.tempo))


def tick_to_seconds(target):
    seconds = 0.0
    previous_tick = 0
    tempo = 500_000  # MIDI default, microseconds/beat

    for change_tick, new_tempo in tempo_changes:
        if change_tick > target:
            break

        seconds += mido.tick2second(
            change_tick - previous_tick,
            midi.ticks_per_beat,
            tempo
        )

        previous_tick = change_tick
        tempo = new_tempo

    seconds += mido.tick2second(
        target - previous_tick,
        midi.ticks_per_beat,
        tempo
    )

    return seconds


# Generate more beats than needed, extrapolating
# the final MIDI tempo.
beats = np.array([
    tick_to_seconds(i * midi.ticks_per_beat)
    for i in range(64)
])

wav_fs, audio = wavfile.read(WAV_PATH)
audio_duration = len(audio) / wav_fs

# The control occurs halfway to the next beat.
true_candidates = beats[:-1]
shift_candidates = (beats[:-1] + beats[1:]) / 2
beat_ids = np.arange(len(true_candidates))

# Require both epochs to fit inside the WAV.
valid = (
    (beat_ids >= FIRST_BEAT)
    & (true_candidates + TMAX < audio_duration)
    & (shift_candidates + TMAX < audio_duration)
)

true_times = true_candidates[valid]
shift_times = shift_candidates[valid]
beat_ids = beat_ids[valid]

print("WAV duration:", round(audio_duration, 3), "s")
print("Musical beats retained:", len(true_times))
print("First beat:", round(true_times[0], 3), "s")

# --------------------------------------------------
# 3. Find the five listening-trial audio markers
# --------------------------------------------------

raw = mne.io.read_raw_fif(EEG_PATH, preload=True)

events = mne.find_events(
    raw,
    consecutive=True,
    shortest_event=1
)

trial_markers = events[events[:, 2] == 231, 0]
audio_markers = events[events[:, 2] == 1000, 0]

sfreq = raw.info["sfreq"]
anchors = []

for trial_start in trial_markers:
    candidates = audio_markers[
        (audio_markers >= trial_start)
        & (audio_markers - trial_start < 0.1 * sfreq)
    ]

    if len(candidates) != 1:
        raise ValueError("Audio marker pairing is ambiguous.")

    anchors.append(int(candidates[0]))

if len(anchors) != 5:
    raise ValueError(f"Expected 5 trials, found {len(anchors)}")

delays_ms = (
    np.array(anchors) - trial_markers
) / sfreq * 1000

print("Audio trigger delays (ms):", delays_ms)

# Filter EEG, but preserve the original event timing.
eeg = raw.copy().filter(
    l_freq=0.5,
    h_freq=30.0,
    picks="eeg"
)

# --------------------------------------------------
# 4. Create beat and shifted-beat events
# --------------------------------------------------

rows = []
metadata = []

for trial_idx, anchor in enumerate(anchors):
    for beat_idx, real_t, shift_t in zip(
        beat_ids, true_times, shift_times
    ):
        for code, time_s, condition in [
            (1, real_t, "beat"),
            (2, shift_t, "offbeat")
        ]:
            sample = anchor + int(round(time_s * sfreq))
            rows.append([sample, 0, code])

            metadata.append({
                "trial": trial_idx,
                "beat_idx": int(beat_idx),
                "condition": condition
            })

rows = np.array(rows, dtype=int)

# MNE requires events in chronological order.
order = np.argsort(rows[:, 0])
rows = rows[order]
metadata = pd.DataFrame(metadata).iloc[
    order
].reset_index(drop=True)

epochs = mne.Epochs(
    eeg,
    rows,
    event_id={"beat": 1, "offbeat": 2},
    tmin=TMIN,
    tmax=TMAX,
    baseline=None,
    picks=CHANNELS,
    metadata=metadata,
    reject_by_annotation=True,
    preload=True
)

# Keep only pairs where both events survived epoching.
counts = epochs.metadata.groupby(
    ["trial", "beat_idx"]
)["condition"].transform("nunique")

epochs = epochs[np.flatnonzero(counts.to_numpy() == 2)]

beat_epochs = epochs["beat"]
offbeat_epochs = epochs["offbeat"]

print("Real-beat epochs:", len(beat_epochs))
print("Control epochs:", len(offbeat_epochs))

# --------------------------------------------------
# 5. Plot average real vs shifted responses
# --------------------------------------------------

fig, axes = plt.subplots(
    3, 1, figsize=(11, 8), sharex=True
)

for i, ch in enumerate(CHANNELS):
    real = beat_epochs.average().get_data(
        picks=[ch]
    )[0] * 1e6

    control = offbeat_epochs.average().get_data(
        picks=[ch]
    )[0] * 1e6

    axes[i].plot(
        epochs.times, real,
        label="Actual beat", color="tab:blue"
    )

    axes[i].plot(
        epochs.times, control,
        label="Half-beat shift",
        color="tab:orange", linestyle="--"
    )

    axes[i].axvline(0, color="black", alpha=0.5)
    axes[i].axhline(0, color="gray", alpha=0.2)
    axes[i].set_ylabel(f"{ch} (µV)")
    axes[i].grid(alpha=0.15)

axes[0].legend()
axes[-1].set_xlabel("Seconds relative to beat")
fig.suptitle("P01 — Imperial March Beat-Locked EEG")
plt.tight_layout()

# --------------------------------------------------
# 6. Check consistency across the five trials
# --------------------------------------------------

fig2, ax = plt.subplots(figsize=(11, 5))

for trial_idx in range(5):
    selected = np.flatnonzero(
        beat_epochs.metadata["trial"].to_numpy()
        == trial_idx
    )

    if len(selected) == 0:
        continue

    trial_mean = beat_epochs[selected].get_data(
        picks=["Cz"]
    ).mean(axis=0)[0] * 1e6

    ax.plot(
        beat_epochs.times, trial_mean,
        alpha=0.45, label=f"Trial {trial_idx + 1}"
    )

grand_mean = beat_epochs.average().get_data(
    picks=["Cz"]
)[0] * 1e6

ax.plot(
    beat_epochs.times, grand_mean,
    color="black", linewidth=2.5,
    label="Grand average"
)

ax.axvline(0, color="gray", linestyle="--")
ax.set_xlabel("Seconds relative to beat")
ax.set_ylabel("Cz (µV)")
ax.set_title("Beat-Locked Cz — Individual Trials")
ax.legend()
ax.grid(alpha=0.15)

plt.tight_layout()
plt.show()


windows = {
    "Early": (0.05, 0.12),
    "Middle": (0.12, 0.22),
    "Late": (0.22, 0.35)
}

for name, (start, end) in windows.items():
    mask = (
        (epochs.times >= start)
        & (epochs.times < end)
    )

    differences = []

    for trial in range(5):
        bi = np.flatnonzero(
            beat_epochs.metadata["trial"].to_numpy()
            == trial
        )
        oi = np.flatnonzero(
            offbeat_epochs.metadata["trial"].to_numpy()
            == trial
        )

        if len(bi) == 0 or len(oi) == 0:
            continue

        actual = beat_epochs[bi].get_data(
            picks=["Cz"]
        )[:, :, mask].mean() * 1e6

        shifted = offbeat_epochs[oi].get_data(
            picks=["Cz"]
        )[:, :, mask].mean() * 1e6

        differences.append(actual - shifted)

    print(f"\n{name} window:")
    print("Per-trial differences (µV):",
          np.round(differences, 3))
    print("Mean difference (µV):",
          round(np.mean(differences), 3))
    
print("Bad channels:", raw.info["bads"])
print("Annotations:", raw.annotations)
print("Channel names:", raw.ch_names)

eog_channels = [
    ch for ch, kind in zip(
        raw.ch_names,
        raw.get_channel_types()
    )
    if kind == "eog"
]

print("EOG channels:", eog_channels)

ica_raw = raw.copy()
ica_raw.set_montage("biosemi64", on_missing="ignore")
ica_raw.filter(l_freq=1.0, h_freq=40.0, picks="eeg")

ica = ICA(n_components=0.99, method="fastica", random_state=97, max_iter="auto")
ica.fit(ica_raw, picks="eeg", decim=4, reject=dict(eeg=250e-6))

# Now section 2B will have access to 'ica' and 'ica_raw'
print("Current ICA exclusions:", ica.exclude)


# ==========================================
# EXPERIMENT 2B
# ICA component vs EOG correlations
# ==========================================

import numpy as np

# Check whether anything was marked excluded
# by clicking in the interactive ICA window.
print("Current ICA exclusions:", ica.exclude)

for ch in eog_channels:

    indices, scores = ica.find_bads_eog(
        ica_raw,
        ch_name=ch
    )

    # Rank the components by absolute correlation
    top = np.argsort(
        np.abs(scores)
    )[::-1][:5]

    print(f"\n{ch}:")
    print("Top EOG-correlated components:")

    for idx in top:
        print(
            f"  ICA{idx:03d}: "
            f"score = {scores[idx]:+.3f}"
        )

    print("Automatic candidates:", indices)

# Compare candidate time courses around
# the prominent artifact near 1169 seconds.
ica.plot_sources(
    ica_raw,
    picks=[0, 1, 3],
    start=1167.5,
    stop=1170.5
)


# Preview only — does not change raw or eeg.
# These component selections are provisional.

ica.plot_overlay(
    ica_raw,
    exclude=[0, 1],
    picks=["Fp1", "Fp2", "Cz"],
    start=1167.5,
    stop=1170.5
)

ica_raw = raw.copy()
ica_raw.set_montage("biosemi64", on_missing="ignore")
ica_raw.filter(l_freq=1.0, h_freq=40.0, picks="eeg")

ica = ICA(n_components=0.99, method="fastica", random_state=97, max_iter="auto")
ica.fit(ica_raw, picks="eeg", decim=4, reject=dict(eeg=250e-6))

# Now section 2B will have access to 'ica' and 'ica_raw'
print("Current ICA exclusions:", ica.exclude)