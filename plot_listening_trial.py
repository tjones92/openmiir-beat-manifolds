
from pathlib import Path

import mne
import numpy as np
import matplotlib.pyplot as plt

# ----------------------------------
# 1. LOAD THE EEG RECORDING
# ----------------------------------

file_path = Path(__file__).resolve().parent / "data" / "P01-raw.fif"

raw = mne.io.read_raw_fif(file_path, preload=False)

sfreq = raw.info["sfreq"]

# ----------------------------------
# 2. FIND THE LISTENING TRIAL
# ----------------------------------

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

# Stimulus 23 = Imperial March
# Condition 1 = Listening
trial_code = 231

matches = np.flatnonzero(events[:, 2] == trial_code)

if len(matches) == 0:
    raise RuntimeError("No Imperial March listening trials found.")

# Select the first occurrence
trial_index = matches[0]
trial_sample = events[trial_index, 0]

print(f"Found {len(matches)} listening trials.")
print(f"Trial marker sample: {trial_sample}")

# ----------------------------------
# 3. FIND THE PRECISE AUDIO ONSET
# ----------------------------------

# OpenMIIR uses event 1000 for the audio-onset marker.
# It should appear shortly after the trial label.

following = events[trial_index + 1:]

audio_markers = following[
    (following[:, 2] == 1000)
    & (following[:, 0] > trial_sample)
    & (following[:, 0] - trial_sample <= sfreq)
]

if len(audio_markers) == 0:
    raise RuntimeError(
        "No nearby audio-onset marker found. "
        "Inspect the event sequence before continuing."
    )

audio_sample = int(audio_markers[0, 0])

print(f"Audio onset sample: {audio_sample}")
print(
    f"Onset delay: "
    f"{(audio_sample - trial_sample) / sfreq * 1000:.1f} ms"
)

# ----------------------------------
# 4. EXTRACT A 10-SECOND EEG EPOCH
# ----------------------------------

channels = [
    ch for ch in
    ["Fz", "Cz", "Pz", "O1", "O2", "Fp1"]
    if ch in raw.ch_names
]

if not channels:
    raise RuntimeError("None of the selected EEG channels exist.")

# Align time zero to the audio onset
epoch_events = np.array([[audio_sample, 0, trial_code]])

epochs = mne.Epochs(
    raw,
    events=epoch_events,
    event_id={"Imperial_March_listening": trial_code},
    tmin=-0.5,
    tmax=10.0,
    picks=channels,
    baseline=None,
    preload=True
)

if len(epochs) != 1:
    raise RuntimeError("Could not extract the selected epoch.")

# Convert volts to microvolts
data = epochs.get_data()[0] * 1e6
times = epochs.times

# Remove each channel's mean for easier viewing
data = data - data.mean(axis=1, keepdims=True)

# ----------------------------------
# 5. PLOT THE EEG
# ----------------------------------

fig, axes = plt.subplots(
    len(channels),
    1,
    figsize=(14, 10),
    sharex=True,
    constrained_layout=True
)

axes = np.atleast_1d(axes)

for ax, channel, signal in zip(axes, channels, data):
    ax.plot(times, signal, linewidth=0.8)
    ax.axvline(0, color="red", linestyle="--", alpha=0.7)
    ax.set_ylabel(f"{channel}\nµV")
    ax.grid(alpha=0.2)

axes[-1].set_xlabel("Time relative to first cue click (seconds)")

fig.suptitle(
    "P01 — Imperial March — Listening Trial\n"
    "EEG aligned to first cue click",
    fontsize=14
)

plt.savefig(
    "listening_trial_231.png",
    dpi=160,
    bbox_inches="tight"
)

plt.show()
