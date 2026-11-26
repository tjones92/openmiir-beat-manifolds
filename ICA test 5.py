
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


eog_channels = ["EXG1", "EXG2", "EXG3", "EXG4"]
# Prepare raw data for ICA and fit the model FIRST
ica_raw = raw.copy()
ica_raw.set_montage("biosemi64", on_missing="ignore")
ica_raw.filter(l_freq=1.0, h_freq=40.0, picks="eeg")

ica = ICA(n_components=0.99, method="fastica", random_state=97, max_iter="auto")
ica.fit(ica_raw, picks="eeg", decim=4, reject=dict(eeg=250e-6))


# Experiment 2C: prepare matched original and cleaned EEG
# Assumes 'raw' is the original, unmodified MNE Raw object
# and 'ica' is our previously fitted ICA solution.

# Use the original analysis filter for BOTH datasets.
raw_before = raw.copy().load_data()
raw_before.filter(
    l_freq=0.5,
    h_freq=30.0,
    picks="eeg"
)

# Work on a separate copy of the ICA solution.
# This prevents automatic candidates from being
# inadvertently included in the exclusions.
ica_clean = ica.copy()
ica_clean.exclude = [0, 1]

# Apply artifact removal without changing the original.
raw_after = raw_before.copy()
ica_clean.apply(raw_after)

print("Excluded components:", ica_clean.exclude)
print("Original samples:", raw_before.n_times)
print("Cleaned samples:", raw_after.n_times)

# Save the fitted decomposition and its exclusions.
ica_clean.save("P01-ocular-ica.fif", overwrite=True)
