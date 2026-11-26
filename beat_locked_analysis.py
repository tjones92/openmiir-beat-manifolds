
import numpy as np
import pandas as pd
import mido
import mne
import matplotlib.pyplot as plt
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


# ==========================================
# EXPERIMENT 1B
# Per-trial Cz beat vs offbeat comparison
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. Define our measurement window
start = 0.080
end = 0.250

time_mask = (
    (epochs.times >= start) &
    (epochs.times <= end)
)

# 2. Extract Cz voltage for every epoch
# Shape: (number_of_epochs, number_of_samples)
cz_data = epochs.get_data(picks=["Cz"])[:, 0, :]

# Average the voltage inside the window
# Convert volts to microvolts
mean_voltage = (
    cz_data[:, time_mask].mean(axis=1) * 1e6
)

# 3. Associate each result with its trial and beat
results = epochs.metadata[
    ["trial", "beat_idx", "condition"]
].copy().reset_index(drop=True)

results["mean_uv"] = mean_voltage

# 4. Match each actual beat with its control
paired = results.pivot(
    index=["trial", "beat_idx"],
    columns="condition",
    values="mean_uv"
).dropna(subset=["beat", "offbeat"])

# 5. Average the measurements within each trial
summary = paired.groupby(level="trial")[
    ["beat", "offbeat"]
].mean()

summary["difference"] = (
    summary["beat"] - summary["offbeat"]
)

summary["n_pairs"] = (
    paired.groupby(level="trial").size()
)

# Convert trial labels from 0-4 to 1-5
summary.index = summary.index + 1

print("\nCz mean voltage: 80-250 ms")
print(summary.round(3).to_string())

print("\nTrials with positive differences:",
      int((summary["difference"] > 0).sum()),
      "out of", len(summary))

print("Average difference across trials:",
      round(summary["difference"].mean(), 3),
      "µV")

# ==========================================
# 6. VISUALIZATION
# ==========================================

fig, ax = plt.subplots(figsize=(10, 5))

trials = summary.index.to_numpy()

# Connect each trial's two measurements
for trial, row in summary.iterrows():
    ax.plot(
        [trial, trial],
        [row["beat"], row["offbeat"]],
        color="gray",
        linewidth=2,
        alpha=0.5
    )

# Actual beats
ax.scatter(
    trials,
    summary["beat"],
    color="tab:blue",
    s=100,
    zorder=3,
    label="Actual beats"
)

# Half-beat controls
ax.scatter(
    trials,
    summary["offbeat"],
    color="tab:orange",
    s=100,
    zorder=3,
    label="Half-beat controls"
)

ax.axhline(0, color="gray", alpha=0.4)

ax.set_xticks(trials)
ax.set_xlabel("Listening trial")
ax.set_ylabel("Mean Cz voltage (µV)")

ax.set_title(
    "P01 Imperial March — Cz Beat Response\n"
    "Mean voltage from 80-250 ms"
)

ax.legend()
ax.grid(alpha=0.2)

plt.tight_layout()
plt.show()


# ==========================================
# EXPERIMENT 1C
# Beat-by-beat Cz consistency
# ==========================================

import numpy as np
import matplotlib.pyplot as plt

# 'paired' comes from our previous analysis.
# Each row contains one actual beat and its
# matching half-beat control.

beatwise = paired.copy()

beatwise["difference"] = (
    beatwise["beat"] - beatwise["offbeat"]
)

# Rows = musical beat indices
# Columns = listening trials
matrix = (
    beatwise["difference"]
    .unstack("trial")
    .sort_index()
)

values = matrix.to_numpy()
limit = np.max(np.abs(values))

fig, ax = plt.subplots(figsize=(12, 5))

img = ax.imshow(
    values.T,
    aspect="auto",
    origin="lower",
    cmap="RdBu_r",
    vmin=-limit,
    vmax=limit
)

ax.set_xticks(np.arange(len(matrix.index)))
ax.set_xticklabels(matrix.index)

ax.set_yticks(np.arange(len(matrix.columns)))
ax.set_yticklabels(matrix.columns + 1)

ax.set_xlabel("Musical beat index")
ax.set_ylabel("Listening trial")
ax.set_title(
    "Cz Beat-by-Beat Difference\n"
    "Actual minus Half-Beat, 80-250 ms"
)

colorbar = plt.colorbar(img, ax=ax)
colorbar.set_label("Voltage difference (µV)")

plt.tight_layout()
plt.show()

# Additional numerical summaries
positive_counts = (matrix > 0).sum(axis=1)
mean_differences = matrix.mean(axis=1)

print("\nPositive trials per musical beat:")
print(positive_counts.to_string())

print("\nMean difference per musical beat (µV):")
print(mean_differences.round(3).to_string())

print("\nPositive beat/control pairs:",
      int((matrix > 0).sum().sum()),
      "out of", matrix.size)


# ==========================================
# EXPERIMENT 1D
# Sensitivity to influential musical beats
# ==========================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

exclusions = {
    "All 14 beats": [],
    "Without beat 5": [5],
    "Without beat 12": [12],
    "Without beats 5 & 12": [5, 12],
    "Without beat 17": [17]
}

fig, ax = plt.subplots(figsize=(10, 5))

for label, excluded in exclusions.items():
    remaining = matrix.drop(index=excluded)

    # Average remaining beats separately per trial
    trial_means = remaining.mean(axis=0)

    print(f"\n{label}")
    print("Trial differences:",
          np.round(trial_means.to_numpy(), 3))
    print("Positive trials:",
          int((trial_means > 0).sum()), "/ 5")
    print("Mean difference:",
          round(trial_means.mean(), 3), "µV")

    ax.plot(
        np.arange(1, 6),
        trial_means.to_numpy(),
        marker="o",
        label=label
    )

ax.axhline(0, color="black", linestyle="--",
           alpha=0.5)
ax.set_xticks(np.arange(1, 6))
ax.set_xlabel("Listening trial")
ax.set_ylabel("Mean beat-offbeat difference (µV)")
ax.set_title("Cz Sensitivity to Individual Musical Beats")
ax.legend()
ax.grid(alpha=0.2)

plt.tight_layout()
plt.show()


# ==========================================
# EXPERIMENT 1E
# Inspect individual beats 5 and 12
# ==========================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

target_beats = [5, 12]

print("\nIndividual beat measurements:")

for beat in target_beats:
    table = paired.xs(
        beat, level="beat_idx"
    )[["beat", "offbeat"]].copy()

    table["difference"] = (
        table["beat"] - table["offbeat"]
    )

    table.index += 1

    print(f"\nBeat {beat}")
    print(table.round(3).to_string())

# ------------------------------------------
# Plot continuous Cz around each beat
# ------------------------------------------

fig, axes = plt.subplots(
    5, 2,
    figsize=(13, 13),
    sharex=True,
    sharey=True
)

for col, beat in enumerate(target_beats):

    idx = np.flatnonzero(beat_ids == beat)[0]

    beat_sec = float(true_times[idx])
    shift_sec = float(shift_times[idx])

    half_interval = shift_sec - beat_sec

    for trial in range(5):

        anchor = int(anchors[trial])

        # Start/end positions in recording samples
        s0 = int(round(
            anchor + (beat_sec - 0.30) * sfreq
        )) - eeg.first_samp

        s1 = int(round(
            anchor + (shift_sec + 0.36) * sfreq
        )) - eeg.first_samp

        # Extract continuous, filtered Cz
        signal = eeg.get_data(
            picks=["Cz"],
            start=s0,
            stop=s1
        )[0] * 1e6

        # Time relative to the actual beat
        times = (
            (np.arange(s0, s1)
             + eeg.first_samp - anchor) / sfreq
            - beat_sec
        )

        ax = axes[trial, col]

        ax.plot(
            times, signal,
            color="black", linewidth=1.2
        )

        # Actual beat measurement window
        ax.axvspan(
            0.080, 0.250,
            color="tab:blue",
            alpha=0.17
        )

        # Half-beat measurement window
        ax.axvspan(
            half_interval + 0.080,
            half_interval + 0.250,
            color="tab:orange",
            alpha=0.17
        )

        ax.axvline(
            0, color="tab:blue",
            linestyle="--"
        )

        ax.axvline(
            half_interval,
            color="tab:orange",
            linestyle="--"
        )

        difference = paired.loc[
            (trial, beat), "beat"
        ] - paired.loc[
            (trial, beat), "offbeat"
        ]

        ax.set_title(
            f"Trial {trial+1}, Beat {beat} "
            f"(difference: {difference:+.2f} µV)"
        )

        ax.grid(alpha=0.15)

        if col == 0:
            ax.set_ylabel("Cz (µV)")

        if trial == 4:
            ax.set_xlabel(
                "Seconds relative to actual beat"
            )

fig.suptitle(
    "Continuous Cz EEG: Beats 5 and 12",
    fontsize=15
)

plt.tight_layout()
plt.show()
