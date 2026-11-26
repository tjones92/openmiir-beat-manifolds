
import mne
import mido
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# EXPERIMENT 2C: ICA EFFECT ON BEAT RESPONSES
# ==========================================

RAW_FILE = "data\P01-raw.fif"
ICA_FILE = "data\P01-ocular-ica.fif"
MIDI_FILE = "notes.mid"

FIRST_BEAT = 5
LAST_BEAT = 18
MEASURE_START = 0.080
MEASURE_END = 0.250
MIDI_TO_WAV_OFFSET = 0.0  # Our established alignment

# ------------------------------------------
# 1. Load EEG and saved ICA solution
# ------------------------------------------

print("\nLoading original EEG...")
raw_before = mne.io.read_raw_fif(
    RAW_FILE, preload=True, verbose=False
)

# Same filtering used in our original analysis.
raw_before.filter(
    l_freq=0.5,
    h_freq=30.0,
    picks="eeg",
    verbose=False
)

print("Loading saved ICA...")
ica = mne.preprocessing.read_ica(ICA_FILE)
print("Saved exclusions:", ica.exclude)

# Freeze our independently justified exclusions.
ica.exclude = [0, 1]

raw_after = raw_before.copy()
ica.apply(raw_after)

sfreq = raw_before.info["sfreq"]

assert raw_before.n_times == raw_after.n_times
assert sfreq == raw_after.info["sfreq"]

print("Sampling frequency:", sfreq)
print("ICA exclusions:", ica.exclude)

# ------------------------------------------
# 2. Reconstruct MIDI beat timing
# ------------------------------------------

midi = mido.MidiFile(MIDI_FILE)
ticks_per_beat = midi.ticks_per_beat

tempo_changes = []
absolute_tick = 0

for message in midi.merged_track:
    absolute_tick += message.time

    if message.type == "set_tempo":
        tempo_changes.append(
            (absolute_tick, message.tempo)
        )


def ticks_to_seconds(target_tick):
    """Integrate the complete MIDI tempo map."""

    elapsed = 0.0
    previous_tick = 0
    tempo = 500000  # MIDI default, before first change

    for change_tick, new_tempo in tempo_changes:
        if change_tick > target_tick:
            break

        elapsed += mido.tick2second(
            change_tick - previous_tick,
            ticks_per_beat,
            tempo
        )

        previous_tick = change_tick
        tempo = new_tempo

    elapsed += mido.tick2second(
        target_tick - previous_tick,
        ticks_per_beat,
        tempo
    )

    return elapsed


beat_times = np.array([
    ticks_to_seconds(i * ticks_per_beat)
    + MIDI_TO_WAV_OFFSET
    for i in range(LAST_BEAT + 2)
])

print("\nMIDI timing checkpoints:")
for beat in [5, 12, 17, 18]:
    print(f"  Beat {beat}: {beat_times[beat]:.3f} s")

# ------------------------------------------
# 3. Locate five listening audio onsets
# ------------------------------------------

events = mne.find_events(
    raw_before,
    shortest_event=1,
    verbose=False
)

trial_indices = np.where(
    events[:, 2] == 231
)[0]

assert len(trial_indices) == 5, (
    f"Expected 5 listening trials, "
    f"found {len(trial_indices)}"
)

audio_onsets = []

for idx in trial_indices:
    trial_sample = events[idx, 0]

    # Audio-onset marker follows trial marker.
    # Search only the next 200 milliseconds.
    candidates = events[
        (events[:, 0] > trial_sample)
        & (events[:, 0] <= trial_sample + 0.2 * sfreq)
        & (events[:, 2] == 1000)
    ]

    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected one audio marker after "
            f"trial sample {trial_sample}, "
            f"found {len(candidates)}"
        )

    audio_onsets.append(int(candidates[0, 0]))

print("\nListening trial audio onsets:")
for trial, sample in enumerate(audio_onsets, 1):
    minutes = (
        sample - raw_before.first_samp
    ) / sfreq / 60

    print(f"  Trial {trial}: {minutes:.2f} min")

# ------------------------------------------
# 4. Extract matched Cz measurement windows
# ------------------------------------------

cz_before = raw_before.get_data(
    picks=["Cz"]
)[0]

cz_after = raw_after.get_data(
    picks=["Cz"]
)[0]


def measure_voltage(signal, center_sample):
    """Mean voltage in the 80-250 ms window, µV."""

    start = center_sample + round(
        MEASURE_START * sfreq
    )
    stop = center_sample + round(
        MEASURE_END * sfreq
    ) + 1

    if start < 0 or stop > len(signal):
        raise ValueError("Measurement outside recording")

    return signal[start:stop].mean() * 1e6


records = []

for trial, onset_sample in enumerate(audio_onsets, 1):

    # MNE event samples may include raw.first_samp.
    onset_index = onset_sample - raw_before.first_samp

    for beat in range(FIRST_BEAT, LAST_BEAT + 1):

        beat_time = beat_times[beat]

        # Control lies halfway between adjacent beats.
        offbeat_time = (
            beat_times[beat]
            + beat_times[beat + 1]
        ) / 2.0

        beat_sample = onset_index + round(
            beat_time * sfreq
        )

        offbeat_sample = onset_index + round(
            offbeat_time * sfreq
        )

        before_beat = measure_voltage(
            cz_before, beat_sample
        )
        before_offbeat = measure_voltage(
            cz_before, offbeat_sample
        )

        after_beat = measure_voltage(
            cz_after, beat_sample
        )
        after_offbeat = measure_voltage(
            cz_after, offbeat_sample
        )

        records.append({
            "trial": trial,
            "beat": beat,
            "before_beat": before_beat,
            "before_offbeat": before_offbeat,
            "before_diff": before_beat - before_offbeat,
            "after_beat": after_beat,
            "after_offbeat": after_offbeat,
            "after_diff": after_beat - after_offbeat
        })

df = pd.DataFrame(records)

assert len(df) == 70

# ------------------------------------------
# 5. Summarize results by listening trial
# ------------------------------------------

by_trial = df.groupby("trial")[
    [
        "before_beat", "before_offbeat", "before_diff",
        "after_beat", "after_offbeat", "after_diff"
    ]
].mean()

print("\n=== RESULTS BY TRIAL (µV) ===")
print(by_trial.round(3).to_string())

before_mean = df["before_diff"].mean()
after_mean = df["after_diff"].mean()

print("\n=== OVERALL RESULTS ===")
print(f"Before ICA: {before_mean:+.3f} µV")
print(f"After ICA:  {after_mean:+.3f} µV")
print(f"Change:     {after_mean-before_mean:+.3f} µV")

for label, column in [
    ("Before", "before_diff"),
    ("After", "after_diff")
]:
    count = (by_trial[column] > 0).sum()
    print(f"{label} positive trials: {count}/5")

# Verify original result before interpreting changes.
original_trial_results = np.array([
    1.208, 0.781, 1.664, 2.877, 1.481
])

if not np.allclose(
    by_trial["before_diff"].to_numpy(),
    original_trial_results,
    atol=0.15
):
    print(
        "\nWARNING: Original trial results do not "
        "closely match our previous analysis. "
        "Check preprocessing and alignment "
        "before interpreting ICA effects."
    )

# ------------------------------------------
# 6. Examine influential beats
# ------------------------------------------

print("\n=== BEATS 5 AND 12 ===")
print(
    df[df["beat"].isin([5, 12])][
        ["trial", "beat", "before_diff", "after_diff"]
    ].round(3).to_string(index=False)
)

without_5_12 = df[
    ~df["beat"].isin([5, 12])
]

print("\n=== WITHOUT BEATS 5 AND 12 ===")
print(
    "Before ICA:",
    round(without_5_12["before_diff"].mean(), 3)
)
print(
    "After ICA:",
    round(without_5_12["after_diff"].mean(), 3)
)

# ------------------------------------------
# 7. Visualize trial-level differences
# ------------------------------------------

fig, ax = plt.subplots(figsize=(9, 5))

trials = by_trial.index.to_numpy()

ax.plot(
    trials,
    by_trial["before_diff"],
    "o-",
    label="Before ICA",
    linewidth=2
)

ax.plot(
    trials,
    by_trial["after_diff"],
    "s-",
    label="After ICA",
    linewidth=2
)

ax.axhline(0, color="gray", linestyle="--")

ax.set(
    title="Cz Beat–Offbeat Difference Before/After ICA",
    xlabel="Listening trial",
    ylabel="Mean voltage difference (µV)",
    xticks=trials
)

ax.legend()
ax.grid(alpha=0.25)
fig.tight_layout()

# ------------------------------------------
# 8. Compare individual beat responses
# ------------------------------------------

fig2, ax2 = plt.subplots(figsize=(11, 5))

beat_summary = df.groupby("beat")[
    ["before_diff", "after_diff"]
].mean()

ax2.plot(
    beat_summary.index,
    beat_summary["before_diff"],
    "o-",
    label="Before ICA"
)

ax2.plot(
    beat_summary.index,
    beat_summary["after_diff"],
    "s-",
    label="After ICA"
)

ax2.axhline(0, color="gray", linestyle="--")

ax2.set(
    title="Beat-by-Beat Cz Differences (Mean of 5 Trials)",
    xlabel="Musical beat index",
    ylabel="Beat minus offbeat (µV)"
)

ax2.legend()
ax2.grid(alpha=0.25)
fig2.tight_layout()

# ------------------------------------------
# 9. Save the reproducible measurements
# ------------------------------------------

df.to_csv(
    "experiment_2c_beat_pairs.csv",
    index=False
)

by_trial.to_csv(
    "experiment_2c_trial_summary.csv"
)

plt.show()

print("\nExperiment 2C complete.")


# Trial 1, beat 18: ocular artifact inspection

onset_sec = (
    audio_onsets[0] - raw_before.first_samp
) / sfreq

beat18_sec = onset_sec + beat_times[18]

offbeat18_sec = onset_sec + (
    beat_times[18] + beat_times[19]
) / 2

print("Beat 18:", beat18_sec)
print("Offbeat 18:", offbeat18_sec)

# Inspect estimated ocular component activity.
ica.plot_sources(
    raw_before,
    picks=[0, 1],
    start=beat18_sec - 0.7,
    stop=offbeat18_sec + 1.0
)

# Inspect the original external electrode signals.
raw_before.copy().pick([
    "EXG1", "EXG2", "EXG3", "EXG4"
]).plot(
    start=beat18_sec - 0.7,
    duration=2.0,
    scalings="auto",
    block=True
)

