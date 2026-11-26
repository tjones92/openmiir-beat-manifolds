
from pathlib import Path
from collections import Counter

import mne
import numpy as np
import matplotlib.pyplot as plt

# Locate the participant's EEG file
file_path = Path(__file__).resolve().parent / "data" / "P01-raw.fif"

# Load recording metadata, without loading all EEG samples into RAM
raw = mne.io.read_raw_fif(file_path, preload=False)

# Examine the recording
print("\n=== OPENMIIR RECORDING ===")
print(raw)

sfreq = raw.info["sfreq"]
duration = raw.n_times / sfreq
channel_types = raw.get_channel_types()

print(f"\nSampling frequency: {sfreq} Hz")
print(f"Recording duration: {duration / 60:.1f} minutes")
print(f"Total channels: {len(raw.ch_names)}")
print(f"Channel types: {Counter(channel_types)}")
print(f"First 15 channel names: {raw.ch_names[:15]}")

# Find the stimulus/event channel
stim_channels = [
    name for name, kind in zip(raw.ch_names, channel_types)
    if kind == "stim"
]

if stim_channels:
    events = mne.find_events(
        raw,
        stim_channel=stim_channels[0],
        shortest_event=1
    )

    event_ids, counts = np.unique(
        events[:, 2], return_counts=True
    )

    print("\n=== EVENT CODES ===")
    for event_id, count in zip(event_ids, counts):
        print(f"Code {event_id}: {count} occurrences")

    print("\nFirst 10 events:")
    print(events[:10])
else:
    print("\nNo stimulus channel found.")
    print("Annotations:", raw.annotations)

# Open an interactive EEG browsers
raw.plot(
    start=30,
    duration=10,
    n_channels=16,
    scalings="auto",
    block=True
)

# Examine signal frequencies
spectrum = raw.compute_psd(
    method="welch",
    fmin=1,
    fmax=40,
    tmin=30,
    tmax=90,
    picks="eeg"
)

spectrum.plot(average=True)
plt.show()
