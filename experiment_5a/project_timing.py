"""Timing routines from experiment_4a.py, bundled for independent reruns."""
import warnings


def midi_timing(path, max_beat):
    import mido
    mf = mido.MidiFile(str(path))
    tempo_at = {}
    for track in mf.tracks:
        tick = 0
        for msg in track:
            tick += msg.time
            if msg.type == 'set_tempo':
                if tick in tempo_at and tempo_at[tick] != msg.tempo:
                    warnings.warn(f'Conflicting MIDI tempo events at tick {tick}; last wins')
                tempo_at[tick] = int(msg.tempo)
    tempo_events = sorted(tempo_at.items())
    output = []
    tick = 0
    seconds = 0.0
    current_tempo = 500000
    j = 0
    for beat in range(max_beat + 1):
        target = beat * mf.ticks_per_beat
        while j < len(tempo_events) and tempo_events[j][0] <= target:
            next_tick, next_tempo = tempo_events[j]
            seconds += (next_tick - tick) * current_tempo / (mf.ticks_per_beat * 1e6)
            tick = next_tick
            current_tempo = next_tempo
            j += 1
        value = seconds + (target - tick) * current_tempo / (mf.ticks_per_beat * 1e6)
        output.append((beat, value))
    return output


def get_event_pairs(events, sfreq, first_samp, stim_id):
    """Match code ID*10+1 with its immediately following audio start code 1000."""
    code = 10 * stim_id + 1
    pairs = []
    for i, ev in enumerate(events):
        if int(ev[2]) != code:
            continue
        if i+1 >= len(events):
            raise ValueError(f'S{stim_id}: event {code} at end; no audio trigger')
        candidate = events[i+1]
        delta = (int(candidate[0]) - int(ev[0])) / sfreq
        if int(candidate[2]) != 1000 or not (0 <= delta <= 0.20):
            raise ValueError(f'S{stim_id}: code {code} not followed immediately by '
                             f'audio onset 1000 within 200ms; next {candidate[2]}, delta {delta:.3f}s. '
                             'Stop and inspect event ordering instead of guessing.')
        pairs.append({'stimulus': stim_id, 'event_code': code,
                      'trial_marker_sample': int(ev[0]),
                      'audio_marker_sample': int(candidate[0]),
                      'audio_onset_idx': int(candidate[0]) - first_samp,
                      'marker_delay_ms': 1000 * delta})
    if not pairs:
        raise ValueError(f'S{stim_id}: no event code {code} found')
    for i, row in enumerate(pairs, 1):
        row['trial'] = i
    return pairs


def read_events(raw):
    import mne
    stim = 'STI 014' if 'STI 014' in raw.ch_names else None
    if not stim:
        raise ValueError('STI 014 not found in raw file. Cannot verify trial onset.')
    return mne.find_events(raw, stim_channel=stim, consecutive=True,
                           shortest_event=1, output='onset', verbose='ERROR')
