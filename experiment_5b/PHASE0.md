# Experiment 5B · Phase 0 report

Phase 0 is done, with one step left for you: listening to the click tracks (below). The generic extractor reproduces 5A exactly. Every trial's condition and timing anchor is now documented. Eight stimuli have beat grids that pass the automated acoustic checks, giving **1,050 perception beat cycles for P01, 15× the 70 used in 5A** (1,275 if S01 is included). No EEG loop statistics were computed.

## What changed from the plan

The full OpenMIIR repository is already on this machine at `~/Documents/OpenMiir/sstober-openmiir-daf0bbf`. It contains:
* all 12 stimuli in both audio versions;
* the stimulus metadata (`Stimuli_Meta.v1/v2.xlsx`);
* librosa beat annotations (`meta/beats.v1/v2`);
* the original stimulus presentation script;
* raw FIF recordings for all 10 participants, plus OpenMIIR's ocular ICA files for 9 of them (no ICA for P05).

So Phase 0 covered all 12 stimuli instead of four, and **Phase 5 needs no download**.

P01 belongs to stimulus version v1. `config.json` reads that version from the OpenMIIR folder. The five WAVs in `audio/` are byte-identical to the v1 files. The local S22 is the v1 recording, not v2.

## 1 · Conditions and timing anchors

These come from `scripts/presentation/OpenMIIR_StimulusPresentation.m` and the P01 event stream, and are written to [event_audit.csv](event_audit.csv). There are 240 trials: 12 stimuli × 4 conditions × 5.

| Condition | What happens | Timing anchor | Usable for beat phase? |
|---|---|---|---|
| 1 Perception | Cue clicks + music play | Code 1000 (audio onset), 9.8–15.6 ms after the trigger | Yes |
| 2 Cued imagination | Only the cue clicks play; the music is imagined after them | Code 1000 at the cue onset, 9.8–13.7 ms after the trigger | Yes for the cue; for imagined beats, only as far as the imagined tempo holds |
| 3 Uncued imagination (block 1) | Fixation cross, imagine, then a noise burst | The trigger; code 1111 = noise burst 9.6–18.1 s later | No external phase |
| 4 Uncued imagination (block 2) | Fixation cross, imagine, then a correctness key press | The trigger; code 2001 follows 80–86 ms later (meaning undocumented) | No external phase |

## 2 · Generic extractor ([extract.py](extract.py))

`Recording.extract(stimulus, condition, n_samples)` applies exactly the 5A preprocessing: padded crop, 0.5–30 Hz FIR, ocular ICA without components 0 and 1, the file's own reference, and µV units. It uses the condition-appropriate anchor. [check_phase0.py](check_phase0.py) checks it:

* **5A regression:** S23 perception extracted by the new code matches `experiment_5a/results/states.npz` to within **1.1 × 10⁻¹¹ µV**, with identical channels and anchors.
* **All conditions 1 and 2:** 23 of 24 stimulus × condition sets extract cleanly over the full cue+song window, with no bad annotations and no intervening events ([extraction_check.csv](extraction_check.csv)). The exception is **S12 perception**: its trial 1 starts 1 s into the recording, leaving too little data for the 10 s filter padding. S12 also fails its grid check, so it's excluded either way.

## 3 · Beat grids ([beat_grids.py](beat_grids.py) → [beat_grids/](beat_grids/))

**Where the grids come from:**
* **Five stimuli (S03, S13, S22, S23, S24)** use the project's beat-map MIDI files: one note per beat, or per half note for S13, with missing beats filled in at the midpoints. Regenerating S23 this way reproduces the 5A grid exactly.
* **The other seven** use OpenMIIR's librosa beats. Each is shifted by one constant so that acoustic onsets follow its beats by +4.4 ms, the median for the five MIDI-mapped stimuli.
* **Cue beats** come from clicks detected in each WAV.

**Where the music ends:** each excerpt stops mid-phrase, so the boundary is the last beat at least a quarter-beat before the WAV ends. This reproduces 5A's S23 boundary.

**Automated checks** (acoustic only, decided before any EEG was used):
* tempo within 3% of the metadata's measured bpm;
* onsets concentrated at phase 0 of the beat, out of 12 tested shifts;
* onset-lag spread (MAD) ≤ 12 ms;
* at least 75% of beats with an onset within ±30 ms.

| Stimulus | Grid source | bpm | Meter | Music beats | Cycles (×5 trials) | Lag MAD (ms) | Checks |
|---|---|---:|---|---:|---:|---:|---|
| S03 Jingle Bells (lyrics) | MIDI | 198 | 4 | 31 | 150 | 7.6 | pass |
| S13 Jingle Bells (no lyrics) | MIDI (half notes, midpoints) | 202 | 4 | 29 | 140 | 7.3 | pass |
| S22 Harry Potter | MIDI | 167 | 3 | 43 | 210 | 7.3 | pass |
| S23 Imperial March | MIDI (= 5A grid) | 104 | 4 | 15 | 70 | 8.5 | pass |
| S24 Eine kleine Nachtmusik | MIDI | 140 | 4 | 15 | 70 | 11.2 | pass |
| S04 Mary Had a Little Lamb (lyrics) | librosa | 158 | 4 | 30 | 145 | 6.5 | pass |
| S14 Mary Had a Little Lamb (no lyrics) | librosa | 159 | 4 | 32 | 155 | 1.5 | pass |
| S21 Emperor Waltz | librosa | 174 | 3 | 23 | 110 | 5.8 | pass |
| S01 Chim Chim Cheree (lyrics) | librosa | 215 | 3 | 46 | 225 | 10.2 | pass, but marginal: best phase is 1/12 beat early, lag −18.8 ms |
| S02 Take Me Out (lyrics) | librosa | 190 | 3 | 23 | — | 16.0 | **fail** (phase, spread) |
| S11 Chim Chim Cheree (no lyrics) | librosa | 205 | 3 | 45 | — | 14.5 | **fail** (phase 4/12) |
| S12 Take Me Out (no lyrics) | librosa | 185 | 3 | 23 | — | 20.3 | **fail** (phase 8/12, spread) |

"Cycles" counts music beats after the first, for 5 trials each, matching 5A's convention. The table rounds bpm; [grid_audit.csv](beat_grids/grid_audit.csv) has the full values, plus cue-click tempo, cue→music offsets and comparisons with librosa.

**Librosa can't be trusted without checks.** Where both sources exist, librosa runs 9–28 ms late relative to the MIDI maps. For S22 it locks onto the wrong part of the beat, 106 ms (about a third of a beat) off. The three failures above are the same kind of error. They need hand-made beat maps like the existing MIDI files before they can be used.

## 4 · Problems found in the OpenMIIR materials

* **S22 v1 metadata cue length is wrong.** The music begins 108 ms after the listed 2.046 s. The detected cue clicks agree with the MIDI map (the next click lands within 11 ms of the first music beat). The 5B grid uses the clicks and MIDI, not the metadata.
* **S22 v1 cue-only file runs at 176.7 bpm, while the music is 166.6 bpm.** The cue inside the perception WAV is correct (166.7 bpm). But the cue-only file played in condition 2 is 6% too fast. **P01's S22 cued-imagination trials must be excluded or modeled separately.** The metadata's "cue bpm 176" describes this file.
* **No OpenMIIR ICA for P05.** Phase 5 would need a new ocular ICA fit for P05, or would have to drop P05.

## 5 · What this means for sensitivity

Using the 8 passing stimuli other than S01, P01's perception data give 1,050 cycles. Scaling the 5A noise floor (4.1 µV at 70 cycles) by 1/√cycles gives about **1.1 µV**. At the 2× ratio seen in the positive control, a well-separated ring would be detectable at about **2.1 µV**. That is now below P01's 2.5 µV upper bound. This is still an estimate: Phase 1 measures the actual floor on the pooled data, because noise per cycle varies with tempo.

## Your step: listen to the click tracks

All grid CSVs keep `verified=0`, because the automated checks don't replace listening. Each `beat_grids/qc/Sxx_clicks.wav` is the stimulus with clicks added:
* low clicks on the cue beats;
* high clicks on the music beats;
* a highest click at the boundary.

Please listen to at least the eight passing stimuli, and S01. If the clicks sit on the beat you hear, set `verified` to 1 in that CSV. If any sound off, tell me which ones and I'll fix those grids. The `beat_grids/qc/Sxx_grid_qc.png` figures show the same grids against the onset signal.

## Reproduce

Run from the `experiment_5b` folder:

```powershell
..\.venv\Scripts\python.exe beat_grids.py
```

```powershell
..\.venv\Scripts\python.exe check_phase0.py
```

`beat_grids.py` takes about 30 s and ends by checking that S23 reproduces the 5A grid. `check_phase0.py` takes a few minutes and writes `event_audit.csv`, `extraction_check.csv` and `phase0_checks.json`.
