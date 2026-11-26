# Imagery check (fixed 2026-11-26, before any imagery EEG was analysed)

**Question.** In perception, beat-onset sounds drive ERPs, so beat-locked decoding can't tell a clock from the sound. In cued imagination (OpenMIIR condition 2) only the cue clicks are played, then the participant imagines the song. No sound plays during the analysis window, so there's no sound-evoked beat response in it. Does beat-locked structure (or a ring) survive?

**Data.**
* Condition 2 only. Conditions 3 and 4 (uncued imagery) have no external timing anchor, so beat phase isn't defined there.
* Each trial is anchored at event 1000 (onset of the cue clicks), with the same hand grids as perception. The imagined music is assumed to start where the music would have started, on the cue's tempo.
* **v1 participants (P01–P07):** the five stimuli whose v1 cue differs (S01, S02, S11, S12, S22) get their grid shifted by (v1 − v2 cue length) = +18, +36, +16, +31, −136 ms. This is certain for condition 2: the local `cues.v1` files are the ones they heard, and their clicks match the v1 metadata.
* Extraction and preprocessing are identical to perception (same ICA per participant). Every condition-2 window ends at least 5.9 s before the next trial.

**Amendment (same day, before any imagery result was read).** The fixed v1 audio (OpenMIIR commit 69eaf40, see [COHORT_AUDIT.md](../COHORT_AUDIT.md)) shows two things:
* The v1 music is shifted by **+17.5 ms (S01), +34.1 ms (S02) and −121.9 ms (S22)**. These measured values replace the metadata estimates.
* **S11 and S12 play 2–3% slower in v1**, so the v2-based hand grids drift off their beats.

For v1 participants, the primary imagery analysis therefore uses the measured shifts and **drops S11 and S12** (`--v1-audio-fix`). The metadata-shift run already in progress (`--v1-cue-fix`) is kept as a secondary. v2 participants are unaffected.

**Pipeline.** The frozen one, unchanged: `lp/laplacian/pca`, fixed split, both directions, 1,000 offset + 1,000 Fourier null draws, 10,000 sign flips (`explore_tempo.py --cond 2`).

**Tests.**

| | Prediction if an internal clock carries over | Test |
|---|---|---|
| M1 | The participants with beat-locked perception (pooled rule passed: P09, P11, P12, P14) keep it in imagery | Frozen Phase 2 rule on the pooled fit, per participant. Report how many of the 4 pass ("beat-locked" or "ring") |
| M2 | Across all 10 participants, imagery decoding is above chance | Pooled-fit decoding z vs its own nulls; one-sided Wilcoxon > 0 and sign test. P01 is included here: the imagery hypothesis didn't come from P01's imagery data |
| M3 | A ring appears without sound | Area sign-flip passes in both halves, pooled fit; count of participants |

**Secondary (descriptive):**
* The same with the first 4 music beats dropped. This guards against tails of the cue-click ERP; the frozen window already starts at the second music beat, about one beat plus one click interval after the last click.
* Tempo-group fits.

**How to read it.**
* A pass in M1/M2 says beat-locked activity without sound, consistent with an internal clock or an imagery-locked process.
* A null is weaker evidence than a pass. Imagined tempo drifts from the cue tempo over 10–17 s, which smears phase. A clock that drifts with the imagined tempo would be missed. The null statement would be "no beat-locked structure at the cue tempo", not "no clock".
* Phase 1's sensitivity numbers are P01-perception numbers and don't transfer.
