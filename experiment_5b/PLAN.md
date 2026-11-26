# Experiment 5B plan · averaging first and pooling beats

**Goal.** Run a test that *could* detect a beat-locked ring of the size P01's EEG can plausibly contain (about 1–2.5 µV in electrode space), then ask whether any loop found reflects an internal clock rather than responses to the sound.

**Why.** The [5A positive control](../experiment_5a/results/positive_control/summary.md) showed three things:

* Single-beat geometry only registers a ring at 32–64 µV.
* Fitting PCA to the beat-phase average recovers a well-separated ring at about 8 µV, roughly twice the averaging noise floor (4.1 µV with 70 cycles).
* A medial SMA population projects onto the scalp as a flat oval (minor/major axis about 0.2), not a circle.

So 5B needs more cycles, PCA fitted after averaging, cross-validation, measures that still work on a flattened loop, and a way to separate an internal clock from sound-evoked responses.

> **Update after Phase 0:** see [PHASE0.md](PHASE0.md). The full OpenMIIR repository, with all 12 stimuli and raw data for 10 participants, is already on this machine. Eight stimuli have beat grids that pass the automated checks, giving 1,050 perception cycles for P01 (15× 5A), so the sensitivity estimate improves to about 2.1 µV. Phase 5 needs no download. The table below is the original pre-Phase-0 estimate.

## Data available now (P01 only, no downloads)

The P01 recording has all 12 stimuli × 4 conditions × 5 trials. The local folders have audio and MIDI for five stimuli:

| Stimulus | Meter | Approx. beat tempo | Music beats per trial (approx.) | × 5 trials |
|---|---|---:|---:|---:|
| S23 Imperial March | 4/4 | 104 bpm | 15 (verified grid) | 75 |
| S24 Eine kleine Nachtmusik | 2/4 | 140 | ~22 | ~110 |
| S22 Harry Potter | 3/4 | 165 | ~48 | ~240 |
| S03 Jingle Bells (lyrics) | 4/4 | 200 | ~36–40 | ~190 |
| S13 Jingle Bells (no lyrics) | 2/4 in MIDI | ~200 (MIDI is written at 100 quarter-bpm) | ~36–40 | ~190 |
| **Total perception** | | | | **≈ 785 cycles** |

The beat counts are rough estimates from MIDI and WAV lengths minus the cue. Only S23 has a verified beat grid. S13's MIDI places the beat at a different note level from S03, so each stimulus needs its beat level checked against the audio, as was done in 4A.

**Rough sensitivity.** The noise floor falls as 1/√cycles, so 785 cycles gives about 4.1/√11 ≈ 1.2 µV. At the 2× ratio the positive control showed, that means a separated ring could be detected at about 2.5 µV, right at P01's upper-bound estimate. Adding imagination trials (conditions 2–4, if usable) could roughly double or triple the cycle count. Phase 1 measures this directly rather than relying on the estimate.

## Phases

### Phase 0 · Generalize extraction and beat grids
1. Refactor 5A `extract.py` into a stimulus- and condition-generic extractor: same filter, same ICA, same checks, any event code `stim*10 + cond`. 5A's outputs must reproduce exactly. The S23 states file is the regression test.
2. Build and verify beat grids for S03, S13, S22 and S24 against the audio, using the 3A/4A methods: onset alignment, cue offset, the beat level that matches the perceived beat, and checkpoint beats.
3. Check what each condition actually is in the OpenMIIR documentation: what code 1000 marks in conditions 2 and 3, what codes 1111 and 2001 mean, and whether condition 4 has any timing anchor. Codes 1000 (180 of them), 1111 (60) and 2001 (60) are present. **Nothing is pooled across conditions until this is settled.**

**Done when:** a per-stimulus beat grid CSV and audit, plus an event table for every trial used.

### Phase 1 · Choose the pipeline on planted rings before looking at real loops
Pick the pipeline by its sensitivity on planted rings, blind to the real result. The script computes real-data loop statistics only after the choice is frozen.

1. Extend `positive_control.py` to the pooled perception data (≈785 cycles), planting the ring at each stimulus's own beat phase.
2. Compare candidate pipelines at the same planted amplitudes:
   * Reference: none (as stored), average reference, or surface Laplacian (current source density).
   * Analysis band: 0.5–30 Hz (as in 5A), or low-pass at about 8 Hz.
   * Fit: PCA on the beat-phase average, or jPCA (which looks specifically for rotation planes) on the same average.
   * Pooling: all stimuli together, or within tempo groups.
3. **Cross-validation is mandatory.** Fit the axes on half the cycles (split by trial) and measure the loop on the other half. Averaged noise also makes loops, about 4 µV in 5A, so in-sample loop measures are circular.
4. **Measures that work on a flattened loop:**
   * Held-out winding number and net-turning consistency.
   * Cross-validated decoding of beat phase from state, i.e. circular error on held-out cycles. A ring means phase can be decoded continuously all the way round, not just at two points.
   * Loop RMS radius against the surrogate floor.

   Axis ratio is reported but is *not* a pass/fail criterion, because a medial clock is an oval.
5. **Nulls:** trial-offset rotations and multichannel Fourier surrogates, as in 5A. Use at least 200 Fourier draws so p-values can reach 0.005.
6. **Fix and write down the decision rule before Phase 2.** For example: "ring present if held-out winding consistency and phase decoding both beat 95% of both nulls, in both split halves". Also record the amplitude at which the chosen pipeline detects ≥ 80% of planted rings, so a null can be stated as "no ring larger than X µV".

**Done when:** a frozen pipeline, a 5B sensitivity curve, and a written decision rule.

### Phase 2 · Pooled perception analysis (P01)
1. Run the frozen pipeline once on the real pooled perception data.
2. Report the result against the rule, plus the detection limit from Phase 1.

### Phase 3 · Is a loop the clock, or the sound?
During perception, onsets on the beat drive auditory evoked responses (N1/P2). Their timing is set in milliseconds and they can trace a loop by themselves. Three discriminating tests:

1. **Phase versus latency alignment.** An internal clock should line up best when time is normalized by the beat (phase), across tempi. An evoked response should line up best in milliseconds after each onset. Compare held-out fit for the two alignments across S23 (104 bpm) through S03 and S13 (200 bpm).
2. **Remove the acoustic response.** Fit acoustic temporal response functions (TRFs, reusing 3E and 3G) on training trials, subtract their predictions, and rerun the loop test on the residuals.
3. **Imagination conditions** (only if Phase 0 shows they have usable timing). There's no sound, so any beat-locked loop is internal. Imagined tempo drifts, so restrict to the early beats after the cue, or model the drift.

### Phase 4 · Tempo scaling (the primate signature)
The 2019 primate paper found ring amplitude changing with interval length. Fit the loop separately within each tempo group (104, 140, 165, about 200 bpm) in a shared held-out basis. Test whether radius changes monotonically with beat period. Meter, melody and acoustics also differ between stimuli, so a positive result is suggestive, not decisive. Stimuli with the same tune at the same tempo (S03 and S13) give a within-tune comparison.

### Phase 5 · More participants (optional, needs your approval)
If Phase 2 shows only a detection limit and no ring, the next increase in power is other OpenMIIR participants, plus MIDI files and beat grids for the remaining 7 stimuli. That means downloading the public OpenMIIR files, so I'll ask before fetching anything and tell you the file names and sizes.

## Risks and open questions
* **Beat grids** are the main labor and risk. A misplaced beat level (such as S13's half-tempo MIDI) halves the ring frequency and wipes it out in the average.
* **Condition semantics** for imagination trials are unverified (Phase 0, step 3).
* **Pooling stimuli** assumes the ring sits in the same scalp subspace for every piece. Phase 1 compares pooled and within-group results, and Phase 4 tests it directly.
* **Single participant.** Every Phase 2–4 conclusion is about P01 only.

## Suggested order and checkpoints
Phase 0 → Phase 1 (**checkpoint: review the sensitivity curve and decision rule together before any real loop is computed**) → Phase 2 → Phase 3 → Phase 4 → decide on Phase 5.
