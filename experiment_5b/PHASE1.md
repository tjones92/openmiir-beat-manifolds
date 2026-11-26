# Experiment 5B · Phase 1 report: pipeline and decision rule, chosen on planted rings

**Status: FROZEN on 2026-11-26.** You approved the pipeline `lp/laplacian/pca/all`, the rule, and the three statistical changes, and kept S01 and S02. Nothing here has computed a loop statistic on the real data.

[phase1/decision_rule.json](phase1/decision_rule.json) holds the frozen rule and SHA-256 hashes of 30 files: the data, the 12 grids, your 12 MIDI maps, the config and the code. [phase2_run.py](phase2_run.py) refuses the real run if the rule isn't frozen, if any hashed file has changed, or if a real result already exists.

Dry runs of the same code path, on the shuffled substrate:

| Input | Outcome |
|---|---|
| No ring | nothing beat-locked (p 0.35–0.90) |
| Separated ring, 2 µV | ring present |
| Medial layout 3, 1 µV | ring present |
| Near-line Medial layout 0, 2 µV | beat-locked, no ring |

All four match Phase 1. Outputs are in `phase2/dryrun_*`.

## Short answer

* **Proposed pipeline:** 8 Hz low-pass, surface Laplacian, PCA on the training-half beat-phase average, all stimuli pooled (`lp/laplacian/pca/all`).
  * The 0.5–30 Hz version (`bb/laplacian/pca/all`) is nearly identical.
  * The average reference is about 30% less sensitive.
  * The stored CMS reference, jPCA and within-tempo-group fits all do worse.
* **Sensitivity on P01's perception data:** 59 trials, 1,707 beat cycles. The rule detects:

  | Planted signal | 80% detection |
  |---|---:|
  | Round-ish ring (Separated, scalp axis ratio 0.89) | 0.66 µV RMS radius |
  | Any planted loop, by its scalp **minor semi-axis** | ≈ 0.7 µV |
  | Beat-locked structure of any shape, decoding alone | ≈ 0.5 µV |

  5A needed 8 µV, and the Phase 0 estimate was 2.1 µV.
* **The medial clock is the hard case.** Over 20 random layouts of the 5A medial population, the median scalp axis ratio is **0.06**. 5A's 0.20 came from its first 5 layouts. More than half of the medial clocks look like lines on the scalp. The rule correctly reports these as "beat-locked, no ring" (decoding 95% at 0.5 µV), and finds a ring in only 60% of medial layouts even at 4 µV. A null result therefore has to be stated in minor-axis µV, not as one number.
* **False positives:**
  * no-ring substrate: 1 in 100;
  * planted lines at 2, 4 and 8 µV: 0 in 60;
  * a 2 µV sound-evoked ERP alone: 20% are called rings (all are detected as beat-locked).
* **Three changes from the plan's measures**, each forced by a planted-data failure (details below):
  * direction is tested with a held-out signed **area**, not scale-free winding;
  * that area is tested with a **trial-level sign-flip test**, not the two nulls;
  * jPCA looks for rotation at one cycle per beat.

Figures:
* [sensitivity_detail.png](phase1/sensitivity_detail.png): the sensitivity curves for the four finalists;
* [layout_thresholds_detail.png](phase1/layout_thresholds_detail.png): each planted layout, and detection against minor axis;
* [a80_heatmap_screen.png](phase1/a80_heatmap_screen.png): all 24 pipelines.

## Decision rule (proposed, to freeze at this checkpoint)

Fit on one fixed half of the trials, measure on the other, then swap. Each direction gives three p-values:

* **area**: held-out signed loop area, one-sided sign-flip test over held-out trials (10,000 flips in Phase 2);
* **decoding vs offset**: held-out beat-phase decoding against trial-offset rotations (1,000 draws);
* **decoding vs Fourier**: decoding against multichannel Fourier surrogates (1,000 draws).

| Outcome | Condition |
|---|---|
| **Ring present** | all 6 p-values ≤ 0.05 (area and both decoding tests, in both directions) |
| **Beat-locked structure, no ring** | both decoding tests pass in both directions; area does not |
| **Nothing beat-locked detected** | decoding fails either test in either direction |

**Null statements.**
* If no ring: "no beat-locked loop with a scalp minor semi-axis above about 0.7 µV; for a round loop, nothing above 0.66 µV RMS."
* If nothing is beat-locked: "nothing beat-locked above about 0.5 µV."

These numbers come from the frozen pipeline's curves.

**Reported, not used for decisions:** radius against the Fourier floor, axis ratio, scale-free winding, the rotation index, and per-tempo-group results.

**What a pass cannot say.** In perception, beat onsets drive auditory ERPs. Here a 2 µV ERP was always detected as beat-locked and was called a ring 20% of the time. So "ring present" in Phase 2 does not tell a clock from the sound; that is Phase 3's job. There's also a subtler case. In the screen, a nearly flat medial clock plus a 2 µV ERP passed as a ring more often than either alone: two non-rotating beat-locked signals can make a loop together.

## Results

### Screen: all 24 pipelines

5 layouts per scenario, 0.5–8 µV, 100 + 100 null draws ([a80_heatmap_screen.png](phase1/a80_heatmap_screen.png), [pipeline_summary_screen.csv](phase1/pipeline_summary_screen.csv)).

* **Fit:** PCA beats jPCA. jPCA never reached 80% on the medial ring in 8 of 12 cases.
* **Pooling:** all stimuli together beats within tempo groups, which costs about 2× on the medial ring. Splitting 1,707 cycles four ways costs more than any tempo-specific fit gains when the planted ring has one scalp map.
* **Reference:** Laplacian ≥ average > stored CMS. The Laplacian also makes the medial ovals rounder: held-out axis ratio 0.36 against 0.20 on the scalp for the same layout.
* **Band:** the 8 Hz low-pass helps slightly.

The +ERP columns are not used for ranking. There the ERP does most of the detecting.

### Detail: the four finalists

20 layouts per scenario, 0.125–4 µV, 200 + 200 null draws, 100 no-ring substrates ([pipeline_summary_detail.csv](phase1/pipeline_summary_detail.csv), [detection_rates_detail.csv](phase1/detection_rates_detail.csv)).

| Pipeline | Separated A80 | Medial detected at 4 µV | No ring: ring / beat-locked | Line 2–8 µV called a ring | 2 µV ERP alone: ring / beat-locked |
|---|---:|---:|---:|---:|---:|
| **lp / laplacian / pca / all** | **0.66 µV** | **60%** | 1% / 2% | 0% | 20% / 100% |
| bb / laplacian / pca / all | 0.67 µV | 55% | 0% / 0% | 0% | 10% / 100% |
| lp / laplacian / jpca / all | 0.66 µV | 30% | 0% / 1% | 0% | 5% / 35% |
| lp / average / pca / all | 0.87 µV | 45% | 0% / 0% | 0% | 15% / 100% |

**By minor axis**, Separated and Medial pooled, proposed pipeline ([minor_axis_rates_detail.csv](phase1/minor_axis_rates_detail.csv)):

| Minor semi-axis (µV) | 0.1–0.15 | 0.15–0.3 | 0.3–0.45 | 0.45–0.7 | 0.7–1 | > 1 |
|---|---:|---:|---:|---:|---:|---:|
| Detected as a ring | 2% | 15% | 32% | 57% | **100%** | 100% |

**Medial ring, proposed pipeline:**

| Planted RMS (µV) | 0.25 | 0.5 | 1 | 2 | 4 |
|---|---:|---:|---:|---:|---:|
| Ring | 0% | 15% | 25% | 35% | 60% |
| Beat-locked (decoding) | 25% | 95% | 100% | 100% | 100% |

All 8 medial layouts with scalp axis ratio ≥ 0.17 are detected as rings, at 0.375–3 µV. Of the 11 with ratio < 0.07, only 3 are detected by 4 µV, at 3–4 µV ([layout_thresholds_detail.csv](phase1/layout_thresholds_detail.csv)).

**How this compares with what P01 could contain.** 5A put everything beat-locked in P01's S23 data at about 2.5 µV or less. A clock of that size has a minor semi-axis of about 0.7 µV at a scalp axis ratio of 0.2, and about 1 µV at 0.3. So it is detectable here as a ring if it is at least that round. As a flatter medial oval, it would most likely register only as "beat-locked, no ring".

## Why three measures changed from the plan

Each change was forced by a failure on planted data, before any real-data loop was computed.

1. **Scale-free winding can't serve as the direction test.** Under either null, a strong ring leaves a residual of about r/√trials in each half. That residual is still a clean ellipse, so in the held-out half it scores ±1 like the real ring. The 8 µV Separated ring (held-out winding ≈ 1.0) had p ≈ 0.2–0.7. Under the plan's example rule, the proposed pipeline's Separated A80 happens to match (0.66 µV), but average-reference pipelines lose up to 0.13 µV. The replacement is the **held-out signed area**: r² for a circle, ab for an oval, in µV². The null residual's area is hundreds of times smaller.
2. **Area can't be tested against the offset and Fourier nulls.** Those nulls average a strong beat-locked line away, so they understate how much a line's held-out area varies. Tested that way, planted lines passed as rings in 20–50% of runs.
   * The area is now a leave-one-out U-statistic over held-out trials. A line, or any other non-rotating beat-locked signal, of any size or tilt, has expected area 0, and so does unlocked rotation intrinsic to the EEG.
   * It is tested by sign flips of each trial's influence term. Flipping the raw per-trial terms was anti-conservative (12–17% false positives per half), as expected for a U-statistic.
   * Calibration on synthetic data: 0.5–1.3% per half for noise, ≤ 5% for a strong line, 0–0.5% for both halves together.
   * **Decoding still uses both of the plan's nulls.**
3. **jPCA** takes the rotation plane closest to one cycle per beat. Plain jPCA takes the fastest rotation, which in averaged noise is a high-frequency noise plane. jPCA still loses to PCA.

Two smaller departures. Trial-offset and Fourier nulls *with* random trial reversal were tried on the way and dropped: they would also erase real rotational structure intrinsic to the EEG. And "+ERP" conditions are reported but not used for ranking.

## For you to decide at this checkpoint

1. **Pipeline:** `lp/laplacian/pca/all` (proposed), or `bb/laplacian/pca/all` if you'd rather not add the 8 Hz low-pass. The two are within noise of each other.
2. **The rule above**, including the three changes from the plan.
3. **S01 and S02 grids** (see Beat grids). Both are in the Phase 1 set. If you want either out, I'll rerun the detail stage before freezing. The pipeline ranking won't change, but the sensitivity numbers will shift slightly.

After that I set `status` to `FROZEN`, record the pipeline in `decision_rule.json`, and write the Phase 2 script so that it refuses to run on anything else.

## What went into it

### Beat grids: your 12 hand maps

All 12 stimuli now come from your MIDI maps in `../Midi` ([beat_grids.py](beat_grids.py), audit in [beat_grids/grid_audit.csv](beat_grids/grid_audit.csv); the Phase 0 grids are kept in `beat_grids_phase0/`).

* **v1 vs v2 audio.** You mapped on the full.v2 WAVs, and P01 heard v1. For the five stimuli that have both versions (S01, S02, S11, S12, S22), the two files are sample-aligned: lag 0 and r = 1.00 in every 1.5 s window. They differ only by a few units in level. So the maps apply to P01 unchanged.
* **S23** reproduces the 5A grid exactly. S03 and S13 are identical to the Phase 0 maps, and S22 and S24 differ by one or two beats.
* **S13** is mapped at the half-note level, as before. The grid adds midpoints to match S03's ~200 bpm beat. Interpolated beats are marked `verified=0`, and your hand-placed beats `verified=1`.
* **S11's cue** is mapped at half tempo (three notes over six clicks). Phase 0 split cue from music by counting the first N map notes as cue, which would have dropped three music beats. Music beats are now the map beats after the last detected cue click.
* **Automated onset checks.** These were designed to catch librosa errors and are reported, not used to exclude.
  * S01 fails the phase check, but its onset phase scan is flat (contrast 1.09), so there is nothing to lock onto.
  * S02's beats scatter ±30–50 ms around the detected onsets (MAD 25 ms).
  * S04 and S21 miss the 12 ms MAD limit by under 0.6 ms.
  * No grid has a tempo or beat-level error.
* **S01 and S02 diagnosed after the checkpoint.** Both grids come entirely from your MIDI maps, with no librosa beats. The lyrics and no-lyrics versions are different performances (envelope correlation 0.42 and 0.70, slightly different tempi), so each map was checked against its own audio. The check failures come from the audio, not the maps.
  * Your maps are steady: within 4.2 ms (S01) and 5.3 ms (S02) SD of a smooth tempo curve. The already accepted S03, S13 and S22 maps deviate more (7–15 ms). Smoothing the S01 map doesn't change its onset alignment (MAD 14.5 vs 14.7 ms).
  * **S01:** the sung recording has no onset accent on the beat. Detected onsets are spread evenly across the beat (16–18% in each sixth), and on-beat onsets are no stronger than off-beat ones (median flux 0.50 vs 0.48). S11 has a clear accent (0.67 vs 0.45). The beat is carried by melody, harmony and words, which only listening can verify.
  * **S02:** on-beat onsets are strong (0.67 vs 0.38), but the sung onsets scatter about 20 ms around any smooth beat line. The strongest beat-locked flux sits about 1/12 beat (≈ 25 ms) after your marks; high-frequency onsets lag them by a median of 22 ms. If the maps are that much early, S02's 110 cycles carry a constant ~25° phase offset. That costs well under 1% of pooled ring amplitude.
  * Both stay in the stimulus set.

### Data

P01 perception (condition 1), all 12 stimuli, the 5A cleaning ([phase1_extract.py](phase1_extract.py)). That gives 59 trials and **1,707 beat cycles**. S12 trial 1 is skipped because its 10 s filter padding runs off the start of the recording. The 8 Hz band is cut from the same cleaned, padded segment (MNE default FIR, 8 Hz passband edge).

Each trial's analysis block runs from the second music beat to the boundary beat. Each beat cycle is split into 24 phase bins. Every statistic is computed from per-trial averages over cycles, so the trial is the resampling unit throughout.

### Keeping the real loop hidden

Rings are planted into a **substrate**, not into the real data as recorded. The substrate is the real cleaned EEG with each trial's analysis block randomly time-reversed (p = ½) and circularly shifted. That keeps its spectrum, cross-channel covariance and non-stationarity. Any real beat-locked loop is left with a random phase and a random winding direction in every trial. Nothing in Phase 1 computes a beat-phase average of the unshuffled data. Fourier surrogates of the real data are used, but phase randomization removes beat locking by construction.

### Planted signals

All signals use the 5A sphere head model, expressed in the **recording's CMS reference** (CMS placed midway between PO3 and POz; 5A planted average-referenced signals). Each passes through the same FIR, ocular ICA projection and optional 8 Hz low-pass as the data. Filtering is temporal and ICA is spatial, so each source's time course and topography are cleaned separately. The amplitude is the electrode-space RMS radius (average reference, 0.5–30 Hz), as in 5A. See [phase1_sensitivity.py](phase1_sensitivity.py) and [planted_layouts.csv](phase1/planted_layouts.csv).

| Signal | Sources | Why |
|---|---|---|
| Separated ring | FC3/FC4 radial dipoles in quadrature (5A) | Best case for a scalp loop |
| Medial ring | 16 phase-tuned dipoles on the SMA medial walls (5A) | Realistic clock; its scalp image is a flat oval |
| Line | One radial dipole under FCz, once per beat | Phase-locked but not a loop: must **not** count as a ring |
| ERP | Bilateral auditory-cortex N1/P1 and P2 sources with different orientations, at fixed ms latencies after each beat | A sound-evoked beat-locked response |

The ERP was used as a 2 µV distractor in the screen, and on its own at 0.5, 1 and 2 µV. The 2 µV level comes from 5A's bound of about 2.5 µV for everything beat-locked in S23.

### Pipelines (24)

Reference (stored CMS / average / surface Laplacian) × band (0.5–30 Hz / +8 Hz low-pass) × fit (PCA / jPCA on the training-half beat-phase average) × pooling (all stimuli / within four tempo groups: 104–139, 158–167, 174–188 and 198–212 bpm). Code: [phase1_core.py](phase1_core.py), which Phase 2 will reuse unchanged.

## Limits

* The planted ring is a sinusoid with constant amplitude across tempi, and every stimulus shares one scalp map. That makes pooling look as good as it can. A tempo-dependent map would favor tempo groups.
* The head model is a template sphere. The medial layouts are random draws, and their flatness, which drives sensitivity, depends on that model.
* The substrate's random reversal removes any intrinsic rotational bias in the EEG, so the false-positive rates here are for a direction-neutral background. On real data the area test stays valid because its leave-one-out construction cancels unlocked rotation, but that has been checked on synthetic data only.
* The thresholds are read off a grid of 20 layouts per scenario. Medial percentages are ±11% (binomial SE at 50%).
* Single participant.

## Reproduce

Run from `experiment_5b`:

```powershell
..\.venv\Scripts\python.exe beat_grids.py
```

```powershell
..\.venv\Scripts\python.exe phase1_extract.py
```

```powershell
..\.venv\Scripts\python.exe phase1_sensitivity.py --stage screen
```

```powershell
..\.venv\Scripts\python.exe phase1_report.py --stage screen
```

```powershell
..\.venv\Scripts\python.exe phase1_sensitivity.py --stage detail
```

```powershell
..\.venv\Scripts\python.exe phase1_report.py --stage detail
```

Running times: extraction 15 s, screen 29 min, detail 44 min. The screen writes `phase1/finalists.json`, which the detail stage reads. The first screen, with area tested against the two nulls, is kept as `phase1/conditions_screen_v1_nullarea.csv`.
