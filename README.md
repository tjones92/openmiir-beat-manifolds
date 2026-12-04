# Beat-locked rotational dynamics in human scalp EEG: a hash-locked null and its biophysical explanation

**Do humans listening to or imagining music show the rotational "ring" population dynamics seen in primate medial premotor cortex, and can scalp EEG detect them?**
Using the public OpenMIIR dataset (10 participants, 64-channel EEG, 12 songs), I built a cross-validated ring detector, set its sensitivity on simulated cortical dipoles before looking at the real loops, and then ran the hash-locked rule once.

**Result.** No participant shows a ring, in perception or in imagery (0/10 in each).
- **Perception:** beat-locked structure is common (5/10 participants). Its latency (≈150–300 ms after the beat) looks like sound-evoked auditory activity, and it disappears when the music is only imagined.
- **Why the scalp can't settle the question:** simulations show that a clock on the medial wall of the supplementary motor area (SMA) would appear at the scalp as a nearly flat line (median axis ratio 0.06). The scalp can't separate such a line from auditory responses.

A one-page brief with the figure is in [report/OpenMIIR_Beat_Manifolds_Brief.pdf](report/OpenMIIR_Beat_Manifolds_Brief.pdf).

![Summary figure](report/hero_summary.png)

*(A) Ring detection on planted cortical dipoles, measured before any real loop was computed. A round, laterally placed ring is detected 80% of the time at 0.66 µV, and planted lines are never called rings (0/60). Medial SMA rings project to the scalp as near-lines (bottom). Most are detectable only as "beat-locked", not as rings, even at 4 µV. (B) Same frozen pipeline in all 10 participants. Top: held-out beat-phase decoding in perception (blue) and cued imagery (orange); filled = passes the beat-locked rule. Bottom: the signed-area test in the worse of the two split halves. A ring needs p ≤ 0.05 in both halves, and no participant gets there. (C) Audit of the dataset's version-1 audio. The local copy of the stimuli was older than an upstream fix (OpenMIIR commit 69eaf40), so the beat grids were offset or drifting for 5 of 12 stimuli in participants P01–P07 (top). Correcting this raises the v1 cohort's mean decoding z from 0.60 to 1.71, about half way to the v2 cohort's 2.78 (bottom).*

---

## 1 · The question

In macaques performing rhythmic tapping, populations in medial premotor cortex (SMA and pre-SMA) trace one circular state-space trajectory per beat interval, and the trajectory's radius scales with tempo (Gámez et al., 2019, *PLoS Biology*). That suggests a testable signature of an internal beat clock: activity that **rotates** once per beat, not just activity that is time-locked to it.

I asked whether this signature can be detected non-invasively in humans during natural music listening and imagery. The data are **OpenMIIR** (Stober et al., 2015, ISMIR): 10 participants, 64-channel BioSemi EEG at 512 Hz, 12 short songs (104–212 bpm), with five trials each of perception, cued imagery and two uncued-imagery conditions.

The main obstacle is detectability. A rotation in a small medial population has to survive volume conduction to the scalp. It also has to be told apart from auditory evoked responses, which are beat-locked by construction during listening.

## 2 · Methods, in brief

**Beat grids.** Each song's beat was mapped by hand in MIDI and checked against the audio. Every beat cycle was divided into 24 phase bins. Participant P01 contributes 59 perception trials and 1,707 beat cycles.

**Pipeline chosen blind on planted signals** ([`phase1_sensitivity.py`](experiment_5b/phase1_sensitivity.py)). Simulated sources were added to a *substrate*: P01's real cleaned EEG with each trial randomly time-reversed and circularly shifted. That keeps the spectrum and channel covariance but scrambles any real beat-locked loop.
- **Head model:** a template sphere.
- **Planted sources:**
  - a well-separated FC3/FC4 dipole pair in quadrature;
  - a 16-dipole phase-tuned population on the SMA medial walls;
  - a single beat-locked radial dipole (a *line*, which must **not** count as a ring);
  - a bilateral auditory N1/P2 ERP.
- **Pipelines:** 24 candidates (reference × band × fit × pooling).
- **Chosen:** 8 Hz low-pass, surface Laplacian, PCA on the training-half beat-phase average, all stimuli pooled.

**Decision rule.** Fit on one fixed half of the trials, test on the other, then swap halves ([`phase1_core.py`](experiment_5b/phase1_core.py) `evaluate`). Each direction gives three tests:
1. **Held-out beat-phase decoding** against trial-offset rotations (1,000 draws).
2. The same decoding against multichannel Fourier surrogates (1,000 draws).
3. **A cross-validated, leave-one-out signed-area U-statistic.** Each held-out trial's loop is crossed with the leave-one-out mean of the others, so a trial's own noise never multiplies itself. Any non-rotating beat-locked signal (a line of any size or tilt) has expected area zero, and so does unlocked rotation intrinsic to the EEG. Significance comes from sign-flipping each trial's influence term (10,000 flips).

| Outcome | Requires |
|---|---|
| **Ring present** | all 6 p-values ≤ 0.05 |
| **Beat-locked structure, no ring** | both decoding tests pass in both directions; area does not |
| **Nothing beat-locked detected** | decoding fails either test in either direction |

**Why the standard tests were replaced.** Each replacement was forced by a failure on planted data, before any real loop was computed.
- **Scale-free winding:** under a shuffle null, a strong ring leaves a residual that is itself a clean ellipse. An 8 µV ring therefore scored p ≈ 0.2–0.7.
- **Area tested against offset/Fourier nulls:** those nulls average a strong beat-locked line away, so they understate how much its held-out area varies. Lines were called rings in 20–50% of runs.
- **Sign-flipping raw per-trial terms:** anti-conservative, with 12–17% false positives per half.
- **Calibration of the final test:** 0.5–1.3% false positives per half on noise, ≤ 5% on a strong line, and 0–0.5% with both halves required.

**Hash-locked before the real run.** The rule, the pipeline and SHA-256 hashes of 30 files (data, grids, MIDI maps, code) are frozen in [`decision_rule.json`](experiment_5b/phase1/decision_rule.json). The runner, [`phase2_run.py`](experiment_5b/phase2_run.py), refuses to execute if any hash differs or if a real result already exists. The real P01 analysis was run once.

## 3 · Findings

### 3.1 Sensitivity, and the medial-wall problem
On P01's noise, the frozen rule detects (80% detection rate):

| Planted signal | Detected at |
|---|---|
| Round ring | **0.66 µV** RMS radius |
| Any loop, by its scalp minor semi-axis | **≈ 0.7 µV** |
| Beat-locked structure of any shape | **≈ 0.5 µV** |

The single-song pilot ([`experiment_5a/`](experiment_5a/)) needed 8 µV.

False positives:
- signal-free substrates: 1/100;
- planted lines at 2–8 µV: 0/60;
- a 2 µV auditory ERP alone: called a ring 20% of the time (always detected as beat-locked).

The hard case is the realistic medial clock:
- Over 20 random layouts of the SMA medial-wall population, the **median scalp axis ratio is 0.06**. Most medial clocks look like lines from the scalp.
- **Layouts with axis ratio ≥ 0.17:** all 8 are detected as rings, at 0.375–3 µV.
- **Layouts with ratio < 0.07:** 11 in total, and only 3 are detected by 4 µV.
- The rule still flags medial clocks as beat-locked: 95% at 0.5 µV.

*Interpretation:* sources on facing medial walls largely cancel at a distance. A medial rotational code reaches the scalp as an almost one-dimensional oscillation, and in perception that looks like any other beat-locked evoked response. Because of this, a null has to be stated in **minor-axis µV**, not as one number.

### 3.2 Pre-registered test (P01): nothing beat-locked detected
| One-sided p | Fit half 0 → test 1 | Fit half 1 → test 0 |
|---|---:|---:|
| Area (sign-flip) | 0.374 | 0.263 |
| Decoding vs trial-offset null | 0.008 | 0.075 |
| Decoding vs Fourier null | 0.008 | 0.080 |

Decoding passed in one direction and failed in the other, so the rule reports "nothing beat-locked detected" ([`result.json`](experiment_5b/phase2/result.json)).

**Frozen null statement:** in P01's perception data, nothing beat-locked above about 0.5 µV, and no loop with a scalp minor semi-axis above about 0.7 µV.

Caveat: this is the rule's answer on the frozen inputs, and §3.4 shows that 5 of those 12 grids were misaligned for P01. A corrected re-analysis, which is exploratory, gives the same outcome.

### 3.3 Cross-participant perception and imagery (exploratory, frozen pipeline unchanged)
All numbers use the corrected v1 inputs from §3.4.

| | Perception (song audible) | Cued imagery (cue clicks only, song imagined) |
|---|---|---|
| Ring (area test passes in both halves) | **0 / 10** | **0 / 10** |
| Beat-locked structure, no ring | 5 / 10 (P07, P09, P11, P12, P14) | 1 / 10 (P12, z = 2.05; lost when the first 4 imagined beats are dropped) |
| Decoding z across participants (N = 10; one-sided Wilcoxon vs. 0) | median **2.10**, 10/10 positive; p = 0.001 | median **0.00**, 5/10 positive; p = 0.62 |

In perception, the response latency can be estimated in some participants. There it sits about 150–300 ms after the beat, in the auditory N1–P2 range and somewhat later. It is absent without sound.

The most economical reading is that the scalp beat-locking is driven by the sound. The imagery null is limited to "nothing at the **cue** tempo": imagined tempo drifts over the 10–17 s trial, and OpenMIIR has no sound-free timing reference such as tapping.

### 3.4 Data-integrity audit: the v1 stimulus files
**The anomaly.** The frozen pooled fit found beat-locked structure in 0/5 participants who heard stimulus version 1 (P01–P07) and in 4/5 who heard version 2 (P09–P14). That is Fisher p = 0.048, computed after looking. Before reading it as an individual difference, the event timing was audited ([`explore_cohort.py`](experiment_5b/explore_cohort.py)).

**What was ruled out.** The event chain and the timing of the first-click ERP were the same in both cohorts:
- trigger to audio onset is 11.5–12.1 ms in every participant except P06 (28 ms);
- N1 at 94 vs 102 ms, and P2 at 168 vs 184 ms (v1 vs v2 medians).

**The cause.** The local OpenMIIR checkout (commit `daf0bbf`, July 2015) predates upstream commit **`69eaf40` ("fixed audio stimuli v1")**. That commit replaced exactly five full.v1 WAVs. The pre-fix files were v2 audio at a different level, which is why an earlier check had found them "sample-aligned".

**What participants actually heard.** The fixed files match the v1 metadata lengths to the millisecond:

| Stimulus | v1 music relative to the hand grid |
|---|---|
| S01 | +17.5 ms |
| S02 | +34.1 ms |
| S22 | −121.9 ms (≈ ⅓ beat) |
| S11 | ≈ 3% slower; drifts more than a beat off by the end |
| S12 | ≈ 1.5–2% slower |

That affects 52% of v1 beat cycles.

**Independent EEG check.** Within participants, comparing S22's beat-rate response phase with the S04/S14 songs puts the v1 − v2 difference at +0.31 cycles. A 122 ms early S22 predicts +0.34.

**Correction.** S01, S02 and S22 are shifted by the measured lags, and S11 and S12 are dropped (constants at [`explore_tempo.py:160`](experiment_5b/explore_tempo.py)). This raises the v1 cohort's mean pooled decoding z from **0.60 to 1.71**, against 2.78 in v2, closing about half the gap.

**Out-of-sample falsification.** Three hypotheses came from looking at P01 after the frozen run. They were written down before the cross-participant summary and tested on the 9 held-out participants ([`HELDOUT_TESTS.md`](experiment_5b/exploratory/HELDOUT_TESTS.md)):

| Hypothesis suggested by P01 | Pre-fix v1 grids | Corrected v1 grids |
|---|---|---|
| H1: tempo-group fits beat pooling | 5/9, p = 0.18 | 4/9, p = 0.63 |
| H2: the 158–167 bpm group carries the signal | 7/9, p = 0.020 (Holm 0.039) | 6/9, p = 0.049 (**Holm 0.15**) |
| H3: response phase follows tempo | 3/9, p = 0.008 | 2/9, p = 0.07 |

None survives correction for multiple tests once the timing is right. Part of their first-pass support came from the grid error itself: a constant millisecond misalignment acts like a response latency, and per-tempo fits absorb it. The frozen Phase 2 outcome is unaffected.

## 4 · What this does and does not rule out

**Ruled out**, at this design's sensitivity in P01 perception:
- a beat-locked scalp loop that is round and above about 0.66 µV RMS;
- any loop with a minor semi-axis above about 0.7 µV;
- in any of the 10 participants, any loop the frozen area test can detect.

**Not ruled out:**
- a flat medial clock, which would register as "beat-locked, no ring" and, at the scalp, can't be told apart from auditory ERPs;
- an imagery clock that follows the *imagined* rather than the cued tempo.

**Limitations:**
- The µV limits come from P01 perception only, under a template sphere head model.
- Ocular ICA for P04–P14 used automated component selection (|r| ≥ 0.5 to EOG).
- The v1 analyses drop S11 and S12 until those stimuli are re-mapped by hand.
- All cross-participant results are exploratory.

## 5 · Implications for intracranial recording

At the scalp, a medial-wall rotational clock is expected to collapse into a near-line. Such a line can't be told apart from the auditory evoked responses that make up the only beat-locked signal we could detect, and that signal vanishes once the sound stops.

Subdural and depth recordings of high-gamma activity over the SMA and pre-SMA, including interhemispheric coverage, sample local population activity before volume conduction cancels it. Recorded alongside auditory cortex, they can also separate an endogenous clock from sound-evoked responses spatially.

Combined with a timing reference that doesn't depend on sound (tapping, probe tones, or continuation after the music stops), ECoG could test the primate rotational-trajectory prediction directly in humans.

---

## Reproducing

All analysis code is in [`experiment_5b/`](experiment_5b/).
- **Python:** 3.14 in `.venv`; pinned versions in [`experiment_5a/requirements.txt`](experiment_5a/requirements.txt).
- **Data:** a local OpenMIIR checkout plus the fixed v1 WAVs in `downloads/openmiir_69eaf40_full.v1/`. Paths are set in [`experiment_5b/config.json`](experiment_5b/config.json).
- **Full commands:** each stage's report (linked below) ends with its exact commands and running times.

Regenerate the presentation layer from the existing outputs. It computes no new statistics and writes only to `report/`:

```powershell
.\.venv\Scripts\python.exe report\make_hero_figure.py
```

```powershell
.\.venv\Scripts\python.exe report\build_brief.py
```

## Repository layout

| Path | Contents |
|---|---|
| `experiment_5b/` | This study: extraction, beat grids, blind pipeline selection, frozen run, exploratory and audit analyses |
| `experiment_5a/` | Single-participant pilot (one song, single-beat geometry) and the first planted-ring positive control |
| `report/` | This presentation layer: hero figure, brief, and the scripts that build them |
| Root-level `experiment_2c…4a`, `ICA test*.py`, `*.png` | Earlier development work on P01 (single-electrode Cz beat responses, ICA cleaning, acoustic TRFs); not needed to reproduce the results above |

## Audit trail & reproducibility

The documents below are the working lab record. Each was written as its stage happened. Corrections found later were added as dated notes, and the original text was left in place. They address the analyst directly and use internal labels ("Experiment 5B", "Phase 1"). The order of events matters: every exploratory analysis was decided after the frozen run, and each was written down before its data were summarized.

| Read for | Document |
|---|---|
| **Start here:** one-page close-out of the whole study | [`SUMMARY.md`](experiment_5b/SUMMARY.md) |
| Blind pipeline selection, sensitivity curves, the three statistical changes, frozen rule | [`PHASE1.md`](experiment_5b/PHASE1.md) |
| The single hash-locked run on P01 | [`PHASE2.md`](experiment_5b/PHASE2.md) |
| v1 audio audit, corrected results, held-out tests recomputed | [`COHORT_AUDIT.md`](experiment_5b/COHORT_AUDIT.md) |
| Cued-imagery analysis | [`IMAGERY.md`](experiment_5b/IMAGERY.md) |
| Tests written down before the data were summarized | [`HELDOUT_TESTS.md`](experiment_5b/exploratory/HELDOUT_TESTS.md), [`IMAGERY_TESTS.md`](experiment_5b/exploratory/IMAGERY_TESTS.md) |
| Cross-participant exploration with the **pre-fix** v1 grids (superseded by COHORT_AUDIT) | [`EXPLORATORY.md`](experiment_5b/EXPLORATORY.md) |
| Original plan; data feasibility and condition semantics | [`PLAN.md`](experiment_5b/PLAN.md), [`PHASE0.md`](experiment_5b/PHASE0.md) |

Two statements in the record were later superseded, and both are flagged where they were corrected:
- PHASE1.md's note that the v1 and v2 audio are sample-aligned was based on the pre-fix files.
- EXPLORATORY.md's H1–H3 results use the pre-fix v1 grids.

## References

* Gámez J., Mendoza G., Prado L., Betancourt A., Merchant H. (2019). The amplitude in periodic neural state trajectories underlies the tempo of rhythmic tapping. *PLoS Biology* 17(4): e3000054.
* Stober S., Sternin A., Owen A. M., Grahn J. A. (2015). Towards music imagery information retrieval: introducing the OpenMIIR dataset of EEG recordings from music perception and imagination. *Proc. ISMIR*, 763–769.
