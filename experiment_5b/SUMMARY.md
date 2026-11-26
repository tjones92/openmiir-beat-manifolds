# Experiment 5B · Final summary

**Closed 2026-11-26.** The question: does EEG during music perception contain a beat-locked rotational loop (a "ring") — the scalp signature of an internal beat clock? The answer here, from OpenMIIR's 10 participants, is no.

## Bottom line

1. **Pre-registered test (P01): nothing beat-locked detected.** The rule was frozen on planted signals before any real loop was computed, then run once. Held-out decoding passed both nulls in one split direction (p = 0.008) and failed in the other (p = 0.075 / 0.080). The area test was null (p = 0.37 / 0.26). The frozen null statement: nothing beat-locked above about 0.5 µV. But P01's inputs turned out to be wrong for 5 of 12 stimuli (point 4).
2. **No ring in any participant, in any analysis.** Across 10 participants, pooled and tempo-group fits, original and corrected grids, perception and imagery, no participant passes the area test in both halves.
3. **Beat-locked structure (no ring) is common in perception, and it looks sound-driven.**
   - With correct grids, 5 of 9 held-out participants pass the frozen rule as "beat-locked structure, no ring".
   - Where its latency can be estimated, it sits about 150–300 ms after the beat, in the auditory N1–P2 range and somewhat later.
   - In cued imagery, with no sound, it's gone. Of the four clearest perception participants, only P12 shows anything, and that doesn't survive dropping the first 4 imagined beats. Across all 10 the median z is 0.00.
4. **The v1 stimuli in the local dataset copy were wrong.**
   - The OpenMIIR checkout (commit daf0bbf) predates the commit "fixed audio stimuli v1" (69eaf40), which replaced 5 files.
   - P01–P07 actually heard S22's music 122 ms early, S01 and S02 17–34 ms late, and S11 and S12 2–3% slower.
   - Phase 1's statement that "the maps apply to P01 unchanged" was based on the pre-fix files and is superseded.
   - Correcting it closes about half of the apparent v1/v2 cohort difference (mean pooled z 0.60 → 1.71, against 2.78 in v2).
5. **What P01 suggested doesn't replicate.** Three hypotheses came from looking at P01 after Phase 2: tempo-group fits beat pooling, the 158–167 bpm group carries the signal, and phase follows tempo. Tested on the 9 held-out participants with corrected v1 inputs:
   - H1: p = 0.63.
   - H2: p = 0.049, Holm 0.15.
   - H3: 2 of 9, p = 0.07.

   None survives correction. Their first-pass support came partly from the v1 grid error: a constant millisecond misalignment acts like a latency, which per-tempo fits absorb.

## What this does and doesn't rule out

* **It rules out**, at this design's sensitivity, a beat-locked scalp loop of the size Phase 1 could detect in P01. That's a round ring above about 0.66 µV RMS, or any loop with a minor semi-axis above about 0.7 µV. Those limits are P01-specific and were measured on planted signals placed on the grids themselves.
* **It doesn't rule out a flat medial clock.** Phase 1 showed the median planted SMA clock is nearly a line on the scalp (axis ratio 0.06). It would register as "beat-locked, no ring", which is what perception shows, but there it's indistinguishable from auditory ERPs.
* **It doesn't rule out an imagery clock that follows the imagined tempo.** Condition 2 has no timing reference after the cue, so tempo drift smears phase. The imagery null is "nothing at the cue tempo". Conditions 3 and 4 have no anchor at all.
* Separating a clock from sound responses needs a timing reference without sound: tapping, probe tones, or a measured imagined tempo. OpenMIIR doesn't have one. That's the design requirement for any Phase 3.

## Open items

1. **Hand-map the v1 versions of S11 and S12.** The fixed files are in `downloads/openmiir_69eaf40_full.v1/`. Until then, every v1 analysis (P01–P07) drops these two stimuli, about 20% of the cycles. Expected effect on the conclusions here: small. v1 decoding z rises about 12% if the signal is spread evenly. It might flip P06 (borderline) in perception, and it can't plausibly change the ring, imagery or H1–H3 results. Needed before reusing v1 data.
2. **Update the local OpenMIIR checkout** past commit 69eaf40, or keep the downloaded fixed files next to it, so nothing else picks up the pre-fix full.v1 WAVs. PHASE1.md still describes them as sample-aligned (superseded here, in COHORT_AUDIT.md and in PHASE2.md).
3. **Sensitivity for other participants and for imagery wasn't measured.** The planted-signal limits (0.5 / 0.66 / 0.7 µV) are P01 perception only. Null statements for anyone else can't be given in µV.
4. **Data-quality flags:**
   - P05 has heavy movement (coughing) artifacts, per the dataset's own notes.
   - P06's trigger-to-audio-onset gap is 28 ± 4.5 ms, against about 12 ± 1.7 ms elsewhere. That's harmless at beat rates but unexplained.
   - The ocular ICA for P04–P14 used automated component selection (|r| ≥ 0.5 to EOG). It reproduces your P01 choice exactly, but nobody inspected the others by eye.
5. **The "beat-locked, no ring" perception signal** could be tested properly as a sound-evoked response: an ERP/TRF model of the stimulus onsets, then asking whether anything beat-locked remains after it. That's the natural Phase 3 in perception, and it would need its own frozen plan.

## Record

| Document | What it holds |
|---|---|
| [PLAN.md](PLAN.md), [PHASE0.md](PHASE0.md) | Original plan; Phase 0 feasibility (2.1 µV estimate) |
| [PHASE1.md](PHASE1.md) | Pipeline and rule chosen blind on planted rings; frozen with 30 file hashes. Its v1/v2 audio statement is superseded |
| [PHASE2.md](PHASE2.md) | The one real run on P01, plus the post-hoc grid caveat |
| [EXPLORATORY.md](EXPLORATORY.md), [exploratory/HELDOUT_TESTS.md](exploratory/HELDOUT_TESTS.md) | Tempo-group, latency and cross-participant analyses; tests fixed before the summary, with P01 as the discovery participant |
| [COHORT_AUDIT.md](COHORT_AUDIT.md) | Event timing, first-click ERPs, the v1 audio fix, corrected v1 results, held-out tests recomputed |
| [IMAGERY.md](IMAGERY.md), [exploratory/IMAGERY_TESTS.md](exploratory/IMAGERY_TESTS.md) | Cued-imagery check, with tests fixed before analysis |

The order of events matters for reading the exploratory numbers. Every follow-up was decided after the Phase 2 result. Each was written down before its data were summarised, and two amendments were made mid-way and documented where they happened: the song-level latency shuffle, and the v1 audio correction for imagery. Nothing here changes the frozen Phase 2 outcome.
