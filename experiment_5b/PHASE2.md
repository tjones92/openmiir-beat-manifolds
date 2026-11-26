# Experiment 5B · Phase 2 report: the frozen rule on P01's real data

**Status: DONE on 2026-11-26, run once.** The rule and pipeline frozen at the Phase 1 checkpoint ([PHASE1.md](PHASE1.md), [phase1/decision_rule.json](phase1/decision_rule.json)) were applied to P01's pooled perception data with `phase2_run.py --real`. Before it started, the runner checked the frozen status and all 30 file hashes. Its run-once guard now refuses any rerun because [phase2/result.json](phase2/result.json) exists.

## Outcome: nothing beat-locked detected

| Test (one-sided) | Fit half 0 → test half 1 | Fit half 1 → test half 0 |
|---|---:|---:|
| Area, trial sign-flip (10,000 flips) | 0.374 | 0.263 |
| Decoding vs trial-offset null (1,000 draws) | **0.008** | 0.075 |
| Decoding vs Fourier null (1,000 draws) | **0.008** | 0.080 |

The rule reports "nothing beat-locked detected" when decoding fails either null in either direction. Here it fails both nulls in direction 1.

**Frozen null statement:** in P01's pooled perception data (59 trials, 1,707 beat cycles), nothing beat-locked above about 0.5 µV. For a loop specifically, there's nothing with a scalp minor semi-axis above about 0.7 µV, or above 0.66 µV RMS radius for a round loop. These limits come from the Phase 1 detail curves of the same pipeline.

![Phase 2 result](phase2/phase2_result.png)

## What the numbers look like

| Measure | Direction 0 | Direction 1 |
|---|---:|---:|
| Held-out decoding, mean cos(error) | 0.190 | 0.098 |
| Offset null, 95th percentile | 0.117 | 0.115 |
| Fourier null, 95th percentile | 0.123 | 0.115 |
| Held-out area (Laplacian units²) | 0.012 | 0.039 |
| Held-out RMS radius / Fourier floor (median) | 1.21 | 1.57 |
| Held-out axis ratio | 0.58 | 0.92 |
| Held-out winding | 0.71 | 0.00 |
| Held-out rotation index | 0.15 | 0.37 |

* **Decoding is clearly above both nulls in direction 0 and at their edge in direction 1.** So there is a weak hint of beat-phase information that doesn't replicate across the two halves at α = 0.05. Under the frozen rule it doesn't count.
* **The area test is nowhere near significant.** In the figure, the held-out loops don't follow the training loops. Direction 0's held-out loop crosses itself, and direction 1's training loop is a flattened, irregular shape.
* **The held-out radius sits only 1.2–1.6× above the Fourier floor.** Any beat-locked signal is small relative to the trial-level noise, which fits the 0.5 µV statement.

### Reported, not used for decisions: per-tempo-group fits

The frozen rule lists per-tempo-group results as descriptive only. Phase 1 had already chosen pooling, because pooling detected a planted single-map ring about 2× better.

| Tempo-group fits (4 groups, statistics weighted by held-out cycles) | Direction 0 | Direction 1 |
|---|---:|---:|
| Held-out decoding | 0.222 | 0.217 |
| Held-out area | 0.132 | 0.095 |
| Area sign-flip p | 0.320 | 0.376 |

Fitting a separate plane per tempo group gives higher decoding in both directions than the pooled fit (0.222 / 0.217 against 0.190 / 0.098). **No null was computed for these numbers in Phase 2**, so they can't be compared with the 0.12 null percentiles above. Four separate fits on a quarter of the data each have their own null distribution. The area stays null either way.

One reading this suggests: a beat-locked response with a **fixed latency in milliseconds**, such as an auditory ERP, falls at a different beat *phase* at each tempo. Pooling across tempi smears it, and per-tempo fits recover it. A clock locked to beat phase would line up across tempi and favor pooling. The exploratory section below tests this.

## What this does and doesn't say

* It's a single participant's result under a rule chosen blind. It says P01 has nothing beat-locked large enough for this design to detect reliably, roughly 0.5 µV. It does not say P01 has no beat-locked activity.
* **Caveat found after the run ([COHORT_AUDIT.md](COHORT_AUDIT.md)).** P01 heard stimulus version 1. The repository's full.v1 WAVs that Phase 1 used to confirm the grids apply to P01 are pre-fix copies. The fixed v1 files (OpenMIIR commit 69eaf40) show what P01 heard: music shifted by +17.5 ms (S01), +34.1 ms (S02) and −121.9 ms (S22), and S11 and S12 played 2–3% slower, so their grids drift off the beat (S11 by more than a beat). About half of P01's cycles were binned on misaligned grids. The Phase 2 outcome stands as the frozen rule's answer on the frozen inputs, but those inputs were wrong for 5 of the 12 stimuli. A corrected exploratory analysis is in COHORT_AUDIT.md.
* The direction-0 decoding (p = 0.008 against both nulls) is the kind of result the two-direction rule was built to stop us over-reading. Any follow-up on it is exploratory.
* Phase 1 noted that in perception even a "ring present" result couldn't separate a clock from sound-evoked responses (Phase 3). A null makes Phase 3's clock-versus-sound contrast moot for P01 at this sensitivity, unless the exploratory checks below find something worth a new pre-specified test.

## Exploratory follow-ups (not pre-registered)

Everything below was decided **after** seeing the Phase 2 result. It's labelled exploratory and doesn't change the Phase 2 outcome. It runs in separate scripts and writes to `exploratory/`. No hashed file is edited.

1. Tempo-group decoding against its own offset and Fourier nulls, broken down by tempo group, plus a check of whether the beat-locked waveform behaves like a fixed-latency auditory ERP.
2. The same pipeline on the other OpenMIIR participants: does tempo-group decoding beat pooled decoding consistently, and does the area test stay null?

Results: [EXPLORATORY.md](EXPLORATORY.md).

## Reproduce

Run from `experiment_5b`. The real run is blocked by its guard now. Delete nothing to get around it.

```powershell
..\.venv\Scripts\python.exe phase2_run.py --dry-run --seed 0
```

Outputs: [phase2/result.json](phase2/result.json), [phase2/phase2_result.png](phase2/phase2_result.png), `phase2/nulls.npz` (all null draws and the observed measures), [phase2/real_run.log](phase2/real_run.log). Running time: 22 s.
