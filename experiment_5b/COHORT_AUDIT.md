# Experiment 5B · Cohort audit: v1 (P01–P07) vs v2 (P09–P14) stimulus timing

**Status: exploratory, 2026-11-26.** Why: the frozen pooled fit finds beat-locked structure in 0/5 v1 participants and 4/5 v2 participants ([EXPLORATORY.md](EXPLORATORY.md)). Before reading that as an individual difference, or reusing P01's sensitivity numbers, this checks whether v1 and v2 share the same stimulus timing relative to the audio-onset event 1000. Code: [explore_cohort.py](explore_cohort.py). Outputs: `exploratory/cohort/`.

## Short answer

* **No trigger jitter and no global v1 offset.**
  * Trigger to audio onset is 11.5–12.1 ms (SD 1.4–2.0) in every participant of both cohorts. The one outlier is P06, at 27–28 ms (SD 4–5).
  * The first-click ERP has the same timing in both cohorts: N1 at 94 vs 102 ms median, P2 at 168 vs 184 ms, and the same per-trial jitter (robust SD 23 ms in both, resolution 4 ms).
* **But the v1 stimuli in this repository copy are not what v1 participants heard.**
  * The local OpenMIIR checkout is commit **daf0bbf** (Jul 2015). Commit **69eaf40** "fixed audio stimuli v1" (Oct 2015) later replaced exactly the five full.v1 WAVs: S01, S02, S11, S12 and S22. In daf0bbf those five are the v2 audio at a different level, which is why Phase 1 found them "sample-aligned".
  * The v1 **cue** files, and the v1 metadata, have a different cue for those five:

    | Stimulus | v1 cue clicks | v2 cue clicks | v1 − v2 cue length |
    |---|---|---|---:|
    | S01 / S11 | 210 bpm | 212 bpm | +18 / +16 ms |
    | S02 / S12 | 186 bpm | 189 bpm | +36 / +31 ms |
    | S22 | 176 bpm | 166 bpm | **−136 ms** |

  * The fixed S22 is 21 KB (0.12 s) smaller in the commit. That matches the v1 metadata's 122 ms shorter S22.
  * So P01–P07 most likely heard the music start 136 ms earlier on S22, and 16–36 ms later on the other four, than the hand grids (mapped on v2 audio) assume.
* **The EEG half-agrees.**
  * Cross-correlating each participant's response over the music section with the v2 template puts S22 **117–242 ms early in all 5 v1 participants** (median −129 ms; predicted −136 ms). The v2 participants sit around 0. S01 and S02 match their small predictions; S11 and S12 are too noisy. Unaffected stimuli sit near 0 in both cohorts.
  * But shifting the v1 grids by the predicted amounts does **not** improve decoding. For P01 and P07 it lowers the 158–167 bpm group's decoding (P01 z 2.9 → 1.1, P07 3.4 → 1.7), about as much as the same shift lowers it for v2 participants, where it is certainly wrong (P12 3.1 → −0.3, P14 2.1 → 0.7). If v1 really heard S22 136 ms early, the shift should have helped.
  * Pooled decoding with the shift: P06 improves enough to pass, P04 and P05 improve slightly, P01 gets worse, and P07 is mixed.
* **Settled by the fixed audio.** The five full.v1 WAVs at commit 69eaf40 were downloaded with your OK (11.4 MB, `downloads/openmiir_69eaf40_full.v1/`) and compared with the v2 files your grids were mapped on.
  * Their lengths match the v1 metadata to the millisecond, so these are what P01–P07 heard. Each starts with the v1 cue file exactly (r = 1.00).

  | Stimulus | v1 music relative to the grid | Evidence | Cycles per trial |
  |---|---|---|---:|
  | S01 | **+17.5 ms** | same music, r = 1.00 | 45 |
  | S02 | **+34.1 ms** | same music, r = 1.00 | 22 |
  | S22 | **−121.9 ms** | same music, r = 1.00 | 42 |
  | S11 | **~3% slower**: lag grows from +100 ms at 3 s to +425 ms at 13 s | windowed lags | 46 |
  | S12 | **~1.5–2% slower**: +90 to +135 ms over 4–7 s | windowed lags | 23 |

  * So for v1 participants the S11 grid drifts more than a beat off by the end (scrambled), S12 drifts about half a beat, and S22 sits a third of a beat off.
  * Together that's 178 of 341 cycles per set of trials (52%) with some error, and about 27% (S11 plus S22) with a large one.
* **The EEG agrees with the audio once the test has enough power.** Within each participant, compare the phase of S22's beat-rate response with S04/S14's. The v1 − v2 difference is **+0.31 cycles**, against **+0.34** predicted for a 122 ms early S22 (circular means over 5 participants per cohort; wide scatter). The earlier decoding comparison, which favored the unshifted grid, rested on 5 trials of one stimulus per participant and was too noisy to arbitrate.

![Cohort audit](exploratory/cohort/cohort_audit.png)

## What this means for the cohort split

* The split **can't** come from trigger jitter or a system-wide timing difference.
* It **plausibly** comes in part from the v1 grids. Half the v1 cycles carry some timing error, and S11 is fully scrambled. The corrected analysis keeps the frozen pipeline but changes the v1 inputs: shift S01, S02 and S22 by the measured lags and drop S11 and S12 (`explore_tempo.py --v1-audio-fix`). Results are below.
* **P05** is a poor-quality recording by the dataset's own notes: "many movement artifacts due to coughing", no bad channels marked, no ICA saved by the authors. Its pooled z of −1.5 is likely noise. That leaves 0 of 4 usable v1 participants against 4 of 5 v2.
* P06's event chain differs (trigger to onset 28 ms, SD 4.5 ms against about 12 ms, SD 1.7 elsewhere). The extra ~2 ms of SD is too small to matter at beat rates.

Every v1 result computed with the original grids carries this error. That includes **P01's Phase 2 input** (noted in [PHASE2.md](PHASE2.md)): about half of P01's 1,707 cycles were binned on misaligned grids, and S11's 230 cycles were effectively unaligned. Phase 1's sensitivity numbers came from planted signals placed on the grids themselves, so they don't carry this misalignment. A real signal in P01 would.

## Corrected v1 analysis

v1 participants are rerun with S01, S02 and S22 shifted by the lags measured on the fixed audio, and S11 and S12 dropped (`--v1-audio-fix`; 48 of 59 trials). v2 participants are unchanged.

| | Pooled z, original grids | Pooled z, corrected | Tempo − pooled z, original → corrected | Rule outcome, corrected |
|---|---:|---:|---|---|
| P01 | 2.11 | 2.18 | +1.15 → +0.73 | nothing detected (direction 1 fails) |
| P04 | −0.62 | 1.05 | +1.08 → +0.54 | nothing detected |
| P05 | −1.48 | 0.14 | +1.70 → +0.43 | nothing detected |
| P06 | 0.95 | 2.02 | +0.67 → +1.60 | nothing detected (borderline) |
| P07 | 2.06 | 3.17 | +1.28 → **−1.02** | **beat-locked, no ring** |
| v1 mean | 0.60 | **1.71** | | 1 of 5 |
| v2 mean | 2.78 | (unchanged) | | 4 of 5 |

* **The grid error explains about half the cohort gap.** It also explains most of v1's "tempo groups help" signature. A constant ms misalignment acts like a latency, which per-tempo fits partly absorb.
* **The rest of the gap remains** (1.7 vs 2.8). Possible reasons: fewer usable cycles in v1 (S11 and S12 dropped), P05's poor recording, or real individual differences. With 5 per cohort it can't be separated further.

**Held-out tests (N = 9) recomputed with the corrected v1 inputs** (`exploratory/summary_v1audio.*`):

| | Original v1 grids | Corrected v1 grids |
|---|---|---|
| H1: tempo groups beat pooling | 5/9, p = 0.18 | 4/9, p = 0.63 |
| H2: the 158–167 bpm group carries it | 7/9, p = 0.020 (Holm 0.039) | 6/9, p = 0.049 (**Holm 0.15**) |
| H3: phase follows tempo | 3/9, p = 0.008 | 2/9, p = 0.07 |
| Pooled rule passes | 4/9 | 5/9 |
| Ring (area, both halves) | 0/9 | 0/9 |

Once the v1 timing is right, none of the three hypotheses P01 suggested survives correction for testing three hypotheses.

## Details

**Event chain.** Trigger (stim × 10 + condition) to the next 1000 event, conditions 1 and 2, 60 trials each:

| | P01 | P04 | P05 | P06 | P07 | P09 | P11 | P12 | P13 | P14 |
|---|---|---|---|---|---|---|---|---|---|---|
| cond 1, ms | 11.5 ± 1.6 | 12.1 ± 1.9 | 11.9 ± 1.5 | **28.3 ± 4.2** | 11.8 ± 2.0 | 11.9 ± 1.9 | 12.0 ± 1.7 | 12.1 ± 1.8 | 12.0 ± 1.8 | 11.7 ± 1.6 |

The OpenMIIR preprocessing notebooks merge trials with detected audio onsets (`check_trial_audio_onset_merge(use_audio_onsets=True)`), so 1000 marks the sound, not a software trigger.

**First-click ERP.** The first cue click follows silence and has the same timing in every file. Signal: average reference, fronto-central cluster (Fz, F1, F2, FC1, FCz, FC2, Cz, C1, C2), 0.5–20 Hz, 119 trials per participant (conditions 1 and 2):

| | N1 ms | N1 µV | P2 ms | P2 µV | per-trial lag, robust SD ms |
|---|---:|---:|---:|---:|---:|
| v1 median | 94 | −1.7 | 168 | 2.9 | 23 |
| v2 median | 102 | −2.8 | 184 | 2.9 | 23 |

**Music-section lag.** Per participant and stimulus, the lag (±300 ms) that best aligns that participant's condition-1 average over the music section with the mean of the v2 participants (leave-one-out for v2). Correlations are weak (median r 0.1–0.3), so single values that hit ±300 ms are noise. Medians, v1 cohort: S01 +16 (pred. +18), S02 +31 (+36), S22 −129 (−136), S11 −285 and S12 +102 (noise); unaffected stimuli −20 to +8. In v2, all medians are near 0 except the noisy S01 and S03. The condition-2 cue-section control isn't informative: the cue is short, and its click tempo differs between versions, so there's no single lag to find.

**Decoding with the shifted v1 grids.** `explore_tempo.py --v1-cue-fix` shifts the five grids by the metadata cue difference. It doesn't fit anything to the EEG. Outputs are in `exploratory/<P>_v1cuefix/`.

| | Pooled decoding, grid → shifted | Tempo-group decoding, grid → shifted |
|---|---|---|
| P01 | 0.190 / 0.098 → 0.109 / 0.082 | 0.222 / 0.217 → 0.169 / 0.185 |
| P04 | −0.079 / −0.003 → 0.050 / 0.094 | 0.010 / 0.049 → 0.043 / 0.057 |
| P05 | −0.090 / −0.124 → −0.035 / −0.068 | 0.035 / −0.009 → −0.009 / 0.039 |
| P06 | 0.020 / 0.091 → **0.144 / 0.114 (passes the rule)** | 0.012 / 0.171 → 0.152 / 0.139 |
| P07 | 0.142 / 0.102 → 0.218 / 0.079 | 0.175 / 0.208 → 0.128 / 0.178 |

## Reproduce

Run from `experiment_5b`, one participant at a time:

```powershell
..\.venv\Scripts\python.exe explore_cohort.py --extract P04
```

```powershell
..\.venv\Scripts\python.exe explore_cohort.py --analyze
```

```powershell
..\.venv\Scripts\python.exe explore_tempo.py --subject P04 --v1-cue-fix
```
