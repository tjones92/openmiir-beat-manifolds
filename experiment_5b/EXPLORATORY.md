# Experiment 5B · Exploratory follow-ups to Phase 2 (not pre-registered)

**Status: exploratory, 2026-11-26.** Everything here was decided after seeing the Phase 2 result ([PHASE2.md](PHASE2.md)). It doesn't change the Phase 2 outcome for P01 ("nothing beat-locked detected"). It runs the frozen pipeline unchanged (`lp/laplacian/pca`, same split, same `phase1_core.py`) in new scripts that write only to `exploratory/`. No hashed file was edited.

**Hypotheses and tests were fixed before the cross-participant summary**, with P01 held out as the discovery participant: [exploratory/HELDOUT_TESTS.md](exploratory/HELDOUT_TESTS.md). The primary tests use the 9 other participants. The latency test was amended once along the way; that's explained in the same file and below.

> **Update (same day):** the v1 participants' grids (P01–P07) were partly wrong. The local copy of the dataset had pre-fix v1 audio. With corrected v1 inputs, H1 disappears (p = 0.63), and H2 (p = 0.049) and H3 (2/9) no longer survive correction: see [COHORT_AUDIT.md](COHORT_AUDIT.md). In cued imagery, beat-locked structure doesn't survive in any participant: see [IMAGERY.md](IMAGERY.md). The tables below use the original grids.

## Short answer

| | Hypothesis (from P01) | Held-out result, N = 9 | Verdict |
|---|---|---|---|
| H1 | Fitting per tempo group decodes better than pooling | 5 of 9 better, median Δz +0.58, Wilcoxon p = 0.18 | **Not replicated** |
| H2 | The 158–167 bpm group (S04, S14, S22) carries the decoding | 7 of 9, median Δz +0.74, Wilcoxon p = 0.020 (Holm 0.039), sign test p = 0.09 | **Replicated, modestly** |
| H3 | Response phase shifts with tempo (fixed latency) | 3 of 9 at p ≤ 0.05, binomial p = 0.008 (Holm 0.025). One of the three (P04) has its fit at the grid edge; without it, 2 of 9, p = 0.07 | **Weak** |
| Ring | Area passes, more often in higher-SNR participants | 0 of 9 pass in both halves (pooled or tempo). Better-half area p falls with SNR (ρ = −0.68, p = 0.04) | **No ring anywhere; a trend only** |

* **Beat-locked structure is common across participants, but it isn't a ring.** With the pooled frozen fit, 4 of the 9 held-out participants reach "beat-locked structure, no ring" (P09, P11, P12, P14). With tempo-group fits, 5 do (P07, P09, P11, P12, P14). No participant passes the area test in both halves.
* **What the evidence favors:** a stimulus-driven response strongest for one set of songs, with phase that seems to shift with tempo at a latency of roughly 150–330 ms. That reads more like a sound-evoked response than a clock locked to beat phase. But the latency test is weak with 8 songs, and the evidence is thin.
* **P01 isn't unusual.** In the pooled frozen fit it's one of six "nothing detected" participants out of ten. Its tempo-group decoding (z 3.3) is among the highest.

Figure: [exploratory/summary.png](exploratory/summary.png). Per participant: `exploratory/<P>/tempo.png`. Table: [exploratory/summary.csv](exploratory/summary.csv). Statistics: [exploratory/summary.json](exploratory/summary.json).

![Summary](exploratory/summary.png)

## Per participant

Decoding z = (observed − null mean) / null SD. It's averaged over the offset and Fourier nulls and both split directions, each fit against its own 1,000 + 1,000 null draws. "Outcome" applies the Phase 2 rule to that fit.

| | Pooled z | Pooled outcome | Tempo z | Tempo outcome | Area p, pooled (both halves) | z, 158–167 bpm | τ (ms) [95% CI] | p_tempo | p_locked |
|---|---:|---|---:|---|---|---:|---|---:|---:|
| P01 (discovery) | 2.12 | nothing | 3.26 | beat-locked | 0.37 / 0.26 | 2.96 | 326 [227, 507] | 0.039 | 0.060 |
| P04 | −0.63 | nothing | 0.45 | nothing | 0.68 / 0.74 | 0.85 | −300 (edge) [−300, 600] | 0.018 | 0.010 |
| P05 | −1.48 | nothing | 0.22 | nothing | 0.71 / 0.54 | 0.92 | 600 (edge) [−298, 600] | 0.065 | 0.100 |
| P06 | 0.95 | nothing | 1.62 | nothing | 0.84 / 0.89 | 1.06 | 337 [−300, 600] | 0.80 | 0.99 |
| P07 | 2.06 | nothing | 3.35 | beat-locked | 0.17 / 0.21 | 3.15 | 251 [10, 375] | 0.032 | 0.015 |
| P09 | 1.97 | beat-locked | 2.55 | beat-locked | 0.063 / 0.91 | 1.36 | 135 [15, 234] | 0.24 | 0.015 |
| P11 | 2.32 | beat-locked | 2.04 | beat-locked | 0.13 / 0.30 | 2.00 | −95 [−300, 386] | 0.45 | 0.005 |
| P12 | 3.79 | beat-locked | 2.54 | beat-locked | 0.42 / 0.94 | 3.08 | 168 [103, 242] | 0.091 | 0.005 |
| P13 | 1.97 | nothing | 1.34 | nothing | 0.085 / 0.24 | 0.40 | −231 [−300, 600] | 0.24 | 0.16 |
| P14 | 3.83 | beat-locked | 3.35 | beat-locked | 0.028 / 0.073 | 2.16 | 155 [77, 329] | 0.012 | 0.005 |

## 1. Tempo-group decoding against its own nulls (H1)

In P01, tempo-group fits decode at 0.222 / 0.217 against null 95th percentiles of about 0.11. That passes both nulls in both directions (worst p = 0.002), where the pooled fit fails. The fresh nulls reproduce Phase 2's pooled p-values (0.069 / 0.073 against 0.075 / 0.080).

**It doesn't generalize.** Across the 9 held-out participants, tempo-group fits beat pooled fits in only 5 (Wilcoxon p = 0.18). In the participants with the strongest pooled decoding (P12, P14, P11, P13), pooling does better. That's what Phase 1's planted-data comparison predicted for a response with one scalp map. Tempo-group fits help mainly where pooled decoding is weak (P04, P05, P06 go up; P01 and P07 go up most).

## 2. Which tempo groups decode (H2)

The 158–167 bpm group is the best or near-best group in most participants. It has the highest z in 5 of 9 held-out participants, and in 7 of 9 it beats the mean of the other three groups (Wilcoxon p = 0.020).

* **Not a data-quantity artifact.** This group has 102 cycles per set of trials. The 198–212 bpm group has 149 and decodes worse, and the 104–139 bpm group has 28.
* **What's in the group:** S04 and S14 (Mary Had a Little Lamb, with and without lyrics) and S22 (Harry Potter). Two of the three are the same simple, isochronous quarter-note melody, so the group effect may be about **those songs** (regular, strong onsets on every beat) rather than about tempo. The design can't separate the two with one tempo group per song set.
* At this tempo (inter-beat interval 360–380 ms), a response at about 150–300 ms fits inside one beat without overlapping the next. At 198–212 bpm (about 285 ms) it would overlap. That's one possible reason, but it's a guess.

## 3. Fixed latency (ERP) or fixed phase? (H3)

**Method.** A response at a fixed delay τ after each beat sits at beat phase −τ/IOI, so the phase of its beat-rate component falls linearly with beat rate. A response locked to beat phase keeps the same phase at every tempo.

1. Per stimulus, the beat-rate Fourier coefficient of the beat-phase average (all channels, Laplacian) is projected onto the common scalp pattern.
2. τ is fitted by circular regression of that phase on beat rate, searching −300 to 600 ms.
3. **p_tempo** asks whether the phase depends on tempo at all. **p_locked** asks whether there's a consistent beat-rate response at all, against trial-offset draws.

**Validation on planted signals** (P01 substrate):

| Planted signal | Fitted τ | p_tempo | p_locked |
|---|---|---:|---:|
| Single-peak ERP at 150 ms | 171 ms [137, 212] | < 0.001 | 0.005 |
| N1/P2 ERP (100 / 180 ms) | 203 ms [102, 390] | < 0.001 | 0.005 |
| Beat-phase-locked sinusoid | −5 ms [−18, 7] | 0.23 | 0.005 |
| No signal | 600 ms (edge), full-width CI | 0.51 | 0.80 |

**Amendment.** The first version shuffled beat rate across all 12 stimuli. P04's τ hit the grid edge (−300 ms) with a full-width CI yet had p_tempo = 0.004, which exposed the problem. The lyrics and no-lyrics versions of a song share both tempo and any song-specific phase, so splitting them under the shuffle credits song identity to tempo. H3 now shuffles beat rate across the **8 songs**. This was fixed before any cross-participant statistic was computed, and the old value is kept as `p_tempo_stimulus_shuffle`. With the fix, P01's p_tempo went from 0.025 to 0.039.

**Results.**

* **A consistent beat-rate response exists in most participants:** p_locked ≤ 0.05 in 6 of 9 held-out participants.
* **Phase depends on tempo in 3 of 9** (P04, P07, P14). P04's best fit is at the edge of the grid, so its p_tempo doesn't reflect a credible latency. Without P04, it's 2 of 9 (binomial p = 0.07).
* **Where τ is well determined,** it falls at 135–326 ms: P14 155 [77, 329], P12 168 [103, 242], P09 135 [15, 234], P07 251 [10, 375], and P01 326 [227, 507]. That's the auditory N1–P2 range and somewhat later. No participant has a well-determined τ near 0, which is what a beat-phase-locked clock would give.
* **Waveforms:** in P14 (`exploratory/P14/tempo.png`), the group averages plotted in ms after the beat show peaks at about 280–380 ms in three groups. That alignment is closer in ms than in beat phase, but it isn't clean.

**Reading.** The evidence leans toward a sound-evoked response at a fixed latency of roughly 150–300 ms, not a clock locked to beat phase. It's weak, because 8 songs over 1.7–3.5 Hz is a narrow lever arm. The cleanest participants (P14, P12) point the same way. This is the Phase 3 question (clock vs sound), and it needs a design with a wider tempo range or imagery data to settle.

## 4. Area / ring across participants

* **No participant** passes the area test in both halves, pooled or tempo-group. The closest is P14 (0.028 / 0.073).
* The better half's area p does fall with SNR (held-out radius / Fourier floor; ρ = −0.68, p = 0.04). That's expected for any beat-locked signal with a little ellipticity, because the held-out radius and the area aren't independent. It isn't evidence of a ring.
* Phase 1's detection limits (0.66 µV round ring, about 0.7 µV minor semi-axis, about 0.5 µV beat-locked) were measured on **P01's** noise. They don't transfer to other participants without their own planted-signal runs.

## Things to know before reading more into this

* **Cohort difference.** The pooled frozen fit detects beat-locked structure in **4 of 5** participants from the stimulus-v2 cohort (P09, P11, P12, P14) and **0 of 5** from the v1 cohort (P01, P04, P05, P06, P07). 4/5 vs 0/5 is p = 0.048 by Fisher's exact test (two-sided), computed after looking. **Audited in [COHORT_AUDIT.md](COHORT_AUDIT.md).**

  Two corrections to what this paragraph first said:
  * A constant offset in milliseconds *does* hurt the pooled fit. It lands at a different beat phase at each tempo, like an ERP latency.
  * The "sample-aligned" full.v1 files that PHASE1.md checked are the repository's **pre-fix** copies (commit daf0bbf). A later commit replaced exactly those five files, so they aren't necessarily what P01–P07 heard.

  Event jitter was ruled out: the audit found no cohort difference in event timing or first-click ERPs.
* **Preprocessing for P04–P14 is automated.** Each participant's ocular ICA was refit with your P01 recipe. On P01 the refit is bit-identical (unmixing difference 0.0), and extraction matches Phase 1 to 0.0 µV. Components with |r| ≥ 0.5 to any EOG channel were removed. That reproduces your P01 choice [0, 1]; MNE's own z > 3 flag would also have taken component 3, which you'd kept. Every participant lost component 0 plus at most one more (P05 lost only 0). Nobody looked at these components by eye.
* **Bad channels** come from the OpenMIIR files (61–64 scalp channels per participant). For P09–P14, EXG5/EXG6 (typed `eeg` in the files) were excluded from the ICA and the analysis. An inactive average-reference projector listing them was removed from the ICA's copy only; it never changed the data.
* **One trial skipped per participant:** S12 trial 1, whose 10 s filter padding runs off the start of the recording, as for P01.
* **Many comparisons.** Six fits × 10 participants, plus latency, were all looked at. Only H1–H3 were tested formally, and they were fixed before the summary.

## Reproduce

Run from `experiment_5b`. One participant at a time: the machine has 7 GB of RAM, and the ICA fit loads the whole recording.

```powershell
..\.venv\Scripts\python.exe explore_extract.py --subject P01 --check
```

```powershell
..\.venv\Scripts\python.exe explore_extract.py --subject P04
```

```powershell
..\.venv\Scripts\python.exe explore_tempo.py --subject P04
```

```powershell
..\.venv\Scripts\python.exe explore_summary.py
```

Per participant: ICA fit and extraction take 2–5 min, and the tempo analysis about 1.5 min. P01 uses `phase1/perception_states.npz` read-only. Others write to `exploratory/states/`, `exploratory/ica/` and `exploratory/<P>/`. Logs are in `exploratory/logs/`; the first run's latency numbers are superseded by `all_subjects_run2.log` and `all_subjects_run3.log`.
