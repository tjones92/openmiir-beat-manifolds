# Experiment 5B · Imagery check: does beat-locked structure survive without sound?

**Status: exploratory, 2026-11-26.** The tests were fixed in [exploratory/IMAGERY_TESTS.md](exploratory/IMAGERY_TESTS.md) before any imagery EEG was analysed. That includes one amendment, made before any imagery result was read: v1 participants use the grids corrected from the fixed v1 audio, with S11 and S12 dropped ([COHORT_AUDIT.md](COHORT_AUDIT.md)).

## Short answer: no

In cued imagination (OpenMIIR condition 2), the cue clicks play and the participant imagines the song in silence. The frozen pipeline finds **no beat-locked structure at the cue tempo** there.

| | Test | Result |
|---|---|---|
| M1 | Participants with beat-locked perception (P09, P11, P12, P14) keep it in imagery | **1 of 4**: P12 passes (decoding p 0.020–0.030 in both directions, area null). It doesn't hold when the first 4 imagined beats are dropped (p 0.07–0.10) |
| M2 | Imagery decoding above chance across all 10 participants | median z **0.00**, 5/10 positive, Wilcoxon p = 0.62, sign test p = 0.62. Dropping the first 4 beats: median z −0.51, p = 0.84 |
| M3 | A ring without sound | **0 of 10** pass the area test in both halves |

Pooled imagery decoding z per participant (frozen window):

| P01 | P04 | P05 | P06 | P07 | P09 | P11 | P12 | P13 | P14 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | 0.83 | 0.00 | −1.95 | −0.56 | −0.48 | 0.45 | **2.05** | −1.20 | 0.39 |

Compare perception, where 4 of 5 v2 participants pass with z of 2.0–3.8. With the same M2 test (one-sided Wilcoxon against 0, all 10 participants, corrected v1 inputs from `exploratory/summary_v1audio.csv`), perception decoding has median z 2.10, 10/10 positive, p = 0.001. This comparison was computed on 2026-12-04 for the brief.

Tempo-group fits don't change the picture. The only z above 2 is P04 (2.65), which falls to 1.55 without the first 4 beats. The secondary run with metadata-estimated v1 shifts (`*_c2_v1cuefix`) also finds nothing in any v1 participant.

## What it means

* **The perception decoding needs the sound.** The participants whose perception data decode beat phase most clearly (P12, P14 at z ≈ 3.8) show nothing reliable once the beat sounds stop. The perception signal is most simply read as sound-evoked responses at a latency of about 150–300 ms, which matches the latency estimates in [EXPLORATORY.md](EXPLORATORY.md).
* **P12 is the one hint of something internal.** It's weak (z = 2.05) and depends on the first beats after the cue. Those are where an imagined beat would be best phase-locked to the cue, but also where late cue-evoked activity could still sit. It isn't enough to claim anything.
* **This null is weaker than a pass would have been.** Imagined tempo drifts from the cue tempo over 10–17 s, smearing beat phase, so a clock that tracks the *imagined* tempo would be missed. The fair statement is: no beat-locked structure at the cue tempo during cued imagery, in any participant, by the frozen pipeline. There's no planted-signal sensitivity for imagery, so this can't be stated in µV.
* **It doesn't settle the clock question.** A test that could would need a timing reference during imagery: tapping, a probe tone, or a measured imagined tempo. OpenMIIR doesn't provide one for these trials.

## Data

* Condition 2 (cued imagination), 60 trials per participant, none skipped. The windows run from the cue onset to the boundary beat + 1 s, and every one ends at least 5.9 s before the next trial (condition 3 of the same stimulus).
* Same ICA and preprocessing as perception for each participant.
* Conditions 3 and 4 aren't used: they have no external timing, so beat phase isn't defined.
* v1 participants: S01, S02 and S22 are shifted by the lags measured on the fixed v1 audio, and S11 and S12 are dropped (48 trials).

## Reproduce

Run from `experiment_5b`:

```powershell
..\.venv\Scripts\python.exe explore_extract.py --subject P12 --cond 2
```

```powershell
..\.venv\Scripts\python.exe explore_tempo.py --subject P12 --cond 2
```

```powershell
..\.venv\Scripts\python.exe explore_tempo.py --subject P04 --cond 2 --v1-audio-fix
```

```powershell
..\.venv\Scripts\python.exe explore_summary.py --suffix _c2 --v1-suffix _v1audio --tag _c2 --title imagery-cond2
```

Add `--skip-beats 4` for the secondary window. Outputs: `exploratory/<P>_c2*/`, `exploratory/summary_c2*.{csv,json,png}`, log `exploratory/logs/imagery.log`.
