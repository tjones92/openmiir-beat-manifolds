# Experiment 5A · P01 listening to Imperial March

The broadband trajectories show frequent changes of direction. The results provide little evidence for a reproducible one-beat loop in the leading principal components. The same stimulus and participant supplied all five trials.

Explore the [five-trial animation with audio](trajectory_viewer.html), [individual beat trajectories](figures/individual_1_beat.png), [recurrence by temporal lag](figures/lag_recurrence.png), and [phase-alignment controls](figures/phase_controls.png).

## What the EEG shows

* Shared PC1 explains 50.0% of voltage variance. The first three explain 61.6% and the first ten explain 79.7%. PC1 has same-sign loadings on 61 of 61 channels. This broadly shared scalp variation has no established anatomical source here.
* A basis learned on four trials captures 55.3–63.5% of the fifth trial’s variance in its first three PCs. This measures whether the voltage subspace carries over. Beat timing played no role in fitting it.
* Across 75 individual beats, the median three-dimensional RMS radius around each beat’s own centroid is 33.0 µV. Median endpoint distance is 50.4 µV, or 5.5% of path length. A long, reversing path can have a small closure fraction. Median directional consistency in PC1–PC2 is 0.144 on a scale from 0 to 1. Mean signed turns per beat by trial are +0.22, -0.16, -0.21, -0.38, -0.24 in the shared basis.
* At the actual one-beat target, state distances exceed the average of the two nearby reference times by 3.8 µV in electrode space, 5.3 µV in three PCs and 4.2 µV in ten PCs. The flanks are one eighth of a local beat on either side. This comparison gives no one-beat return minimum on average. Short-lag similarity is visible in the real and spectrum-preserving data.
* In the paired four-beat comparison, median closure/path is 0.053 during music and 0.048 after playback. These intertrial samples can contain anticipation, carryover and task-related activity.

## Does beat phase locate the neural state?

The score measures alignment of centered three-PC phase profiles across different listening trials, relative to within-cycle energy. Positive values indicate shared phase structure. The observed one-beat score was toward the upper end of both controls. 4 of 40 Fourier realizations and 8 of 200 independently shifted trial alignments matched or exceeded it. This suggests modest alignment worth distinguishing from a coherent rotation. The ranges below are descriptive minima and maxima across exploratory comparisons.

| Period in beats | Observed | Multivariate Fourier range | Independent trial-offset range |
|---|---:|---:|---:|
| 0.5 | 0.0014 | -0.0031 to 0.0051 | -0.0044 to 0.0076 |
| 1 | 0.0082 | -0.0085 to 0.0122 | -0.0081 to 0.0132 |
| 2 | 0.0055 | -0.0122 to 0.0192 | -0.0148 to 0.0201 |
| 4 | -0.0107 | -0.0640 to 0.0847 | -0.0567 to 0.1325 |

Four-beat timing is about 0.433 Hz, below the 0.5 Hz high-pass cutoff. Only three complete four-beat cycles per trial enter this comparison. Its sensitivity is limited.

## Evolution within the excerpt

| MIDI beats | Median RMS radius (µV) | Median direction consistency | Median closure/path |
|---|---:|---:|---:|
| Early (5–10) | 34.6 | 0.132 | 0.055 |
| Middle (11–14) | 29.5 | 0.159 | 0.049 |
| Late (15–18) | 33.5 | 0.126 | 0.075 |

These sections describe different musical material and contain different numbers of beats. Individual paths and their phase-bin variability are shown alongside the averages.

## Scope and timing

The run used 61 usable scalp channels at 512 Hz. Code 1000 followed code 231 by 9.77–13.67 ms. The synchronized MIDI matches all four supplied checkpoints. The exported beat-grid CSV is marked provisional and the end of beat 18 uses the final tempo extended to boundary 19. The native recording includes the cue and the audio tail. Phase after boundary 19 is undefined.

Scalp potentials mix sources, and sound-evoked responses can organize EEG at musical times. PCA also favors high-variance patterns and may miss weaker rhythmic activity. This experiment cannot establish an internal clock, a premotor source, or generalization to imagined music. See [methods and execution instructions](../README.md).
