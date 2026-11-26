# OpenMIIR Experiment 5A

P01 listened to the S23 Imperial March excerpt five times. This analysis fits PCA to simultaneous broadband scalp voltages, projects each trial into that space, and asks how well the resulting paths follow the musical beat. Start with the [findings](results/summary.md), [individual beat paths](results/figures/individual_1_beat.png), or [offline 3D player with synchronized audio](results/trajectory_viewer.html).

## Reproduce the run

From the project root in Windows PowerShell, use the project's existing Python environment.

```powershell
.\.venv\Scripts\python.exe experiment_5a\run.py
```

The scripts resolve input paths relative to [config.json](config.json). The five source files are the raw FIF, fitted ICA FIF, full S23 WAV, notes.mid, and S23 grid CSV. All earlier analysis scripts and results are independent of this entry point. For a fresh Python 3.14 environment, install the [recorded dependencies](requirements.txt) with `python -m pip install -r experiment_5a/requirements.txt`. The original run used Python 3.14.6. The source archive is optional for reruns.

By default the script regenerates files in this experiment's results directory. Use `--out another_directory` for a separate run. Use `--compute-only` for numerical outputs or `--render-only` to redraw from those outputs with the original WAV accessible. The standalone completed HTML player embeds its WAV and all five trajectories. Open it locally, pick a trial, enable audio if desired, then press Play. Drag while paused to change the view.

## Recording and synchronization

* P01-raw.fif has 64 EEG channels, four EXG channels classified as EOG, and one stimulus channel. P8, P10 and T8 are annotated bad. All 61 remaining EEG channels match the fitted ICA channel set. The raw header reports 0–104 Hz at 512 Hz and an inactive average-reference projector. The analysis preserves the stored recording reference. The header alone does not identify its physical electrode.
* Following Experiment 3C, each continuous crop has 10 seconds of real data on each side. MNE applies its default zero-phase 0.5–30 Hz FIR once, followed by the existing ocular ICA solution excluding components 0 and 1. Geometry uses unscaled microvolt values from the cleaned channels. There is no epoch baseline subtraction or additional beat-frequency filtering.
* The event and tempo functions are bundled from Experiment 4A. Code 231 must be immediately followed by 1000 within 200 ms. The latter is time zero. The event table preserves both absolute sample numbers and the zero-based data index. Extraction checks for recording ends, unexpected channels or reference history, intervening events, invalid samples and bad annotations.
* The supplied archive's full.v1 link script selects the full.v2 S23 WAV for P01. Its bytes match the local WAV. The v1 archive beat annotation gives a cue offset of 2.307 s. The primary PCA window starts at the native sample immediately at or before that independently documented time and continues through WAV end (11.5423 s). The data archive and player also include the preceding cue.
* MIDI quarter-note index 0 is WAV onset. The first music beat is 4, at 2.307692 s. The grid labels 4–18 as music. Boundary 19 at 10.961528 s completes the last interval by extending the final MIDI tempo. The remaining audio tail has no assigned phase. The MIDI and grid CSV agree within 1 µs. Beats 5, 12, 17 and 18 agree with the supplied millisecond-rounded checkpoints. The CSV's provisional status is preserved in the audit.
* Within each MIDI interval the beat coordinate increases linearly from the current index to the next. Phase for period P is 360 × ((beat coordinate − 5) modulo P) / P. Periods are 0.5, 1, 2 and 4 beats. Beat 5 sets the origin for the established 5–6, 7–8, … two-beat pairs. All 15 individual beats appear in the geometry table. Comparisons of candidate periods begin at beat 5 and use whole cycles. Early 5–10 follows Experiment 3B. Middle 11–14 and late 15–18 split the remaining two-beat pairs evenly. Beat 4 remains visible separately.

## Analyses and units

**PCA.** Each row of the fit matrix is one simultaneous scalp state. Pooled channel means and the sample covariance define one shared orthonormal basis. PCA receives only EEG voltages. There is no whitening, per-trial scaling, time-delay embedding, beat averaging, or endpoint joining. Component signs are fixed by making the largest absolute loading positive. The shared scores use µV, eigenvalues use µV², and loadings are unitless. Held-out folds compute their own center and basis using only four trials. Held-out fractions use variance within the fifth trial divided by the sum of its channel variances. Fold-specific PC directions can differ.

**Individual paths.** Between exact MIDI endpoints the path contains every original sample. Linear interpolation at its two boundaries produces common physical start/end times. The tables use Euclidean distances in PC1–PC3. Radius measures spread around the interval's own centroid. Path length sums step lengths, speed divides path length by elapsed time, and closure measures endpoint separation. PC1–PC2 signed turns sum consecutive angles about that interval's centroid and divide by 2π. Direction consistency is the absolute net angle divided by the total absolute angle. Near-centroid points can destabilize angles. Axis sign and path sampling also matter. The native plots carry shared equal-voltage scales. Only the secondary phase displays average samples in 24 equal phase bins and show across-beat variation.

**Recurrence.** Each matrix compares every fourth native state (128 Hz) within the mapped music interval of a single trial. The original, 3-PC and 10-PC matrices contain Euclidean distances in µV. Their diagonal means give the distance at each lag through 2.7 s. Only the color scales are clipped at the 98th percentile within each space. The separate MIDI table uses native-time interpolation at each music onset and the target half-, one-, two- or four-beat position. Flanks lie one eighth of a beat before and after the target. Targets requiring extrapolation are omitted. Positive flank mean minus target distance indicates a local return relative to those comparison times.

**Controls.** Each of 40 Fourier draws randomizes phases independently across trials and frequencies, using the same phase at each frequency across all channels of a trial. DC and Nyquist are retained. This preserves each trial's power spectra, cross-spectra and circular autocorrelation, while altering event timing and potentially its nonstationary amplitude envelope. Real and surrogate music receive the same centering, PCA fit, per-beat geometry, and phase procedure. The first surrogate also has full recurrence outputs. The lag plot overlays this single illustrative surrogate.

For each candidate period, each complete cycle gives a 24-bin, three-PC profile. Subtract its phase mean and average profiles within trials. The organization score averages binwise dot products across distinct trial pairs and divides by mean squared centered within-cycle vector magnitude. For 200 alternative alignments, each trial's phase profile is rotated by its own random whole-bin offset. This preserves sample order and within-trial organization. Simulation ranges describe these particular controls across four exploratory periods.

All five post-playback windows start one second after the WAV ends and finish before the next event, with at least 250 ms of clearance. The presentation script shows instructions for the next imagery trial during this gap. Treat it as a non-music task interval. A matched music segment spans beats 5–8 plus endpoint interpolation support. Each post-playback window has the same number of native samples and borrows the identical interval durations as a virtual grid. Both short conditions get a separate shared PCA fit and the same geometry measurements. The CSV's start times in these controls are virtual WAV times. Absolute baseline sample indices are in the event table.

## Positive control

[positive_control.py](positive_control.py) plants a known beat-locked ring, built from dipoles in a spherical head model and passed through the same filter and ICA, into these five trials. It then reruns the 5A measurements. The single-beat geometry measures only register a ring at a radius of 32–64 µV in electrode space. P01's whole beat-locked signal is about 2.5 µV, so 5A's null result is uninformative. See the [positive-control summary](results/positive_control/summary.md).

## Outputs for reuse

| Output | Contents |
|---|---|
| [Preprocessing log](results/preprocessing.json), [event pairs](results/event_pairs.csv) | Input hashes, reference and filters, excluded channels, ICA, settings, versions, absolute trial anchors and baseline starts |
| [Native states](results/states.npz) | EEG and all PC scores shaped trial × sample × channel or PC. Arrays retain all 5 × 5,910 samples. Includes channels, PCA center/basis/variance, fit mask, sample-relative seconds, onset samples, native sampling rate, MIDI times, continuous beat coordinate, and four phase arrays in degrees. Recording sample equals audio_sample[trial] + native sample index |
| [Loadings](results/loadings.csv), [variance](results/variance.csv), [scree plot](results/figures/scree.png) | All 61 components in the shared fit |
| [Held-out projections](results/held_out.npz), [held-out variance](results/held_out_variance.csv) | Separate fold means, full bases, eigenvalues and ten projected PC time series per held-out trial, in input trial order |
| [Geometry](results/geometry.csv), [control geometry](results/control_geometry.csv), [phase comparisons](results/phase_organization.csv) | One row per trial and interval or per control realization and period. Baseline trial identities are preserved |
| [Recurrence arrays](results/recurrence.npz), [lag curves](results/lag_distances.csv), [MIDI returns](results/midi_return_distances.csv) | Matrices indexed by trial and two times, lag diagonals, and onset-return/flank comparisons. The surrogate_example subdirectory uses the same layouts |
| [Phase-bin data](results/phase_binned.npz), [figures](results/figures/) | Individual native paths, two-beat paths, section and trial comparisons, phase-bin variability, recurrence and control figures. Binned dimensions are trial × beat × phase × PC |

Load NPZ files with `numpy.load(path, allow_pickle=False)`. Preserve the trial dimension for subsequent TDA. Baseline data have their own trial IDs and sample anchors. All stochastic steps use seed 52301.

## Verification of the supplied run

The 140 cleaned Cz beat and half-beat window means for beats 5–18 agree with Experiment 3C's saved recheck to within 0.000001 µV. The full PCA inverse reconstructs the unwarped channel voltages to within 0.000001 µV. A numerical cross-spectrum check on a channel pair confirmed Fourier preservation to floating-point precision. The local player was exercised in headless Chrome for trial selection, seek-to-beat, animation advance and audio startup.
