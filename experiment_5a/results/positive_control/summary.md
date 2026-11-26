# Experiment 5A positive control · could 5A have seen a ring?

**Short answer: not at any amplitude P01's data plausibly contains.** I planted a perfect beat-locked ring into P01's real EEG. The single-beat measures 5A relied on stayed at their no-ring values until the planted ring's radius reached about 32–64 µV. Everything beat-locked in P01's recording is only about 2.5 µV, so the ring would have to be 13–25 times larger. The 5A null result is therefore uninformative about rhythmic entrainment. It doesn't count as evidence against it.

Figures: [detection curves](detection_curves.png), [example paths](example_paths.png). Per-condition numbers: [conditions.csv](conditions.csv). Head-model and check details: [audit.json](audit.json).

## What was planted

* **The ring.** Dipoles in a four-shell spherical head model (MNE defaults, BioSemi-64 positions) are driven at one cycle per MIDI beat. They follow the real tempo map, fade in over beat 3, are fully on for beats 4–19, and fade out over the following beat. The planted signal is average-referenced.
* **Two source arrangements.**
  * *Separated*: two radial dipoles under FC3 and FC4, driven a quarter-cycle apart. Their scalp maps are distinct, which is the best case for a loop on the scalp (scalp ellipse minor/major axis 0.90).
  * *Medial*: 16 dipoles on the left and right medial walls of SMA/pre-SMA, with preferred phases spread evenly around the beat, mimicking a population clock. Left and right medial-wall currents point in opposite directions and partly cancel. The scalp ellipse flattens to a median minor/major axis of 0.20 (range 0.05–0.35 across 5 layouts).
* **Same cleaning as the real data.** The planted signal goes through the 5A 0.5–30 Hz FIR and ocular ICA (components 0 and 1 removed), then is added to the saved cleaned trials. For trial 1 I checked this against a full re-extraction from the raw FIF with the ring injected before filtering. The two agree to 1.4 × 10⁻¹¹ µV, so superposition holds exactly. ICA removed 12% of the medial ring's power and 0.1% of the separated ring's.
* **Amplitude.** Measured as the ring's RMS radius in electrode space during the music, from 0.5 to 256 µV. There are 5 random layouts or start phases at each amplitude. The baseline with no ring reproduces 5A exactly: direction consistency 0.144, one-beat return −5.3 µV, one-beat organization 0.0082.
* **How big a realistic ring could be.** P01's own beat-phase average, over all 70 cycles, has an electrode-space radius of 4.8 µV. Phase-randomized surrogates of the same data give 4.1 µV (median; maximum 5.4). So the beat-locked signal in P01 is at most about √(4.8² − 4.1²) ≈ **2.5 µV**, and the measured value sits inside the surrogate range.

## Where each read-out starts to see the ring

The table gives the median across 5 realizations. "5A" means the unchanged pipeline, i.e. PCA on single-trial broadband voltages, PC1–PC3.

| Read-out | Separated | Medial |
|---|---:|---:|
| Single-beat direction consistency ≥ 0.3 (no-ring value 0.144), 5A | 64 µV | 64 µV |
| The same, measured in the ring's true plane (oracle) | 32 µV | 32 µV |
| One-beat return turns positive, 5A PC1–3 | 32 µV | 64 µV |
| Half of the ring's variance lies in 5A PC1–3 | ≈ 8–16 µV | ≈ 16 µV |
| Beat-averaged loop is clean (net-turning consistency ≥ 0.9 and axis ratio ≥ 0.7), PCA fitted to the beat average | 8 µV | never: flattens to an axis ratio of 0.2 |
| Phase-alignment p ≤ 0.05 against both nulls, 5A | 4 µV | 2–4 µV |
| Phase-alignment p at its floor on both nulls (0.005 trial-offset, 0.024 Fourier) | 8 µV | 8 µV |

## What this means for 5A

1. **The single-beat geometry measures can't see a ring of realistic size.** Even in the ring's own plane, broadband activity (mostly alpha and beta, several cycles per beat) dominates every single-beat path until the ring is about 32 µV. The 5A PCA adds roughly another factor of 2: below about 16 µV, most of the planted ring lies outside PC1–3, because PC1 is the 50% common-mode component. Direction consistency of 0.14, closure/path of 0.05 and a negative one-beat return are what these measures give with *or* without a ring of the size P01 could contain.
2. **The phase-alignment test is the sensitive one, but it can't tell a rotation from a line.** It reached p ≤ 0.05 from 2–4 µV. However, the no-ring data already sit at p = 0.035 (trial-offset) and 0.073 (Fourier). It also fires just as strongly for the medial population, whose scalp image is nearly a line. Its modest result in 5A is consistent with beat-locked structure of about 2–3 µV. It says nothing about shape.
3. **Averaging before fitting is about 4–8× more sensitive.** With axes fitted to the beat-phase average, a well-separated ring is recovered as a clean loop at 8 µV. That is still about 3× the 2.5 µV that P01 could contain. The averaging noise floor falls as 1/√(cycles). As a rough estimate, reaching about 2.5 µV would need around 10× the current 70 cycles, for example pooling trials and participants on stimuli with matching tempo.
4. **A medial population clock never looks like a ring on the scalp.** Even at 256 µV with no noise problem, the medial ring appears as an oval with a minor/major ratio of about 0.2 (example paths, bottom right). Loop measures that assume a round orbit, or that look only in PC1–PC2, will undercount it. This is the volume-conduction cancellation described in the earlier explanation, now quantified for one plausible source layout.

## Limits of this control

* The head model is a spherical model with template electrode positions, not P01's anatomy. Source depths and orientations are plausible choices, not fits to data.
* The planted ring is a pure sinusoid with constant amplitude. Primate firing-rate profiles are peaked (adding harmonics), and their ring amplitude changes with tempo. 5A has only one tempo.
* The planted signal is average-referenced, while the data keep their recording reference. A common-mode component from a physical reference would push more of the ring into PC1.
* There are 5 realizations per amplitude, 200 trial-offset and 40 Fourier surrogates per condition. The smallest possible p-values are 0.005 and 0.024. Thresholds are read off a doubling grid, so each is accurate to within a factor of 2.
* The 2.5 µV realistic size assumes noise and signal add in quadrature. The measured beat-locked radius lies inside the surrogate range, so the true value may be lower.

## Reproduce

```powershell
.\.venv\Scripts\python.exe experiment_5a\positive_control.py
```

```powershell
.\.venv\Scripts\python.exe experiment_5a\positive_control_figures.py
```

The full sweep takes about 16 minutes; add `--quick` for a 20-second check run. It reads the saved `results/states.npz`, the raw FIF (for the one-trial linearity check) and the ICA file named in `config.json`. Seeds are fixed (52301).
