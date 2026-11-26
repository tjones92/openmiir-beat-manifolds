"""Internal Metronome — Experiment 3F (CPU-only, single song P01).

Question: Is the small out-of-sample advantage of musical-beat predictors
robust to richer acoustic descriptors and alternative timing grids?

Reuses the *existing* 3C/3E ICA cleaning and alignment; it never refits ICA.
One Imperial March recording repeated 5 times. No new-song validation here.

Models: original basic acoustics, richer acoustics, beat-only, half-beat-only,
        rich+beat, rich+half-beat.
Controls: phase-displaced (preserves approximately the same tempo) and
          randomly jittered timing sequences, using frozen regularization
          selected for the real rich+beat model INSIDE each training fold.

Out-of-fold evaluations hold out each music-time block ACROSS all repetitions.
These controls are exploratory sensitivity analyses, NOT exchangeable nulls or
permutation p-values. 0-300ms TRF lags can make shifted grids effectively
similar to the true grid. Effects from unmodeled acoustic features remain.

Run in same folder as experiment_3c_continuous_cz.py and
experiment_3e_acoustic_trf.py and their original input data:
    python experiment_3f_richer_acoustics_and_beat_controls.py

Requires: numpy scipy pandas matplotlib mne mido
No GPU, torch, tensorflow, or Colab required.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # saves figures; no need for a GUI or plt.show()
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import stft
from scipy.ndimage import gaussian_filter1d

import experiment_3c_continuous_cz as exp3c
import experiment_3e_acoustic_trf as exp3e

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "experiment_3f_outputs"

# Shorter TRF lag grid than 3E (0, 30, ..., 300 ms) to keep rich models fast.
# Comparisons within 3F use IDENTICAL lags; do not directly compare its raw R²
# with Experiment 3E as if every modeling choice were unchanged.
LAGS_MS = np.arange(0, 301, 30)
ALPHAS = (0.001, 0.01, 0.1, 1.0, 10.0)

# Six fixed audio frequency bands; exploratory and not individualized to P01.
BANDS = [(80, 250), (250, 500), (500, 1000),
         (1000, 2000), (2000, 4000), (4000, 8000)]
RNG_SEED = 20261110
N_PHASE_CONTROLS = 12
N_JITTER_CONTROLS = 12

# Holding out one trial of the SAME music does not test new-music generalization.
# Disabled by default to reduce execution time on a laptop.
RUN_REPETITION_DIAGNOSTIC = False


def savefig(fig, filename):
    fig.savefig(OUT / filename, dpi=170, bbox_inches="tight")
    plt.close(fig)


def read_mono_audio(path):
    sr, audio = wavfile.read(path)
    if np.issubdtype(audio.dtype, np.integer):
        info = np.iinfo(audio.dtype)
        if info.min == 0:
            audio = (audio.astype(np.float64) - (info.max + 1) / 2) / ((info.max + 1) / 2)
        else:
            audio = audio.astype(np.float64) / max(abs(info.min), info.max)
    else:
        audio = audio.astype(np.float64)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if audio.ndim != 1:
        raise ValueError("Expected mono or stereo WAV")
    return sr, audio


def scale_by_percentile(values, pct=99):
    p = np.percentile(values, pct)
    return values / max(float(p), 1e-10)


def richer_audio_features(wav_path):
    """Fixed, stimulus-derived audio features; no EEG is used in processing.

    Uses a single STFT; log envelopes and band-specific positive spectral flux.
    Returns {feature_name: (feature_times_seconds, feature_values)}.
    """
    sr, audio = read_mono_audio(wav_path)
    if sr <= 16000:
        print("WARNING: Low WAV sampling frequency may omit upper audio bands")
    n_fft = 2048
    hop = 512
    freq, ft, z = stft(audio, fs=sr, nperseg=n_fft,
                       noverlap=n_fft-hop, boundary=None, padded=False)
    mag = np.abs(z)
    logmag = np.log1p(100.0 * mag)  # similar compression to Experiment 3A
    rich = {}
    for lo, hi in BANDS:
        key = f"{lo}_{hi}Hz"
        band = (freq >= lo) & (freq < hi)
        if not band.any():
            raise RuntimeError(f"No Fourier bins for acoustic band {key}")
        envelope = np.sqrt(np.mean(mag[band]**2, axis=0))
        normalized = scale_by_percentile(envelope)
        rich[f"env_{key}"] = (ft, np.log1p(15.0 * normalized))

        changes = np.maximum(0.0, np.diff(logmag[band], axis=1)).sum(axis=0)
        onset = np.r_[0.0, changes]
        onset = gaussian_filter1d(onset, sigma=1.0)
        rich[f"onset_{key}"] = (ft, scale_by_percentile(onset))

    rms_t, rms, _, _ = exp3c.load_audio_features(wav_path)
    rich["log_RMS"] = (rms_t, np.log1p(15.0 * scale_by_percentile(rms)))
    return rich


def lag_audio_features(times, channels):
    result = {}
    for name, (t_feature, values) in channels.items():
        if not np.all(np.diff(t_feature) > 0):
            raise ValueError(f"Audio time axis not strictly increasing: {name}")
        for lag in LAGS_MS:
            shifted = times - lag/1000.0
            result[(name, lag)] = np.interp(
                shifted, t_feature, values, left=np.nan, right=np.nan)
    return result


def lag_impulses(times, events):
    result = {}
    for lag in LAGS_MS:
        result[("event", lag)] = exp3e.beat_pulse(
            times - lag/1000.0, np.asarray(events),
            sigma_s=exp3e.BEAT_IMPULSE_SIGMA_S)
    return result


def design_from_features(features, names, n_trials):
    x_single = np.column_stack([features[(key, lag)]
                                for key in names for lag in LAGS_MS])
    if not np.isfinite(x_single).all():
        raise ValueError("Found non-finite acoustic/timing regressor")
    return np.tile(x_single, (n_trials, 1))


def ridge_setup(X_train, y_train, X_test):
    """Train-only standardization, solve using SPD eigendecomposition.

    Ridge penalty = alpha * training_sample_count, matching Experiment 3E.
    Reusing the eigensystem makes testing several alphas more CPU-efficient.
    """
    avg = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd = np.where(sd > 1e-10, sd, 1.0)
    xx = (X_train - avg) / sd
    xt = (X_test - avg) / sd
    ym = float(y_train.mean())
    gram = xx.T @ xx
    eigval, eigvec = np.linalg.eigh(gram)
    eigval = np.maximum(eigval, 0.0)
    proj = eigvec.T @ (xx.T @ (y_train - ym))
    return (xt @ eigvec, eigval, proj, ym, len(y_train))


def ridge_predict_setup(setup, alpha):
    xv, eigval, proj, ym, n_train = setup
    return ym + xv @ (proj / (eigval + alpha * n_train))


def tune_alpha(X, y, inner_folds):
    errs = np.zeros(len(ALPHAS), dtype=float)
    for tr, val in inner_folds:
        setup = ridge_setup(X[tr], y[tr], X[val])
        for idx, alpha in enumerate(ALPHAS):
            prediction = ridge_predict_setup(setup, alpha)
            errs[idx] += float(np.mean((y[val] - prediction)**2))
    return ALPHAS[int(np.argmin(errs))]


def test_scores(y, predicted):
    r2, mse, r = exp3e.score(y, predicted)
    return {"r2": r2, "mse_uv2": mse, "pearson_r": r}


def evaluate_models(designs, y, folds, scheme):
    predictions = {name: np.full(len(y), np.nan) for name in designs}
    fold_rows = []
    tuned = {}
    for fold_name, tr, test, inner in folds:
        print(f"  {scheme} | {fold_name}: training={tr.sum()}, test={test.sum()}", flush=True)
        for name, X in designs.items():
            alpha = tune_alpha(X, y, inner)
            setup = ridge_setup(X[tr], y[tr], X[test])
            pred = ridge_predict_setup(setup, alpha)
            predictions[name][test] = pred
            fold_rows.append({
                "scheme": scheme, "fold": fold_name, "model": name,
                "alpha": alpha, "n_test_samples": int(test.sum()),
                **test_scores(y[test], pred)
            })
            tuned[(fold_name, name)] = alpha
    return pd.DataFrame(fold_rows), predictions, tuned


def summarize_oof(predictions, y, scheme):
    rows = []
    for name, pred in predictions.items():
        good = np.isfinite(pred)
        rows.append({"scheme": scheme, "model": name,
                     "n_samples": int(good.sum()),
                     **test_scores(y[good], pred[good])})
    return pd.DataFrame(rows)


def create_timing_controls(beat_grid):
    """Controls fixed before looking at EEG; full-grid count retained.

    Phase: fixed shifts by fractions of local inter-beat interval.
    Jitter: each beat displaced by 0.15-0.35 of local interval, with
    randomized direction; local ordering remains monotonic at these bounds.
    Neither family constitutes an exchangeable statistical null.
    """
    rng = np.random.default_rng(RNG_SEED)
    period = np.diff(beat_grid)
    period = np.r_[period, period[-1]]
    controls = []
    for j, phase in enumerate(np.linspace(0.07, 0.93, N_PHASE_CONTROLS)):
        shifted = beat_grid + phase * period
        controls.append(("phase", f"phase_{j+1:02d}", float(phase), shifted))
    for j in range(N_JITTER_CONTROLS):
        sign = rng.choice([-1, 1], size=len(beat_grid))
        frac = rng.uniform(0.15, 0.35, size=len(beat_grid)) * sign
        shifted = beat_grid + frac * period
        if not np.all(np.diff(shifted) > 0):
            raise RuntimeError("Jitter produced a non-monotonic control grid")
        controls.append(("jitter", f"jitter_{j+1:02d}", np.nan, shifted))
    return controls


def evaluate_controls(times, base_rich, beat_grid, y, folds, tuned, n_trials):
    """Same alpha per fold as the *actual* rich+beat model.

    This avoids a costly/tuned multiple-control search using the test folds.
    It does NOT make these controls an exact permutation test.
    """
    all_rows = []
    controls = create_timing_controls(beat_grid)
    oof_controls = {label: np.full(len(y), np.nan)
                    for _, label, _, _ in controls}
    base_single = base_rich
    for fold_name, tr, test, _ in folds:
        alpha = tuned[(fold_name, "rich+beat")]
        print(f"  Timing controls {fold_name}: alpha={alpha:g}", flush=True)
        for kind, label, phase, events in controls:
            impulses = lag_impulses(times, events)
            xevt = np.column_stack([impulses[("event", lag)] for lag in LAGS_MS])
            X = np.tile(np.column_stack((base_single, xevt)), (n_trials, 1))
            pred = ridge_predict_setup(ridge_setup(X[tr], y[tr], X[test]), alpha)
            oof_controls[label][test] = pred
            all_rows.append({
                "fold": fold_name, "control_type": kind, "control": label,
                "phase_fraction": phase, "alpha": alpha,
                **test_scores(y[test], pred)
            })
    return pd.DataFrame(all_rows), oof_controls


def plot_results(summary, folds, control_scores, real_gain, rich_r2, times,
                 observed, predictions):
    models = ["basic", "rich", "beat", "halfbeat", "rich+beat", "rich+halfbeat"]
    labels = ["Basic\nacoustic", "Rich\nacoustic", "Beat\nonly", "Half-beat\nonly",
              "Rich +\nbeat", "Rich +\nhalf-beat"]
    lookup = summary.set_index("model")
    values = [lookup.loc[m, "r2"] for m in models]
    fig, ax = plt.subplots(figsize=(10.5, 4.5), layout="constrained")
    bars = ax.bar(range(len(values)), values,
                  color=["#447daa", "#318f88", "#b49a69", "#b29e8b", "#d79252", "#9987ac"])
    ax.set_xticks(range(len(models)), labels)
    ax.axhline(0, color="gray", lw=1)
    ax.set_ylabel("Pooled out-of-fold R² (can be negative)")
    ax.set_title("Experiment 3F — held-out music times (same song)")
    for bar, val in zip(bars, values):
        ax.annotate(f"{val:+.4f}", (bar.get_x()+bar.get_width()/2, val),
                    xytext=(0, 5 if val >= 0 else -13), textcoords="offset points",
                    ha="center", fontsize=8)
    ax.grid(axis="y", alpha=0.2)
    savefig(fig, "experiment_3f_model_comparison.png")

    f = folds.pivot(index="fold", columns="model", values="r2")
    fig, ax = plt.subplots(figsize=(9, 4.2), layout="constrained")
    x = np.arange(len(f))
    ax.bar(x-.20, f["rich+beat"] - f["rich"], width=.38, label="Rich + beat", color="#d79252")
    ax.bar(x+.20, f["rich+halfbeat"] - f["rich"], width=.38,
           label="Rich + half-beat", color="#9987ac")
    ax.axhline(0, color="gray", lw=.8)
    ax.set_xticks(x, list(f.index))
    ax.set_ylabel("Held-out test ΔR² versus rich acoustic model")
    ax.set_title("Incremental timing gain by held-out song-time block")
    ax.legend()
    ax.grid(axis="y", alpha=.2)
    savefig(fig, "experiment_3f_increment_by_fold.png")

    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    for kind, group in control_scores.groupby("control_type"):
        ax.scatter(group["control"], group["delta_r2"],
                   label=f"{kind} controls", s=40, alpha=.8)
    ax.axhline(real_gain, color="black", linewidth=2,
               label=f"Actual rich+beat increment = {real_gain:+.4f}")
    ax.axhline(0, color="gray", ls="--", lw=.8)
    ax.set_xticks([])
    ax.set_ylabel("Pooled ΔR² relative to rich acoustic model")
    ax.set_title("Displaced/jittered timing grids: sensitivity, NOT a null test")
    ax.legend()
    ax.grid(axis="y", alpha=.2)
    savefig(fig, "experiment_3f_timing_controls.png")

    n_trials, n_times = observed.shape
    fig, ax = plt.subplots(figsize=(13, 4.8), layout="constrained")
    ax.plot(times, observed.mean(axis=0), color="black", lw=1.25,
            label="Observed Cz (five-trial mean)")
    for name, color in (("rich", "#318f88"), ("rich+beat", "#d79252")):
        ax.plot(times, predictions[name].reshape(n_trials, n_times).mean(axis=0),
                color=color, lw=1.5, label=f"OOF {name} prediction")
    ax.set_xlabel("Seconds after WAV onset")
    ax.set_ylabel("Cz (µV)")
    ax.set_title("Held-out music-time predictions — richer acoustic TRF")
    ax.legend()
    ax.grid(alpha=.2)
    savefig(fig, "experiment_3f_oof_mean_cz.png")


def main():
    OUT.mkdir(exist_ok=True)
    if exp3c.ICA_EXCLUDE != [0, 1] or (exp3c.LOW_HZ, exp3c.HIGH_HZ) != (0.5, 30.0):
        raise RuntimeError("Established 3C ICA/filter settings changed; do not proceed")
    print("Experiment 3F: richer acoustics + timing specificity (CPU only)", flush=True)
    print("Reusing validated 3C/3E preprocessing for P01, Imperial March")
    times, traces, original = exp3e.load_data()
    n_trials, n_times = traces.shape
    y = traces.ravel()

    audio_rich = richer_audio_features(exp3c.WAV_PATH)
    # Basic features from 3E are already aligned and available at 20-ms lags;
    # recover the underlying 0-ms series and lag each using its native timeline
    # to keep 30-ms lags exact rather than introducing EEG-dependent transforms.
    rms_t, rms, flux_t, flux = exp3c.load_audio_features(exp3c.WAV_PATH)
    base = {"RMS": (rms_t, rms), "flux": (flux_t, flux)}
    rich = {**base, **audio_rich}
    basic_lag = lag_audio_features(times, base)
    rich_lag = lag_audio_features(times, rich)

    if not all(np.isfinite(v).all() for v in rich_lag.values()):
        raise RuntimeError("Rich features do not span the complete EEG time interval")

    beat_grid = exp3c.midi_grid(exp3c.MIDI_PATH, exp3e.LAST_BEAT + 2)
    halfbeat_grid = 0.5 * (beat_grid[1:] + beat_grid[:-1])
    real_beat = lag_impulses(times, beat_grid)
    halfbeat = lag_impulses(times, halfbeat_grid)

    key_base = list(base)
    key_rich = list(rich)
    x_basic = np.column_stack([basic_lag[(key, lag)] for key in key_base for lag in LAGS_MS])
    x_rich = np.column_stack([rich_lag[(key, lag)] for key in key_rich for lag in LAGS_MS])
    x_beat = np.column_stack([real_beat[("event", lag)] for lag in LAGS_MS])
    x_half = np.column_stack([halfbeat[("event", lag)] for lag in LAGS_MS])
    one_trial = {
        "basic": x_basic,
        "rich": x_rich,
        "beat": x_beat,
        "halfbeat": x_half,
        "rich+beat": np.column_stack((x_rich, x_beat)),
        "rich+halfbeat": np.column_stack((x_rich, x_half))
    }
    designs = {key: np.tile(x, (n_trials, 1)) for key, x in one_trial.items()}
    print("\nFeature counts (columns, after lag expansion):")
    for name, design in designs.items():
        print(f"  {name}: {design.shape[1]}")

    folds = exp3e.time_masks(times, n_trials)
    print("\nPRIMARY: nested time-block validation across ALL five repetitions", flush=True)
    fold_scores, predictions, tuned = evaluate_models(
        designs, y, folds, "heldout_music_time")
    summary = summarize_oof(predictions, y, "heldout_music_time")
    fold_scores.to_csv(OUT / "experiment_3f_folds.csv", index=False)
    summary.to_csv(OUT / "experiment_3f_summary.csv", index=False)

    pd.DataFrame({"trial": np.repeat(np.arange(1, n_trials+1), n_times),
                  "time_s": np.tile(times, n_trials), "cz_uv": y,
                  **{f"oof_{k.replace('+','_plus_')}_uv": v
                     for k, v in predictions.items()}}).to_csv(
                         OUT / "experiment_3f_oof_predictions.csv", index=False)

    print("\nTIMING CONTROLS (real + shifted/jittered grids share each fold's alpha)", flush=True)
    control_fold_scores, control_preds = evaluate_controls(
        times, x_rich, beat_grid, y, folds, tuned, n_trials)
    rich_r2 = float(summary.set_index("model").loc["rich", "r2"])
    observed_r2 = float(summary.set_index("model").loc["rich+beat", "r2"])
    real_gain = observed_r2 - rich_r2
    control_rows = []
    for kind, label, phase, _ in create_timing_controls(beat_grid):
        valid = np.isfinite(control_preds[label])
        metrics = test_scores(y[valid], control_preds[label][valid])
        control_rows.append({"control_type": kind, "control": label,
                             "phase_fraction": phase,
                             **metrics, "delta_r2": metrics["r2"]-rich_r2})
    control_scores = pd.DataFrame(control_rows)
    control_fold_scores.to_csv(OUT / "experiment_3f_control_folds.csv", index=False)
    control_scores.to_csv(OUT / "experiment_3f_controls.csv", index=False)

    if RUN_REPETITION_DIAGNOSTIC:
        print("\nSECONDARY: held-out repetitions of the *same song*", flush=True)
        rep_folds = exp3e.trial_masks(n_trials, n_times)
        rep_fold_scores, rep_preds, _ = evaluate_models(
            designs, y, rep_folds, "heldout_repetition")
        rep_fold_scores.to_csv(OUT / "experiment_3f_repetition_folds.csv", index=False)
        summarize_oof(rep_preds, y, "heldout_repetition").to_csv(
            OUT / "experiment_3f_repetition_summary.csv", index=False)

    plot_results(summary, fold_scores, control_scores, real_gain,
                 rich_r2, times, traces, predictions)

    print("\n=== EXPERIMENT 3F OUT-OF-FOLD MODEL METRICS ===")
    print(summary.round(5).to_string(index=False))
    print("\n=== ADDED TIMING INFORMATION (relative to richer acoustics) ===")
    print(f"Real musical beat ΔR²:       {real_gain:+.5f}")
    half_gain = float(summary.set_index("model").loc["rich+halfbeat", "r2"]-rich_r2)
    print(f"Halfway timing grid ΔR²:    {half_gain:+.5f}")
    for kind, group in control_scores.groupby("control_type"):
        print(f"{kind} controls: ΔR² median={group.delta_r2.median():+.5f}; "
              f"range=[{group.delta_r2.min():+.5f}, {group.delta_r2.max():+.5f}]; "
              f"count >= actual={int((group.delta_r2 >= real_gain).sum())}/{len(group)}")
    print("\nIMPORTANT: Controls are descriptive, not a permutation null or p-value.")
    print("Lagged event grids may be equivalent after shifts; no evidence here for")
    print("internally generated rhythm or out-of-song generalization.")
    print("Outputs:", OUT.resolve())


if __name__ == "__main__":
    main()
