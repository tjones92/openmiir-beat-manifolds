"""Internal Metronome — Experiment 3E: CPU-only acoustic encoding/TRF comparison.

What this evaluates
-------------------
Four ridge-regression encoding models for ICA-cleaned Cz (single subject P01):
  acoustic          : lagged audio RMS + spectral flux
  beat              : lagged MIDI beat impulse train
  acoustic+beat     : lagged RMS + flux + MIDI beats
  acoustic+halfbeat : lagged RMS + flux + halfway markers (timing comparison)

Primary CV: Hold out a CONTIGUOUS time segment ACROSS ALL FIVE repetitions,
with a temporal training embargo around that segment. Inner CV uses other time
segments to choose ridge regularization. This avoids training on the same exact
music timestamps that are evaluated, but is still only one short excerpt.

Secondary CV: Leave one listening trial out, with nested trial-level tuning.
This tests repeatability of responses to the SAME recording, NOT generalization
to a new piece of music (and can be deceptively optimistic).

No GPU or deep learning needed. No p-values or entrainment inference.

Required side-by-side files (paths defined in experiment_3c_continuous_cz.py):
  experiment_3c_continuous_cz.py, P01-raw.fif, P01-ocular-ica.fif,
  notes.mid, P01 S23_Star_Wars Theme.wav

Install: pip install mne mido numpy scipy pandas matplotlib
Run:     python experiment_3e_acoustic_trf.py

Uses the already-frozen Experiment 3C pipeline: 0.5–30 Hz, ICA components
[0,1] excluded, listening trials 231 anchored on audio-onset event 1000.
Zero-phase filtering and temporal autocorrelation mean this is an EXPLORATORY
encoding analysis, not a strict causal forecasting study.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mne

try:
    import experiment_3c_continuous_cz as exp3c
except ImportError as exc:
    raise SystemExit("Put Experiment 3E alongside experiment_3c_continuous_cz.py") from exc

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "experiment_3e_outputs"
SHOW_PLOTS = False

# CPU-friendly sampling rate and temporally smoothed ridge design matrix.
MODEL_HZ = 100.0
LAGS_MS = np.arange(0, 301, 20)  # feature precedes Cz by 0,20,...,300 ms
BEAT_IMPULSE_SIGMA_S = 0.020  # Gaussian timing pulse, sigma = 20 ms
N_TIME_FOLDS = 4
EMBARGO_S = 0.40  # separate training/validation EEG observations in time
# Penalty = strength * number_of_training_samples, after X scaling on TRAIN ONLY
RIDGE_STRENGTHS = [0.001, 0.01, 0.1, 1.0, 10.0]
FIRST_BEAT, LAST_BEAT = 5, 18
SEED = 0  # No random model split; reserved for any future extensions
MODEL_COLUMNS = {
    "acoustic": ["RMS", "flux"],
    "beat": ["beat"],
    "acoustic+beat": ["RMS", "flux", "beat"],
    "acoustic+halfbeat": ["RMS", "flux", "halfbeat"],
}


def save_plot(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", dpi=175)
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)


def beat_pulse(sample_times, event_times, sigma_s=BEAT_IMPULSE_SIGMA_S):
    """A narrow time-locked feature; no EEG data used in its construction."""
    distance = (sample_times[:, None] - event_times[None, :]) / sigma_s
    return np.exp(-0.5 * distance * distance).sum(axis=1)


def make_features(sample_times, rms_t, rms, flux_t, flux, beat_grid):
    """Construct lagged audio and timing regressors ONCE, before any EEG fits.

    Important: features don't use EEG for normalization or alignment tuning.
    Beat and halfway timing grids include neighbors just outside the window.
    """
    halfbeat_grid = (beat_grid[:-1] + beat_grid[1:]) / 2
    lag_s = LAGS_MS / 1000.0
    columns = {}
    for lag_ms, delta in zip(LAGS_MS, lag_s):
        source_t = sample_times - delta
        columns[("RMS", lag_ms)] = np.interp(
            source_t, rms_t, rms, left=np.nan, right=np.nan)
        columns[("flux", lag_ms)] = np.interp(
            source_t, flux_t, flux, left=np.nan, right=np.nan)
        columns[("beat", lag_ms)] = beat_pulse(source_t, beat_grid)
        columns[("halfbeat", lag_ms)] = beat_pulse(source_t, halfbeat_grid)
    return columns


def finite_time_filter(times, traces, features):
    good = np.isfinite(traces).all(axis=0)
    for val in features.values():
        good &= np.isfinite(val)
    if good.sum() < 150:
        raise RuntimeError("Not enough finite EEG/audio samples after alignment")
    return times[good], traces[:, good], {k: v[good] for k, v in features.items()}


def ridge_predict(Xtr, ytr, Xval, strength):
    """Regularized least squares with train-only standardization & intercept.

    Scale penalty by training size so inner/outer regularization means
    approximately the same thing with differently-sized training sets.
    """
    xm = Xtr.mean(axis=0)
    xs = Xtr.std(axis=0)
    xs = np.where(xs > 1e-10, xs, 1.0)
    ym = ytr.mean()
    a = (Xtr - xm) / xs
    b = (Xval - xm) / xs
    centered_y = ytr - ym
    gram = a.T @ a
    rhs = a.T @ centered_y
    gram.flat[::gram.shape[0]+1] += strength * len(ytr)
    coef = np.linalg.solve(gram, rhs)
    return ym + b @ coef


def pearson(x, y):
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def score(y_true, y_pred):
    """Standard test-set R² (can be negative), MAE, Pearson r."""
    sst = np.sum((y_true - y_true.mean())**2)
    r2 = 1 - np.sum((y_true - y_pred)**2) / sst if sst > 1e-12 else np.nan
    return float(r2), float(np.mean((y_true-y_pred)**2)), pearson(y_true, y_pred)


def time_masks(times, n_trials):
    """Validation is each held-out time block in ALL repetitions.

    Training excludes a 400 ms guard on both sides, in every repetition.
    Inner selection tests each of the remaining blocks with its own guard.
    """
    edges = np.linspace(times[0], times[-1]+1e-8, N_TIME_FOLDS+1)
    masks = [(times >= edges[i]) & (times < edges[i+1])
             for i in range(N_TIME_FOLDS)]

    def repeat(v):
        return np.tile(v, (n_trials, 1)).ravel()

    def guard(i):
        return (times >= edges[i]-EMBARGO_S) & (times <= edges[i+1]+EMBARGO_S)

    folds = []
    for test_i in range(N_TIME_FOLDS):
        outer_test = repeat(masks[test_i])
        outer_train = repeat(~guard(test_i))
        inner = []
        for val_i in range(N_TIME_FOLDS):
            if val_i == test_i:
                continue
            val = outer_train & repeat(masks[val_i])
            train = outer_train & repeat(~guard(val_i))
            if train.sum() >= 150 and val.sum() >= 100:
                inner.append((train, val))
        if len(inner) < 2:
            raise RuntimeError("Too little data for nested time-block CV. "
                               "Reduce EMBARGO_S or fold count, but document it.")
        folds.append((f"block_{test_i+1}", outer_train, outer_test, inner))
    return folds


def trial_masks(n_trials, n_times):
    """Repeated-excerpt diagnostic only; NOT independent-music validation."""
    def keep(ids):
        v = np.zeros((n_trials, n_times), dtype=bool)
        v[list(ids), :] = True
        return v.ravel()

    folds = []
    for test in range(n_trials):
        rest = [i for i in range(n_trials) if i != test]
        inner = []
        for val in rest:
            tr_ids = [j for j in rest if j != val]
            inner.append((keep(tr_ids), keep([val])))
        folds.append((f"trial_{test+1}", keep(rest), keep([test]), inner))
    return folds


def tune_strength(X, y, inner_folds):
    """Never inspect outer test y when choosing hyperparameters."""
    losses = []
    for alpha in RIDGE_STRENGTHS:
        inner_mse = []
        for train, val in inner_folds:
            prediction = ridge_predict(X[train], y[train], X[val], alpha)
            inner_mse.append(np.mean((y[val] - prediction)**2))
        losses.append(np.mean(inner_mse))
    return RIDGE_STRENGTHS[int(np.argmin(losses))]


def evaluate_cv(designs, y, folds, scheme):
    all_rows = []
    oof = {name: np.full_like(y, np.nan, dtype=float) for name in designs}
    for label, train, test, inner in folds:
        print(f"  {scheme} / {label} — train={train.sum()}, test={test.sum()}")
        for name, X in designs.items():
            strength = tune_strength(X, y, inner)
            pred = ridge_predict(X[train], y[train], X[test], strength)
            r2, mse, r = score(y[test], pred)
            oof[name][test] = pred
            all_rows.append({
                "scheme": scheme, "fold": label, "model": name,
                "ridge_strength": strength, "n_train_samples": train.sum(),
                "n_test_samples": test.sum(), "test_r2": r2,
                "test_mse_uv2": mse, "test_r": r
            })
    return pd.DataFrame(all_rows), oof


def metrics_summary(scores, predictions, y, scheme):
    rows = []
    for name, pred in predictions.items():
        valid = np.isfinite(pred)
        r2, mse, r = score(y[valid], pred[valid])
        rows.append({
            "scheme": scheme, "model": name,
            "pooled_oof_r2": r2, "pooled_oof_r": r,
            "pooled_oof_mse_uv2": mse,
            "mean_fold_r2": scores[scores.model == name].test_r2.mean(),
            "n_oof_samples": int(valid.sum())
        })
    return pd.DataFrame(rows)


def plot_cv_performance(summary, fold_scores):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), layout="constrained")
    names = list(MODEL_COLUMNS)
    schemes = ["heldout_music_time", "heldout_repetition"]
    for ax, scheme in zip(axes, schemes):
        block = summary.set_index(["scheme", "model"])
        values = [block.loc[(scheme, n), "pooled_oof_r2"] for n in names]
        ax.bar(np.arange(len(names)), values, color=["#477da9", "#80a8a1", "#da9c5b", "#a899b8"])
        ax.axhline(0, color="gray", lw=0.8)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(["Acoustic", "Beat", "Acoustic\n+ beat", "Acoustic\n+ half-beat"], fontsize=9)
        ax.set_ylabel("Out-of-fold test R² (can be negative)")
        ax.set_title("Held-out music TIMES" if scheme == schemes[0]
                     else "Held-out REPETITIONS (same song)")
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Experiment 3E: test predictions, not training fits")
    save_plot(fig, "experiment_3e_model_comparison.png")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), layout="constrained")
    for ax, scheme in zip(axes, schemes):
        wide = fold_scores[fold_scores.scheme == scheme].pivot(
            index="fold", columns="model", values="test_r2")
        beat_gain = wide["acoustic+beat"] - wide["acoustic"]
        halfbeat_gain = wide["acoustic+halfbeat"] - wide["acoustic"]
        x = np.arange(len(wide))
        ax.bar(x-.18, beat_gain, width=.35, label="+ musical beat", color="#da9c5b")
        ax.bar(x+.18, halfbeat_gain, width=.35, label="+ halfway grid", color="#a899b8")
        ax.set_xticks(x)
        ax.set_xticklabels(wide.index, rotation=20)
        ax.axhline(0, color="gray", lw=.8)
        ax.set_ylabel("Change in test R² vs acoustic-only")
        ax.set_title("Held-out music times" if scheme == schemes[0]
                     else "Held-out repetitions")
        ax.grid(axis="y", alpha=.2)
        ax.legend(fontsize=8)
    save_plot(fig, "experiment_3e_added_timing_gain_by_fold.png")


def plot_oof_mean(times, y_trials, block_predictions):
    pred_audio = block_predictions["acoustic"].reshape(y_trials.shape).mean(axis=0)
    pred_both = block_predictions["acoustic+beat"].reshape(y_trials.shape).mean(axis=0)
    avg = y_trials.mean(axis=0)
    fig, ax = plt.subplots(figsize=(14, 5), layout="constrained")
    ax.plot(times, avg, color="black", lw=1.25, label="Observed mean Cz (5 trials)")
    ax.plot(times, pred_audio, lw=1.7, color="#477da9", label="Held-out acoustic prediction")
    ax.plot(times, pred_both, lw=1.6, color="#da9c5b", label="Held-out acoustic + beat prediction")
    ax.set_xlabel("Seconds from WAV/audio onset")
    ax.set_ylabel("Cz (µV)")
    ax.set_title("Out-of-fold predictions: each time segment held out across all trials")
    ax.grid(alpha=.15)
    ax.legend(loc="upper right")
    save_plot(fig, "experiment_3e_holdout_mean_waveforms.png")


def load_data():
    for path in (exp3c.RAW_PATH, exp3c.ICA_PATH, exp3c.MIDI_PATH, exp3c.WAV_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Missing input: {path}. Edit 3C paths if needed.")
    if exp3c.ICA_EXCLUDE != [0, 1] or (exp3c.LOW_HZ, exp3c.HIGH_HZ) != (0.5, 30.0):
        raise RuntimeError("Frozen Experiment 3C ICA/filter settings changed.")
    if exp3c.MIDI_TO_WAV_OFFSET != 0.0:
        raise RuntimeError("MIDI/WAV offset differs from established setting")

    beat_grid = exp3c.midi_grid(exp3c.MIDI_PATH, LAST_BEAT + 2)
    beats = beat_grid[FIRST_BEAT: LAST_BEAT + 1]
    halfbeats = 0.5 * (beat_grid[FIRST_BEAT: LAST_BEAT+1] +
                       beat_grid[FIRST_BEAT+1: LAST_BEAT+2])
    start_s = float(beats[0] - 0.30)
    end_s = float(halfbeats[-1] + 0.25)
    # Exact 100-Hz grid with no resampling-dependent rounding of markers.
    times = np.arange(np.ceil(start_s*MODEL_HZ),
                      np.floor(end_s*MODEL_HZ)+1) / MODEL_HZ
    raw = mne.io.read_raw_fif(exp3c.RAW_PATH, preload=False, verbose="ERROR")
    sfreq = float(raw.info["sfreq"])
    ica = mne.preprocessing.read_ica(exp3c.ICA_PATH, verbose="ERROR")
    anchors = exp3c.audio_onset_samples(raw)
    if "Cz" not in ica.ch_names:
        raise RuntimeError("Cz missing from fitted ICA solution")

    # Reuse verified preprocessing; then downsample/interpolate after 30Hz LP.
    offsets = np.arange(round((times[0]-.04)*sfreq),
                        round((times[-1]+.04)*sfreq) + 1)
    highrate_times = offsets / sfreq
    traces = []
    for i, anchor in enumerate(anchors, 1):
        print(f"ICA-cleaning trial {i}/{len(anchors)} at original sampling rate...")
        hi = exp3c.cleaned_cz_trial(raw, ica, anchor, offsets)
        traces.append(np.interp(times, highrate_times, hi))
    traces = np.asarray(traces)

    rt, rms, ft, flux = exp3c.load_audio_features(exp3c.WAV_PATH)
    features = make_features(times, rt, rms, ft, flux, beat_grid)
    times, traces, features = finite_time_filter(times, traces, features)
    print(f"Valid Cz data: {traces.shape[0]} trials × {traces.shape[1]} time points")
    print(f"Time range: {times[0]:.3f}–{times[-1]:.3f} s, {MODEL_HZ:g} Hz")
    return times, traces, features


def main():
    OUT.mkdir(exist_ok=True)
    print("Experiment 3E: CPU-only ridge TRF (no GPU, no deep net)")
    times, traces, features = load_data()
    n_trials, n_times = traces.shape
    y = traces.ravel()
    designs = {}
    for name, channels in MODEL_COLUMNS.items():
        x_time = np.column_stack([
            features[(channel, lag)] for channel in channels for lag in LAGS_MS
        ])
        designs[name] = np.tile(x_time, (n_trials, 1))
        print(f"  {name}: {len(channels)} predictors × {len(LAGS_MS)} delays "
              f"= {x_time.shape[1]} regression columns")

    print("\nPRIMARY: nested four-fold time-block CV; all 5 trials at same "
          "song times withheld together.")
    scores_time, pred_time = evaluate_cv(
        designs, y, time_masks(times, n_trials), "heldout_music_time")
    print("\nSECONDARY: leave-one-trial-out (same song, exploratory).")
    scores_trial, pred_trial = evaluate_cv(
        designs, y, trial_masks(n_trials, n_times), "heldout_repetition")
    scores = pd.concat([scores_time, scores_trial], ignore_index=True)
    summary = pd.concat([
        metrics_summary(scores_time, pred_time, y, "heldout_music_time"),
        metrics_summary(scores_trial, pred_trial, y, "heldout_repetition")
    ], ignore_index=True)
    scores.to_csv(OUT / "experiment_3e_fold_scores.csv", index=False)
    summary.to_csv(OUT / "experiment_3e_summary.csv", index=False)

    # Save out-of-fold trial/time predictions for independent inspection.
    pred_rows = {"trial": np.repeat(np.arange(1, n_trials+1), n_times),
                 "time_s": np.tile(times, n_trials), "observed_cz_uv": y}
    for name, vals in pred_time.items():
        pred_rows["timecv_"+name.replace("+", "_plus_")+"_uv"] = vals
    for name, vals in pred_trial.items():
        pred_rows["trialcv_"+name.replace("+", "_plus_")+"_uv"] = vals
    pd.DataFrame(pred_rows).to_csv(OUT / "experiment_3e_oof_predictions.csv", index=False)

    plot_cv_performance(summary, scores)
    plot_oof_mean(times, traces, pred_time)

    print("\n=== OUT-OF-FOLD METRICS (held out before tuning) ===")
    print(summary.round(4).to_string(index=False))
    for scheme in ["heldout_music_time", "heldout_repetition"]:
        d = summary[summary.scheme == scheme].set_index("model")
        gain = d.loc["acoustic+beat", "pooled_oof_r2"] - d.loc["acoustic", "pooled_oof_r2"]
        control = d.loc["acoustic+halfbeat", "pooled_oof_r2"] - d.loc["acoustic", "pooled_oof_r2"]
        print(f"\n{scheme}: added musical-beat ΔR²={gain:+.5f}; "
              f"half-beat timing ΔR²={control:+.5f}")
    print("\nSaved:", OUT.resolve())
    print("Important: 5 repetitions of ONE excerpt, not 5 independent pieces.")
    print("A positive beat increment does NOT prove internal beat generation; "
          "unmeasured acoustic features can remain.")
    print("Also note 0.5–30 Hz zero-phase filtering, autocorrelation, small "
          "sample, and exploratory predictor selection.")


if __name__ == "__main__":
    main()
