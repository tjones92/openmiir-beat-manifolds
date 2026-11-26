"""Experiment 3H: Repeatability of out-of-fold acoustic-model residual beat effects.

Inputs: Experiment 3F's held-out-music-time out-of-fold prediction CSV,
        plus the same notes.mid tempo map used by Experiment 3G.

Does NOT refit an acoustic model. Works on a single participant (P01)
and five repetitions of stimulus S23. All analyses are exploratory.

Usage:
    python experiment_3h_residual_repeatability.py
    python experiment_3h_residual_repeatability.py --oof path/to/oof.csv --midi notes.mid

Required CSV columns: trial, time_s, cz_uv, oof_rich_uv
"""
from __future__ import annotations

import argparse
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import mido
import numpy as np
import pandas as pd

BEAT_NUMBERS = range(5, 19)  # 5 through 18 inclusive
POST_WINDOW = (0.080, 0.250)  # seconds after each beat / half-beat
LAG_S = np.arange(-0.200, 0.4001, 0.010)
PHASE_SHIFTS = np.round(np.arange(-0.25, 0.2501, 0.05), 2)
REQUIRED = ["trial", "time_s", "cz_uv", "oof_rich_uv"]


def midi_beat_times(path: Path, last_beat: int = 19) -> dict[int, float]:
    """Convert quarter-note beat positions to time using all MIDI tempo events."""
    mid = mido.MidiFile(str(path))
    events = []
    for track in mid.tracks:
        tick = 0
        for msg in track:
            tick += msg.time
            if msg.type == "set_tempo":
                events.append((tick, int(msg.tempo)))
    events.sort(key=lambda x: x[0])
    # The last tempo event at any tick wins, as in a conventional tempo map.
    by_tick = {}
    for tick, tempo in events:
        by_tick[tick] = tempo
    tempos = sorted(by_tick.items())

    def seconds_at_tick(target: int) -> float:
        tick0, current_tempo, seconds = 0, 500000, 0.0
        for tick, next_tempo in tempos:
            if tick > target:
                break
            seconds += (tick - tick0) * current_tempo / (mid.ticks_per_beat * 1e6)
            tick0, current_tempo = tick, next_tempo
        return seconds + (target - tick0) * current_tempo / (mid.ticks_per_beat * 1e6)

    return {b: seconds_at_tick(b * mid.ticks_per_beat) for b in range(last_beat + 1)}


def locate_oof(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit)
    candidates = [
        Path("experiment_3f_outputs/experiment_3f_oof_predictions.csv"),
        Path("experiment_3f_oof_predictions.csv"),
    ]
    for path in candidates:
        if path.is_file():
            return path
    matches = sorted(Path(".").glob("**/*oof*prediction*.csv"))
    if len(matches) == 1:
        print(f"Auto-detected OOF CSV: {matches[0]}")
        return matches[0]
    raise FileNotFoundError(
        "Cannot unambiguously locate the Experiment 3F OOF prediction CSV. "
        "Pass its path with --oof path/to/file.csv."
    )


def load_oof(path: Path) -> tuple[pd.DataFrame, str | None]:
    df = pd.read_csv(path)
    # Some exports contain several CV schemes or model variants in one table.
    if "scheme" in df.columns:
        schemes = set(df["scheme"].dropna().astype(str))
        if "heldout_music_time" in schemes:
            df = df[df["scheme"].astype(str) == "heldout_music_time"].copy()
        elif len(schemes) > 1:
            raise ValueError(f"CSV contains multiple schemes {schemes}; choose heldout_music_time.")
    if "model" in df.columns:
        models = set(df["model"].dropna().astype(str))
        if "rich" in models:
            df = df[df["model"].astype(str) == "rich"].copy()
        elif len(models) > 1:
            raise ValueError(f"CSV contains multiple models {models}; choose rich acoustics.")
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing CSV columns: {missing}. Found: {list(df.columns)}")
    fold_col = next((c for c in ["music_fold", "oof_fold", "fold_id", "cv_fold", "fold", "block_id"] if c in df.columns), None)
    before = len(df)
    for col in REQUIRED:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=REQUIRED).sort_values(["trial", "time_s"]).copy()
    df["trial"] = df["trial"].astype(int)
    df = df.drop_duplicates(subset=["trial", "time_s"], keep="first")
    df["residual_uv"] = df["cz_uv"] - df["oof_rich_uv"]
    print(f"Loaded {len(df)} valid unique samples ({before - len(df)} invalid/duplicate rows dropped)")
    print(f"Trials: {sorted(df.trial.unique())}; music-time range: {df.time_s.min():.3f}–{df.time_s.max():.3f} s")
    print(f"OOF fold-label column: {fold_col if fold_col else 'unavailable (fold containment not independently checkable)'}")
    if df["trial"].nunique() != 5:
        warnings.warn("Expected 5 listening trials; inspect the supplied CSV.")
    return df, fold_col


def get_window(g: pd.DataFrame, t_event: float, fold_col: str | None):
    start, end = t_event + POST_WINDOW[0], t_event + POST_WINDOW[1]
    selected = g[(g.time_s >= start) & (g.time_s < end)]
    if len(selected) < 3:
        return None
    dt = np.median(np.diff(g.time_s.to_numpy()))
    ts = selected.time_s.to_numpy()
    # Reject missing segments or edges, instead of extrapolating silently.
    if (ts[0] - start > 2.5 * dt or end - ts[-1] > 2.5 * dt
            or (len(ts) > 1 and np.max(np.diff(ts)) > 2.5 * dt)):
        return None
    return {
        "observed_uv": float(selected.cz_uv.mean()),
        "predicted_uv": float(selected.oof_rich_uv.mean()),
        "residual_uv": float(selected.residual_uv.mean()),
        "folds": set(selected[fold_col].dropna().astype(str)) if fold_col else None,
    }


def score_pairs(df: pd.DataFrame, beats: dict[int, float], fold_col: str | None,
                shift_fraction: float = 0.0) -> pd.DataFrame:
    rows = []
    for trial, g in df.groupby("trial", sort=True):
        for beat in BEAT_NUMBERS:
            period = beats[beat + 1] - beats[beat]
            t_beat = beats[beat] + shift_fraction * period
            t_half = t_beat + 0.5 * period
            b = get_window(g, t_beat, fold_col)
            h = get_window(g, t_half, fold_col)
            if b is None or h is None:
                continue
            row = {"trial": trial, "beat": beat, "shift_fraction": shift_fraction,
                   "beat_time_s": t_beat, "half_time_s": t_half}
            for measure in ("observed_uv", "predicted_uv", "residual_uv"):
                row[measure] = b[measure] - h[measure]
            row["fold_contained"] = (
                len(b["folds"] | h["folds"]) == 1
                if fold_col else np.nan
            )
            rows.append(row)
    return pd.DataFrame(rows)


def pearson_or_nan(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def leave_one_trial_out(pair_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric, label in [("observed_uv", "observed"), ("residual_uv", "residual")]:
        pivot = pair_df.pivot(index="beat", columns="trial", values=metric)
        for trial in pivot.columns:
            heldout = pivot[trial]
            others = pivot.drop(columns=trial).mean(axis=1)
            mask = heldout.notna() & others.notna()
            x, y = heldout[mask].to_numpy(), others[mask].to_numpy()
            rows.append({
                "signal": label, "heldout_trial": int(trial), "n_beats": len(x),
                "pearson_r": pearson_or_nan(x, y),
                "sign_agreement": float(np.mean(np.sign(x) == np.sign(y))) if len(x) else np.nan,
                "heldout_mean_uv": float(np.mean(x)) if len(x) else np.nan,
                "other_trials_mean_uv": float(np.mean(y)) if len(y) else np.nan,
            })
    return pd.DataFrame(rows)


def interpolate_valid(g: pd.DataFrame, queries: np.ndarray, fold_col: str | None) -> np.ndarray:
    """Interpolate OOF residuals, but never extrapolate or bridge gaps/fold boundaries."""
    t = g.time_s.to_numpy()
    v = g.residual_uv.to_numpy()
    dt = np.median(np.diff(t))
    right = np.searchsorted(t, queries, side="left")
    left = right - 1
    in_bounds = (right > 0) & (right < len(t))
    l = np.clip(left, 0, len(t) - 1)
    r = np.clip(right, 0, len(t) - 1)
    safe = in_bounds & ((t[r] - t[l]) <= 2.5 * dt)
    if fold_col:
        folds = g[fold_col].astype(str).to_numpy()
        safe &= folds[l] == folds[r]
    values = np.interp(queries, t, v, left=np.nan, right=np.nan)
    values[~safe] = np.nan
    return values


def make_event_waveforms(df: pd.DataFrame, beats: dict[int, float],
                         fold_col: str | None) -> pd.DataFrame:
    rows, all_pairs = [], []
    for trial, g in df.groupby("trial", sort=True):
        waves = []
        for beat in BEAT_NUMBERS:
            period = beats[beat + 1] - beats[beat]
            beat_trace = interpolate_valid(g, beats[beat] + LAG_S, fold_col)
            half_trace = interpolate_valid(g, beats[beat] + 0.5 * period + LAG_S, fold_col)
            waves.append(beat_trace - half_trace)
        arr = np.vstack(waves)
        all_pairs.append(arr)
        count = np.sum(np.isfinite(arr), axis=0)
        avg = np.nansum(arr, axis=0) / np.maximum(count, 1)
        avg[count == 0] = np.nan
        rows.extend({"trial": str(trial), "lag_ms": round(float(lag * 1000)),
                     "residual_difference_uv": value, "n_event_pairs": int(n)}
                    for lag, value, n in zip(LAG_S, avg, count))
    pooled = np.vstack(all_pairs)
    count = np.sum(np.isfinite(pooled), axis=0)
    avg = np.nansum(pooled, axis=0) / np.maximum(count, 1)
    avg[count == 0] = np.nan
    rows.extend({"trial": "Overall", "lag_ms": round(float(lag * 1000)),
                 "residual_difference_uv": value, "n_event_pairs": int(n)}
                for lag, value, n in zip(LAG_S, avg, count))
    return pd.DataFrame(rows)


def phase_shift_sensitivity(df: pd.DataFrame, beats: dict[int, float],
                            fold_col: str | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    shifted = pd.concat([score_pairs(df, beats, fold_col, float(s)) for s in PHASE_SHIFTS],
                        ignore_index=True)
    # Compare exactly the same trial×beat pairs at every shift, avoiding edge bias.
    sets = [set(zip(g.trial, g.beat)) for _, g in shifted.groupby("shift_fraction")]
    common = set.intersection(*sets)
    if not common:
        raise ValueError("No trial×beat events are measurable at every phase shift.")
    shifted["common_support"] = [(tr, b) in common for tr, b in zip(shifted.trial, shifted.beat)]
    common_df = shifted[shifted.common_support]
    summary = (common_df.groupby("shift_fraction", as_index=False)
               .agg(n_pairs=("residual_uv", "size"),
                    observed_mean_uv=("observed_uv", "mean"),
                    predicted_mean_uv=("predicted_uv", "mean"),
                    residual_mean_uv=("residual_uv", "mean")))
    return shifted, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oof", default=None, help="Experiment 3F OOF prediction CSV")
    parser.add_argument("--midi", default="notes.mid", help="S23 tempo-map MIDI")
    parser.add_argument("--output", default="experiment_3h_outputs", help="Output folder")
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    df, fold_col = load_oof(locate_oof(args.oof))
    beats = midi_beat_times(Path(args.midi))
    print("MIDI checkpoints:", {b: round(beats[b], 3) for b in (5, 12, 17, 18)})
    if any(abs(beats[b] - expected) > 0.070 for b, expected in
           [(5, 2.895), (12, 6.956), (17, 9.828), (18, 10.385)]):
        warnings.warn("MIDI checkpoint times differ from the handoff. Check MIDI and time origin!")

    pairs = score_pairs(df, beats, fold_col)
    if pairs.empty:
        raise RuntimeError("No beat/half-beat pairs were measurable. Check time origin and input columns.")
    pairs.to_csv(out / "experiment_3h_pair_residuals.csv", index=False)
    print(f"\nPRIMARY ANALYSIS: {len(pairs)} / 70 trial×beat pairs present")
    for name in ("observed_uv", "predicted_uv", "residual_uv"):
        print(f"  {name}: {pairs[name].mean():+.4f} µV")
    if len(pairs) != 70:
        warnings.warn("Not all 70 pairs present: investigate boundaries / CSV completeness.")
    if abs(pairs.observed_uv.mean() - 1.7410) > 0.35 or abs(pairs.predicted_uv.mean() - 0.9034) > 0.35:
        warnings.warn("Primary contrasts differ materially from Experiment 3G: CHECK alignment, units, and OOF source.")
    if fold_col:
        kept = pairs[pairs.fold_contained == True]
        print(f"  Fold-contained pairs: {len(kept)}/{len(pairs)}")
        if not kept.empty:
            print(f"  Fold-contained residual mean: {kept.residual_uv.mean():+.4f} µV")

    # 1. Heatmap of residuals, with per-position sign counts.
    pivot = pairs.pivot(index="trial", columns="beat", values="residual_uv")
    mat = pivot.to_numpy()
    lim = max(1.0, float(np.nanmax(np.abs(mat))))
    fig, ax = plt.subplots(figsize=(14, 5))
    image = ax.imshow(mat, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if np.isfinite(mat[i, j]):
                ax.text(j, i, f"{mat[i, j]:+.1f}", ha="center", va="center", fontsize=8,
                        color="white" if abs(mat[i, j]) > 0.65 * lim else "black")
    ax.set_xticks(range(len(pivot.columns)), [str(x) for x in pivot.columns])
    ax.set_yticks(range(len(pivot.index)), [f"Trial {x}" for x in pivot.index])
    ax.set_xlabel("Musical beat position")
    ax.set_title("Experiment 3H — residual beat-minus-half-beat Cz response, by trial")
    fig.colorbar(image, ax=ax, label="Residual contrast (µV)")
    fig.tight_layout()
    fig.savefig(out / "experiment_3h_residual_heatmap.png", dpi=180)
    plt.close(fig)

    beat_summary = (pairs.groupby("beat", as_index=False)
                    .agg(n_trials=("residual_uv", "size"),
                         mean_residual_uv=("residual_uv", "mean"),
                         n_positive=("residual_uv", lambda x: int((x > 0).sum())),
                         sd_across_trials_uv=("residual_uv", "std")))
    beat_summary.to_csv(out / "experiment_3h_per_beat_consistency.csv", index=False)
    print("\nKEY BEATS (positive residual trials / available trials):")
    print(beat_summary[beat_summary.beat.isin([7, 9, 12, 16])].to_string(index=False))

    # 2. Leave-one-trial-out comparisons for observed and residual contrasts.
    loto = leave_one_trial_out(pairs)
    loto.to_csv(out / "experiment_3h_leave_one_trial_out.csv", index=False)
    print("\nLEAVE-ONE-TRIAL-OUT PATTERN CONSISTENCY:")
    print(loto.to_string(index=False, float_format=lambda x: f"{x:+.3f}"))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    trials = sorted(pairs.trial.unique())
    x = np.arange(len(trials))
    for offset, label, color in [(-0.18, "observed", "#29445F"), (0.18, "residual", "#CC8B49")]:
        sub = loto[loto.signal == label].set_index("heldout_trial")
        ax.bar(x + offset, [sub.loc[t, "pearson_r"] for t in trials], width=0.35,
               label=label.capitalize(), color=color)
    ax.axhline(0, color="gray", linewidth=1)
    ax.set_xticks(x, [f"Trial {t}" for t in trials])
    ax.set_ylim(-1.05, 1.05)
    ax.set_ylabel("Pearson r with other four trials' average")
    ax.set_title("Observed vs residual beat-pattern repeatability")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "experiment_3h_leave_one_trial_out.png", dpi=180)
    plt.close(fig)

    # 3. Residual beat-minus-half-beat waveforms by repetition.
    waves = make_event_waveforms(df, beats, fold_col)
    waves.to_csv(out / "experiment_3h_event_waveforms.csv", index=False)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for trial in trials:
        sub = waves[waves.trial == str(trial)]
        ax.plot(sub.lag_ms, sub.residual_difference_uv, alpha=0.65, linewidth=1.3,
                label=f"Trial {trial}")
    overall = waves[waves.trial == "Overall"]
    ax.plot(overall.lag_ms, overall.residual_difference_uv, color="black", linewidth=3,
            label="Pooled (70 pairs)")
    ax.axvspan(80, 250, color="teal", alpha=0.09, label="Original window")
    ax.axvline(0, color="gray", linestyle=":")
    ax.axhline(0, color="gray", linestyle="--", linewidth=1)
    ax.set(xlabel="Time relative to beat / half-beat marker (ms)",
           ylabel="Residual signed Cz voltage difference (µV)",
           title="Experiment 3H — per-trial event-locked residual waveforms")
    ax.legend(ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "experiment_3h_residual_event_waveforms.png", dpi=180)
    plt.close(fig)

    # 4. Shift the whole beat/half-beat grid, with fixed support across shifts.
    shifted, phase = phase_shift_sensitivity(df, beats, fold_col)
    shifted.to_csv(out / "experiment_3h_phase_shift_pairs.csv", index=False)
    phase.to_csv(out / "experiment_3h_phase_shift_summary.csv", index=False)
    print("\nTIMING SHIFT SENSITIVITY (same trial×beat pairs at every shift):")
    print(phase.to_string(index=False, float_format=lambda x: f"{x:+.3f}"))
    fig, ax = plt.subplots(figsize=(10, 5))
    for col, label in [("observed_mean_uv", "Observed"),
                       ("predicted_mean_uv", "Acoustic prediction"),
                       ("residual_mean_uv", "Residual")]:
        ax.plot(phase.shift_fraction, phase[col], marker="o", label=label)
    ax.axvline(0, color="gray", linestyle=":", label="Actual MIDI timing")
    ax.axhline(0, color="gray", linewidth=1)
    ax.set(xlabel="Grid shift (fraction of local beat interval)",
           ylabel="Beat-minus-half-beat contrast (µV)",
           title=f"Experiment 3H — phase-shift sensitivity, common support n={phase.n_pairs.iloc[0]}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "experiment_3h_phase_shift_sensitivity.png", dpi=180)
    plt.close(fig)

    print(f"\nDONE — outputs saved to: {out.resolve()}")
    print("CAUTION: Residual repeatability can be inflated by subtracting the identical")
    print("acoustic prediction from all trials; compare observed and residual results.")
    print("The timing shifts are descriptive checks, not a calibrated statistical null.")


if __name__ == "__main__":
    main()
