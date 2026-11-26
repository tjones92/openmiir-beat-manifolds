
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# EXPERIMENT 3B
# Metrical Alternation / Trial Consistency
# ==========================================

ROOT = Path(__file__).resolve().parent
EEG_FILE = ROOT / "experiment_2c_beat_pairs.csv"
AUDIO_FILE = ROOT / "experiment_3a_audio_vs_eeg.csv"
OUT = ROOT / "experiment_3b_outputs"
OUT.mkdir(exist_ok=True)

BEATS = list(range(5, 19))
PAIR_STARTS = list(range(5, 19, 2))
EARLY_PAIRS = [5, 7, 9]


def find_column(df, names):
    columns = {str(c).strip().lower(): c for c in df.columns}
    for name in names:
        if name.lower() in columns:
            return columns[name.lower()]
    return None


def required_column(df, names):
    found = find_column(df, names)
    if found is None:
        raise ValueError(
            f"Could not find {names}. "
            f"Available columns: {list(df.columns)}"
        )
    return found


# ==========================================
# 1. LOAD ICA-CLEANED EEG
# ==========================================

raw = pd.read_csv(EEG_FILE)
print("EEG columns:", list(raw.columns))

trial_col = required_column(
    raw, ["trial", "trial_index", "trial_number", "trial_num"]
)
beat_col = required_column(
    raw, ["beat", "beat_index", "beat_idx", "beat_number"]
)
beat_voltage_col = required_column(raw, ["after_beat"])
offbeat_voltage_col = required_column(raw, ["after_offbeat"])

eeg = pd.DataFrame({
    "trial": pd.to_numeric(raw[trial_col], errors="coerce"),
    "beat": pd.to_numeric(raw[beat_col], errors="coerce"),
    "beat_uv": pd.to_numeric(
        raw[beat_voltage_col], errors="coerce"
    ),
    "offbeat_uv": pd.to_numeric(
        raw[offbeat_voltage_col], errors="coerce"
    )
})

eeg = eeg.dropna().copy()
eeg = eeg[eeg["beat"].isin(BEATS)].copy()

eeg["trial"] = eeg["trial"].astype(int)
eeg["beat"] = eeg["beat"].astype(int)

eeg["difference_uv"] = (
    eeg["beat_uv"] - eeg["offbeat_uv"]
)

if eeg.duplicated(["trial", "beat"]).any():
    raise ValueError("Duplicate trial/beat observations found.")

print(f"\nLoaded {len(eeg)} observations")
print(f"Listening trials: {eeg['trial'].nunique()}")

if len(eeg) != 70:
    print("WARNING: Expected 70 beat/trial observations.")


# ==========================================
# 2. TRIAL-BY-TRIAL HEATMAP
# ==========================================

heatmap = eeg.pivot(
    index="trial",
    columns="beat",
    values="difference_uv"
).reindex(columns=BEATS)

fig, ax = plt.subplots(figsize=(13, 4.5))

limit = np.nanmax(np.abs(heatmap.to_numpy()))

im = ax.imshow(
    heatmap.to_numpy(),
    cmap="RdBu_r",
    aspect="auto",
    vmin=-limit,
    vmax=limit,
    interpolation="nearest"
)

ax.set_xticks(range(len(BEATS)))
ax.set_xticklabels(BEATS)

ax.set_yticks(range(len(heatmap.index)))
ax.set_yticklabels(heatmap.index)

ax.set_xlabel("Musical beat index")
ax.set_ylabel("Listening trial")
ax.set_title(
    "Experiment 3B: Cleaned Cz Beat-minus-Offbeat "
    "Responses by Trial"
)

fig.colorbar(
    im, ax=ax, label="Beat - offbeat voltage (µV)"
)

fig.tight_layout()
fig.savefig(
    OUT / "experiment_3b_trial_heatmap.png", dpi=180
)
plt.show()


# ==========================================
# 3. SEPARATE BEAT AND OFFBEAT VOLTAGES
# ==========================================

mean_eeg = (
    eeg.groupby("beat")[
        ["beat_uv", "offbeat_uv", "difference_uv"]
    ]
    .mean()
    .reindex(BEATS)
)

fig, axes = plt.subplots(
    3, 1, figsize=(13, 9), sharex=True
)

variables = [
    ("beat_uv", "Actual beat voltage (µV)"),
    ("offbeat_uv", "Half-beat voltage (µV)"),
    ("difference_uv", "Beat - offbeat (µV)")
]

for ax, (variable, ylabel) in zip(axes, variables):

    for trial, group in eeg.groupby("trial"):
        group = group.sort_values("beat")
        ax.plot(
            group["beat"],
            group[variable],
            marker="o",
            alpha=0.28,
            linewidth=1
        )

    ax.plot(
        mean_eeg.index,
        mean_eeg[variable],
        color="black",
        marker="o",
        linewidth=2.5,
        label="Five-trial mean"
    )

    ax.axhline(0, color="gray", linestyle="--")
    ax.set_ylabel(ylabel)
    ax.legend(loc="upper right")
    ax.grid(alpha=0.2)

axes[-1].set_xticks(BEATS)
axes[-1].set_xlabel("Musical beat index")

fig.suptitle(
    "Where Does the Apparent Alternation Come From?"
)

fig.tight_layout()
fig.savefig(
    OUT / "experiment_3b_beat_offbeat_components.png",
    dpi=180
)
plt.show()


# ==========================================
# 4. CONSECUTIVE TWO-BEAT CONTRASTS
# ==========================================

# Positive contrast means first beat of pair
# has a more positive measurement than second.

indexed = eeg.set_index(["trial", "beat"])
rows = []

for trial in sorted(eeg["trial"].unique()):
    for start in PAIR_STARTS:

        if ((trial, start) not in indexed.index or
            (trial, start + 1) not in indexed.index):
            continue

        first = indexed.loc[(trial, start)]
        second = indexed.loc[(trial, start + 1)]

        rows.append({
            "trial": trial,
            "pair_start": start,
            "pair": f"{start}-{start+1}",
            "beat_contrast_uv":
                first["beat_uv"] - second["beat_uv"],
            "offbeat_contrast_uv":
                first["offbeat_uv"] - second["offbeat_uv"],
            "difference_contrast_uv":
                first["difference_uv"] -
                second["difference_uv"]
        })

pairs = pd.DataFrame(rows)

pairs.to_csv(
    OUT / "experiment_3b_trial_pair_contrasts.csv",
    index=False
)

# ==========================================
# 5. TRIAL CONSISTENCY
# ==========================================

summaries = []

for trial, group in pairs.groupby("trial"):

    early = group[
        group["pair_start"].isin(EARLY_PAIRS)
    ]

    summaries.append({
        "trial": trial,
        "early_5_10_mean_uv":
            early["difference_contrast_uv"].mean(),
        "full_5_18_mean_uv":
            group["difference_contrast_uv"].mean(),
        "early_positive_pairs":
            int((early["difference_contrast_uv"] > 0).sum()),
        "early_pairs_total": len(early),
        "full_positive_pairs":
            int((group["difference_contrast_uv"] > 0).sum()),
        "full_pairs_total": len(group)
    })

summary = pd.DataFrame(summaries)

summary.to_csv(
    OUT / "experiment_3b_trial_summaries.csv",
    index=False
)

print("\n=== TWO-BEAT ALTERNATION BY TRIAL ===")
print(summary.round(3).to_string(index=False))

n_positive = (summary["early_5_10_mean_uv"] > 0).sum()

print(
    f"\nEarly alternation positive in "
    f"{n_positive}/{len(summary)} trials"
)

print(
    "Mean early first-minus-second contrast:",
    round(summary["early_5_10_mean_uv"].mean(), 3),
    "µV"
)

print(
    "Mean full-range first-minus-second contrast:",
    round(summary["full_5_18_mean_uv"].mean(), 3),
    "µV"
)


# ==========================================
# 6. ACOUSTIC FEATURE COMPARISON
# ==========================================

def get_difference(df, direct, beat_names, offbeat_names):
    direct_col = find_column(df, direct)

    if direct_col is not None:
        return pd.to_numeric(
            df[direct_col], errors="coerce"
        )

    b = find_column(df, beat_names)
    o = find_column(df, offbeat_names)

    if b is not None and o is not None:
        return (
            pd.to_numeric(df[b], errors="coerce") -
            pd.to_numeric(df[o], errors="coerce")
        )

    return None


pair_means = (
    pairs.groupby(["pair_start", "pair"], as_index=False)
    [["beat_contrast_uv",
      "offbeat_contrast_uv",
      "difference_contrast_uv"]]
    .mean()
)

if AUDIO_FILE.exists():

    audio_raw = pd.read_csv(AUDIO_FILE)
    print("\nAcoustic CSV columns:", list(audio_raw.columns))

    abeat = required_column(
        audio_raw,
        ["beat", "beat_index", "beat_idx", "beat_number"]
    )

    acoustic = pd.DataFrame({
        "beat": pd.to_numeric(
            audio_raw[abeat], errors="coerce"
        )
    })

    flux = get_difference(
        audio_raw,
        [
            "acoustic_onset_difference",
            "acoustic_onset_diff",
            "onset_difference",
            "onset_diff",
            "spectral_flux_difference",
            "flux_difference",
            "flux_diff"
        ],
        [
            "beat_onset_strength", "beat_flux",
            "beat_spectral_flux", "spectral_flux_beat"
        ],
        [
            "offbeat_onset_strength", "offbeat_flux",
            "offbeat_spectral_flux", "spectral_flux_offbeat"
        ]
    )

    rms = get_difference(
        audio_raw,
        [
            "rms_difference",
            "acoustic_rms_difference",
            "rms_diff"
        ],
        ["beat_rms", "rms_beat"],
        ["offbeat_rms", "rms_offbeat"]
    )

    if flux is not None:
        acoustic["flux_difference"] = flux

    if rms is not None:
        acoustic["rms_difference"] = rms

    acoustic = acoustic.dropna(subset=["beat"])
    acoustic["beat"] = acoustic["beat"].astype(int)

    # One unique acoustic value per musical position
    acoustic = acoustic.groupby(
        "beat", as_index=True
    ).mean(numeric_only=True)

    for feature in ["flux_difference", "rms_difference"]:

        if feature not in acoustic.columns:
            print(f"Skipped unavailable feature: {feature}")
            continue

        pair_means[feature + "_contrast"] = [
            (
                acoustic.loc[start, feature] -
                acoustic.loc[start + 1, feature]
            )
            if start in acoustic.index
            and (start + 1) in acoustic.index
            else np.nan
            for start in pair_means["pair_start"]
        ]

else:
    print("\nAcoustic CSV not found; acoustic comparison skipped.")


pair_means.to_csv(
    OUT / "experiment_3b_pairwise_acoustic_controls.csv",
    index=False
)

print("\n=== PAIR-LEVEL MEANS AND ACOUSTIC CONTROLS ===")
print(pair_means.round(3).to_string(index=False))


# ==========================================
# 7. PAIR CONTRAST VISUALIZATION
# ==========================================

plot_fields = [
    ("difference_contrast_uv",
     "Cz contrast (µV)")
]

for feature, label in [
    ("flux_difference_contrast", "Spectral flux contrast"),
    ("rms_difference_contrast", "RMS contrast")
]:
    if feature in pair_means.columns:
        plot_fields.append((feature, label))

fig, axes = plt.subplots(
    len(plot_fields), 1,
    figsize=(12, 3.0 * len(plot_fields)),
    sharex=True,
    squeeze=False
)

axes = axes[:, 0]
x = np.arange(len(pair_means))

for ax, (field, ylabel) in zip(axes, plot_fields):
    ax.plot(
        x, pair_means[field],
        marker="o", linewidth=2
    )
    ax.axhline(
        0, linestyle="--", color="gray"
    )
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.2)

axes[-1].set_xticks(x)
axes[-1].set_xticklabels(pair_means["pair"])
axes[-1].set_xlabel("Adjacent musical beat pair")

fig.suptitle(
    "Does Two-Beat Cz Alternation Track "
    "Acoustic Alternation?"
)

fig.tight_layout()
fig.savefig(
    OUT / "experiment_3b_acoustic_pair_comparison.png",
    dpi=180
)
plt.show()

print("\nExperiment 3B complete.")
print("Results saved to:", OUT)
