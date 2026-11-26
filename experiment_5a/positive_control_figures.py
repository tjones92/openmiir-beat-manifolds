"""Figures for the Experiment 5A positive control. Reads results/positive_control/."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from geometry import phase_cycles

HERE = Path(__file__).resolve().parent
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
METHODS = {"5A unchanged": "#2a78d6", "Beat-avg PCA": "#eb6834", "Oracle": "#1baf7a"}
BEATS = ("#2a78d6", "#eb6834", "#1baf7a")

plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                     "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": .6, "legend.frameon": False})


def curves(table, audit, out):
    rows = [("direction_consistency", "Single-beat direction\nconsistency (median)", None),
            ("return_pc3_uv", "One-beat return,\nflank − target (µV)", 0),
            ("loop_axis_ratio", "Beat-averaged loop\nminor/major axis", None),
            ("p", "Phase-alignment p\n(5A pipeline)", .05)]
    base = table[table.scenario == "No ring"].set_index("method")
    locked = audit["anchor"]
    est = np.sqrt(max(locked["real_uv"] ** 2 - locked["fourier_floor_median_uv"] ** 2, 0))
    fig, axes = plt.subplots(len(rows), 2, figsize=(9, 10.5), sharex=True)
    for col, scenario in enumerate(("Separated", "Medial")):
        sub = table[table.scenario == scenario]
        for r, (metric, label, ref) in enumerate(rows):
            ax = axes[r, col]
            ax.axvline(est, color=INK2, lw=1, ls=":")
            if metric == "p":
                m = sub[sub.method == "5A unchanged"].groupby("amplitude_uv")
                for key, name, color in (("p_offset", "Trial-offset null", METHODS["5A unchanged"]),
                                         ("p_fourier", "Fourier null", "#6250d6")):
                    med = m[key].median()
                    ax.fill_between(med.index, m[key].min(), m[key].max(), color=color, alpha=.15, lw=0)
                    ax.plot(med.index, med, color=color, lw=2, marker="o", ms=5, label=name)
                    ax.axhline(base.loc["5A unchanged", key], color=color, lw=1, ls="--")
                ax.set_yscale("log")
                ax.set_ylim(.004, 1.1)
            else:
                for method, color in METHODS.items():
                    m = sub[sub.method == method].groupby("amplitude_uv")[metric]
                    med = m.median()
                    ax.fill_between(med.index, m.min(), m.max(), color=color, alpha=.15, lw=0)
                    ax.plot(med.index, med, color=color, lw=2, marker="o", ms=5, label=method)
                if metric in base.columns and not np.isnan(base.loc["5A unchanged", metric]):
                    ax.axhline(base.loc["5A unchanged", metric], color=INK2, lw=1, ls="--")
            if ref is not None:
                ax.axhline(ref, color=INK, lw=.8)
            if col == 0:
                ax.set_ylabel(label)
            if r == 0:
                ax.set_title(f"{scenario} sources")
            if r == 0 and col == 1 or (metric == "p" and col == 1):
                ax.legend(loc="upper left" if metric != "p" else "lower left", fontsize=8)
    for ax in axes[-1]:
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Planted ring, electrode-space RMS radius (µV)")
        ax.set_xticks(sorted(table.amplitude_uv[table.amplitude_uv > 0].unique()))
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    axes[0, 0].annotate(f"P01 beat-locked\nestimate ≈ {est:.1f} µV", (est, .9), xycoords=("data", "axes fraction"),
                        xytext=(4, 0), textcoords="offset points", color=INK2, fontsize=8)
    fig.text(.01, .005, "Lines: median of 5 planted realizations, band: range. Dashed: real data with no ring. "
             "Dotted: P01's own beat-locked radius above the averaging noise floor.", color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, .015, 1, 1))
    fig.savefig(out / "detection_curves.png", dpi=150)
    plt.close(fig)


def examples(out, cfg):
    d = np.load(out / "examples.npz", allow_pickle=False)
    t, grid, fit = d["time_s"], d["midi_time_s"], d["fit_mask"]
    amps = ("0", "8", "32", "128")
    fig, axes = plt.subplots(2, len(amps), figsize=(11, 5.8))
    for r, scenario in enumerate(("Separated", "Medial")):
        for c, amp in enumerate(amps):
            ax = axes[r, c]
            pc = d["none"] if amp == "0" else d[f"{scenario}_{amp}"]
            for k, beat in enumerate(range(5, 8)):
                m = (t >= grid[beat]) & (t <= grid[beat + 1])
                ax.plot(pc[0, m, 0], pc[0, m, 1], color=BEATS[k], lw=1, alpha=.9, label=f"Trial 1, beat {beat}")
            loop = phase_cycles(t[fit], pc[:, fit], grid, cfg["phase_origin_beat"], cfg["boundary_beat"], 1,
                                cfg["phase_bins"]).mean(axis=(0, 1))
            loop = np.vstack([loop, loop[:1]])
            ax.plot(loop[:, 0], loop[:, 1], color=INK, lw=2.4, label="Average over all beats")
            ax.set_aspect("equal", "datalim")
            ax.set_title(("No ring" if amp == "0" else f"{scenario}, {amp} µV"), fontsize=9)
            if c == 0:
                ax.set_ylabel("5A PC2 (µV)")
            if r == 1:
                ax.set_xlabel("5A PC1 (µV)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8)
    fig.suptitle("Planted rings seen through the unchanged 5A PCA", fontsize=11, fontweight="bold", x=.01, ha="left")
    fig.tight_layout(rect=(0, .05, 1, 1))
    fig.savefig(out / "example_paths.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "results" / "positive_control")
    args = parser.parse_args()
    cfg = json.loads((HERE / "config.json").read_text())
    curves(pd.read_csv(args.out / "conditions.csv"), json.loads((args.out / "audit.json").read_text()), args.out)
    examples(args.out, cfg)
    print("Figures written to", args.out.resolve())
