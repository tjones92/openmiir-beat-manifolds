"""Hero figure for the OpenMIIR beat-manifold project (presentation layer only).

Reads existing, already-computed outputs in ../experiment_5b and redraws them.
It computes no new statistics, and writes only into this report/ folder.

Sources
-------
Panel A  experiment_5b/phase1/detection_rates_detail.csv    (frozen pipeline lp/laplacian/pca/all)
         experiment_5b/phase1/layout_thresholds_detail.csv
         experiment_5b/phase1/pipeline_summary_detail.csv   (A80 for the Separated ring)
Panel B  experiment_5b/exploratory/summary_v1audio.csv      (perception, corrected v1 inputs)
         experiment_5b/exploratory/summary_c2.csv           (cued imagery, corrected v1 inputs)
Panel C  experiment_5b/explore_tempo.py: V1_AUDIO_SHIFT_MS  (constant lags, read with ast)
         experiment_5b/COHORT_AUDIT.md                      (S11/S12 windowed-lag drift; text only)
         experiment_5b/exploratory/summary.csv              (original v1 grids)
         experiment_5b/exploratory/summary_v1audio.csv      (corrected v1 grids)

Run from the project root:
    .venv\\Scripts\\python.exe report\\make_hero_figure.py
"""
from __future__ import annotations

import ast
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
X5B = ROOT / "experiment_5b"
OUT = Path(__file__).resolve().parent
PIPE = "lp/laplacian/pca/all"  # the frozen Phase 1 pipeline

# ---- palette (validated reference categorical slots 1-3; text in ink tokens) ----
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
SURFACE = "#ffffff"

plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK2,
    "axes.linewidth": 0.6,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.fontsize": 7.2,
    "legend.frameon": False,
    "savefig.facecolor": SURFACE,
    "figure.facecolor": SURFACE,
    "pdf.fonttype": 42,
})


def grid_y(ax):
    ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)


def panel_letter(ax, letter, title):
    ax.set_title(title, loc="left", color=INK, fontweight="bold", pad=6)
    ax.text(-0.16, 1.07, letter, transform=ax.transAxes, fontsize=13, fontweight="bold",
            color=INK, va="bottom", ha="left")


def load():
    # keep_default_na=False: the no-signal condition is literally named "None"
    det = pd.read_csv(X5B / "phase1/detection_rates_detail.csv", keep_default_na=False)
    det = det[det.pipeline == PIPE]
    lay = pd.read_csv(X5B / "phase1/layout_thresholds_detail.csv")
    lay = lay[lay.pipeline == PIPE]
    summ = pd.read_csv(X5B / "phase1/pipeline_summary_detail.csv").set_index("pipeline")
    a80_sep = float(summ.loc[PIPE, "A80 Separated [area+decoding]"])
    perc = pd.read_csv(X5B / "exploratory/summary_v1audio.csv").set_index("subject")
    imag = pd.read_csv(X5B / "exploratory/summary_c2.csv").set_index("subject")
    orig = pd.read_csv(X5B / "exploratory/summary.csv").set_index("subject")
    src = (X5B / "explore_tempo.py").read_text(encoding="utf-8")
    shifts = None
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "V1_AUDIO_SHIFT_MS":
            shifts = ast.literal_eval(node.value)
    assert shifts == {1: 17.5, 2: 34.1, 22: -121.9}, shifts
    return det, lay, a80_sep, perc, imag, orig, shifts


def panel_a(fig, gs, det, lay, a80_sep):
    # A1: ring-call rate vs planted amplitude
    ax = fig.add_subplot(gs[0])
    sep = det[det.kind == "Separated"].sort_values("amp")
    med = det[det.kind == "Medial"].sort_values("amp")
    line = det[det.kind == "Line"].sort_values("amp")
    none = det[det.kind == "None"]
    ax.axhline(80, color=MUTED, lw=0.7, ls=(0, (2, 2)), zorder=1)
    ax.text(0.118, 82, "80%", color=MUTED, fontsize=7, va="bottom")
    ax.plot(sep.amp, 100 * sep["area+decoding"], color=BLUE, lw=2, marker="o", ms=4.2,
            mec=SURFACE, mew=0.8, zorder=4, label="Separated ring")
    ax.plot(med.amp, 100 * med["area+decoding"], color=ORANGE, lw=2, marker="o", ms=4.2,
            mec=SURFACE, mew=0.8, zorder=4, label="Medial SMA ring")
    ax.plot(med.amp, 100 * med["decoding only"], color=ORANGE, lw=1.2, ls=(0, (3, 2)), zorder=3,
            label="Medial: beat-locked")
    ax.plot(line.amp, 100 * line["area+decoding"], color=INK2, lw=0, marker="s", ms=5,
            mec=SURFACE, mew=0.8, zorder=5, label="Line called a ring")
    ax.set_xscale("log", base=2)
    ax.set_xticks([0.125, 0.25, 0.5, 1, 2, 4, 8])
    ax.set_xticklabels(["⅛", "¼", "½", "1", "2", "4", "8"])
    ax.set_xlim(0.11, 9.5)
    ax.set_ylim(-4, 128)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.spines["left"].set_bounds(0, 100)
    ax.set_ylabel("Called “ring present” (%)")
    ax.set_xlabel("Planted signal, RMS radius (µV)")
    grid_y(ax)
    ax.annotate(f"ring: 80% at {a80_sep:.2f} µV", xy=(a80_sep, 80), xytext=(1.05, 86),
                color=INK, fontsize=7.3, va="bottom",
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkA=0, shrinkB=2))
    ax.text(4.6, 6, "lines: 0/60", color=INK2, fontsize=7, ha="center")  # 3 amplitudes x 20 layouts
    ax.text(0.98, 0.17, f"no signal: {100 * float(none['area+decoding'].iloc[0]):.0f}% false rings",
            transform=ax.transAxes, color=INK2, fontsize=6.8, ha="right", va="center")
    ax.legend(loc="upper left", ncol=2, handlelength=1.8, columnspacing=0.9, borderaxespad=0.0,
              bbox_to_anchor=(0.0, 1.01))
    panel_letter(ax, "A", "Blind sensitivity on planted dipoles")

    # A2: per-layout 80% threshold vs scalp axis ratio
    ax2 = fig.add_subplot(gs[1])
    top = 6.0  # display row for layouts not detected by 4 uV
    rng = np.random.default_rng(1)
    for kind, col in (("Separated", BLUE), ("Medial", ORANGE)):
        d = lay[lay.kind == kind]
        x = d.scalp_axis_ratio.to_numpy()
        if kind == "Separated":
            x = x + rng.uniform(-0.025, 0.025, len(x))
        thr = d.threshold_uv.to_numpy()
        ok = np.isfinite(thr)
        ax2.scatter(x[ok], thr[ok], s=26, color=col, edgecolor=SURFACE, lw=0.8, zorder=4)
        ax2.scatter(x[~ok], np.full((~ok).sum(), top), s=26, facecolor=SURFACE, edgecolor=col,
                    lw=1.1, marker="^", zorder=4)
    med_ratio = float(lay[lay.kind == "Medial"].scalp_axis_ratio.median())
    ax2.axvline(med_ratio, color=ORANGE, lw=0.8, ls=(0, (2, 2)), zorder=2)
    ax2.text(med_ratio + 0.015, 0.29, f"median medial\naxis ratio {med_ratio:.2f}",
             color=INK, fontsize=7, va="bottom")
    ax2.axhspan(4.6, 8, color="#f3f2ef", zorder=0)
    ax2.text(0.98, top, "not detected\nby 4 µV", color=INK2, fontsize=6.8, ha="right", va="center",
             transform=ax2.get_yaxis_transform())
    ax2.set_yscale("log", base=2)
    ax2.set_yticks([0.25, 0.5, 1, 2, 4])
    ax2.set_yticklabels(["¼", "½", "1", "2", "4"])
    ax2.set_ylim(0.25, 8)
    ax2.set_xlim(0, 1)
    ax2.set_xlabel("Scalp axis ratio of planted loop (minor / major)")
    ax2.set_ylabel("80% ring threshold (µV)")
    grid_y(ax2)
    ax2.text(0.885, 1.0, "Separated\n(20 layouts)", color=INK, fontsize=7, ha="center", va="bottom")
    ax2.set_title("Medial-wall clocks collapse toward a line", loc="left", color=INK2, fontsize=8.3, pad=4)


def panel_b(fig, gs, perc, imag):
    subs = list(perc.index)
    x = np.arange(len(subs), dtype=float)
    x[5:] += 0.6  # gap between v1 and v2 cohorts
    blocked = "beat-locked structure, no ring"

    ax = fig.add_subplot(gs[0])
    ax.axhline(0, color=MUTED, lw=0.7, zorder=1)
    for xi, s in zip(x, subs):
        ax.plot([xi, xi], [perc.loc[s, "pooled_z"], imag.loc[s, "pooled_z"]], color=GRID, lw=1.4, zorder=2)
    for df, col, dx in ((perc, BLUE, -0.0), (imag, ORANGE, 0.0)):
        z = df.loc[subs, "pooled_z"].to_numpy()
        filled = (df.loc[subs, "pooled_outcome"] == blocked).to_numpy()
        ax.scatter(x[filled] + dx, z[filled], s=34, color=col, edgecolor=SURFACE, lw=0.9, zorder=4)
        ax.scatter(x[~filled] + dx, z[~filled], s=30, facecolor=SURFACE, edgecolor=col, lw=1.3, zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels(subs, rotation=0, fontsize=6.8)
    ax.set_xlim(x[0] - 0.6, x[-1] + 0.6)
    ax.set_ylim(-4.4, 4.6)
    ax.set_yticks([-2, -1, 0, 1, 2, 3, 4])
    ax.spines["left"].set_bounds(-2.6, 4.6)
    ax.set_ylabel("Held-out beat-phase decoding (z)")
    grid_y(ax)
    ax.text((x[0] + x[4]) / 2, 4.45, "stimulus v1 (corrected)", ha="center", color=INK2, fontsize=6.8, va="top")
    ax.text((x[5] + x[9]) / 2, 4.45, "stimulus v2", ha="center", color=INK2, fontsize=6.8, va="top")
    n_pb = int((perc.pooled_outcome == blocked).sum())
    n_ib = int((imag.pooled_outcome == blocked).sum())
    med_i = float(imag.pooled_z.median())
    handles = [
        Line2D([], [], marker="o", lw=0, color=BLUE, ms=5.5, label=f"Perception: beat-locked {n_pb}/10"),
        Line2D([], [], marker="o", lw=0, color=ORANGE, ms=5.5,
               label=f"Cued imagery: beat-locked {n_ib}/10 (median z {abs(med_i):.2f})"),
        Line2D([], [], marker="o", lw=0, mfc=SURFACE, mec=INK2, ms=5.5, label="hollow = nothing beat-locked (frozen rule)"),
    ]
    ax.legend(handles=handles, loc="lower left", borderaxespad=0.1, handletextpad=0.3)
    panel_letter(ax, "B", "Sound-driven locking, no ring (N = 10)")

    ax2 = fig.add_subplot(gs[1])
    for df, col, dx in ((perc, BLUE, -0.15), (imag, ORANGE, 0.15)):
        p = df.loc[subs, ["pooled_area_p0", "pooled_area_p1"]].max(axis=1).to_numpy()
        ax2.scatter(x + dx, p, s=26, color=col, edgecolor=SURFACE, lw=0.8, zorder=4)
    ax2.axhspan(0.004, 0.05, color="#f3f2ef", zorder=0)
    ax2.axhline(0.05, color=INK2, lw=0.8, ls=(0, (2, 2)), zorder=2)
    ax2.text(x[-1] + 0.55, 0.035, "ring zone: both halves p ≤ 0.05", color=INK2, fontsize=6.8,
             ha="right", va="top")
    ax2.set_yscale("log")
    ax2.set_ylim(0.01, 1.05)
    ax2.set_yticks([0.01, 0.05, 0.1, 0.3, 1])
    ax2.set_yticklabels(["0.01", "0.05", "0.1", "0.3", "1"])
    ax2.set_xticks(x)
    ax2.set_xticklabels(subs, fontsize=6.8)
    ax2.set_xlim(x[0] - 0.6, x[-1] + 0.6)
    ax2.set_ylabel("Signed-area p (worse half)")
    grid_y(ax2)
    def n_rings(df):
        return int((df[["pooled_area_p0", "pooled_area_p1"]].max(axis=1) <= 0.05).sum())
    ax2.set_title(f"Rings: {n_rings(perc)}/10 perception, {n_rings(imag)}/10 imagery", loc="left", color=INK2,
                  fontsize=8.3, pad=4)


def panel_c(fig, gs, orig, perc, shifts):
    ax = fig.add_subplot(gs[0])
    # constant offsets measured on the fixed v1 WAVs (explore_tempo.py) and the
    # windowed-lag drift for S11/S12 (COHORT_AUDIT.md, "Settled by the fixed audio")
    rows = [
        ("S01", shifts[1], shifts[1], "constant"),
        ("S02", shifts[2], shifts[2], "constant"),
        ("S22", shifts[22], shifts[22], "constant"),
        ("S11", 100.0, 425.0, "drift"),
        ("S12", 90.0, 135.0, "drift"),
    ]
    y = np.arange(len(rows))[::-1]
    ax.axvline(0, color=MUTED, lw=0.7)
    for yi, (name, lo, hi, kind) in zip(y, rows):
        if kind == "constant":
            ax.barh(yi, lo, height=0.5, color=AQUA, edgecolor=SURFACE, lw=0, zorder=3)
            if lo > 0:
                ax.text(lo + 8, yi, f"{lo:+.1f} ms", va="center", ha="left", fontsize=7, color=INK)
            else:
                ax.text(lo - 8, yi, f"{lo:+.1f} ms".replace("-", "−"), va="center", ha="right",
                        fontsize=7, color=INK)
        else:
            ax.barh(yi, hi - lo, left=lo, height=0.5, color=SURFACE, edgecolor=AQUA, lw=1.3,
                    hatch="////", zorder=3)
            ax.text(hi + 8, yi, f"+{lo:.0f}→+{hi:.0f} ms", va="center", ha="left", fontsize=7, color=INK)
    ax.text(shifts[22] - 8, y[2] - 0.42, "≈⅓ beat", ha="right", va="top", fontsize=6.6, color=INK2)
    ax.text(425 + 8, y[3] - 0.42, ">1 beat by end", ha="left", va="top", fontsize=6.6, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(-330, 640)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlabel("v1 music onset relative to beat grid (ms)")
    ax.xaxis.grid(True, color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=AQUA, label="constant offset"),
        plt.Rectangle((0, 0), 1, 1, facecolor=SURFACE, edgecolor=AQUA, hatch="////",
                      label="drift, 2–3% slower"),
    ]
    ax.legend(handles=handles, loc="upper right", borderaxespad=0.0, handlelength=1.6)
    panel_letter(ax, "C", "Data-integrity audit: v1 stimuli")

    ax2 = fig.add_subplot(gs[1])
    v1 = ["P01", "P04", "P05", "P06", "P07"]
    v2 = ["P09", "P11", "P12", "P13", "P14"]
    xs = np.array([0.0, 1.0])
    for s in v1:
        a, b = float(orig.loc[s, "pooled_z"]), float(perc.loc[s, "pooled_z"])
        ax2.plot(xs, [a, b], color=AQUA, lw=1.2, alpha=0.55, zorder=3)
        ax2.scatter(xs, [a, b], s=16, color=AQUA, edgecolor=SURFACE, lw=0.6, zorder=4)
    m_o = float(orig.loc[v1, "pooled_z"].mean())
    m_c = float(perc.loc[v1, "pooled_z"].mean())
    m_v2 = float(perc.loc[v2, "pooled_z"].mean())
    ax2.plot(xs, [m_o, m_c], color=INK, lw=2.2, zorder=5)
    ax2.scatter(xs, [m_o, m_c], s=34, color=INK, edgecolor=SURFACE, lw=0.9, zorder=6)
    ax2.text(-0.06, m_o, f"v1 mean {m_o:.2f}", ha="right", va="center", fontsize=7.2, color=INK)
    ax2.text(1.06, m_c, f"{m_c:.2f}", ha="left", va="center", fontsize=7.2, color=INK)
    ax2.axhline(m_v2, color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=2)
    ax2.text(-0.06, m_v2, f"v2 mean {m_v2:.2f}", ha="right", va="center", fontsize=7.2, color=INK2,
             bbox=dict(boxstyle="square,pad=0.15", fc=SURFACE, ec="none"), zorder=7)
    ax2.axhline(0, color=MUTED, lw=0.6)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(["pre-fix grids", "corrected"])
    ax2.set_xlim(-0.75, 1.75)
    ax2.set_ylabel("Pooled decoding z, v1 cohort")
    ax2.set_ylim(-2.0, 3.8)
    grid_y(ax2)
    ax2.set_title("Correction closes ~half the cohort gap", loc="left", color=INK2, fontsize=8.3, pad=4)


def main():
    det, lay, a80_sep, perc, imag, orig, shifts = load()
    fig = plt.figure(figsize=(11.0, 6.6))
    outer = GridSpec(1, 3, figure=fig, left=0.065, right=0.985, top=0.92, bottom=0.085, wspace=0.34)
    sub = dict(height_ratios=[1.25, 1.0], hspace=0.5)
    panel_a(fig, outer[0].subgridspec(2, 1, **sub), det, lay, a80_sep)
    panel_b(fig, outer[1].subgridspec(2, 1, **sub), perc, imag)
    panel_c(fig, outer[2].subgridspec(2, 1, **sub), orig, perc, shifts)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"hero_summary.{ext}", dpi=220 if ext == "png" else None)
    print("wrote", OUT / "hero_summary.png", "and .pdf")


if __name__ == "__main__":
    main()
