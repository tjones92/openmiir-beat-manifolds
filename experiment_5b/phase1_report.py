"""Experiment 5B Phase 1: detection rates, 80% amplitudes, false-positive rates, finalists and figures.

Reads phase1/conditions_<stage>.csv. Candidate decision rules are evaluated post hoc from the stored
p-values (every rule uses both split directions and both nulls):

  area+decoding     (proposed) held-out signed area p <= alpha by trial sign-flip AND phase decoding
                    p <= alpha vs both nulls
  area(nulls)+decoding  area tested against the offset and Fourier nulls instead (fails on lines)
  winding+decoding  the plan's example, with scale-free net-turning consistency as the direction test
  area only / decoding only   single-measure references

Pipelines are ranked on ring-only conditions (Separated and Medial, no ERP): the screen showed that a
2 uV ERP alone passes the rule, so ring+ERP detection mostly measures the ERP.

Run from experiment_5b:  ..\\.venv\\Scripts\\python.exe phase1_report.py --stage screen
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from stimuli import HERE

OUT = HERE / "phase1"
ALPHA = 0.05
RULES = {"area+decoding": ("area_signflip", "decoding"), "area(nulls)+decoding": ("area", "decoding"),
         "winding+decoding": ("winding", "decoding"), "decoding only": ("decoding",)}
RING_CONDS = [("Separated", 0.0), ("Medial", 0.0), ("Separated", 2.0), ("Medial", 2.0)]
RANK_CONDS = [("Separated", 0.0), ("Medial", 0.0)]
SURFACE, INK, INK2, MUTED, GRIDC = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8985", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]


def passes(t, measures, alpha=ALPHA):
    cols = [f"p_{m}_{d}" if m == "area_signflip" else f"p_{m}_{n}_{d}"
            for m in measures for n in (("",) if m == "area_signflip" else ("offset", "fourier")) for d in (0, 1)]
    cols = list(dict.fromkeys(cols))
    return (t[cols] <= alpha).all(axis=1)


def label(row):
    return f"{row['band']}/{row['ref']}/{row['fit']}/{row['pool']}"


def a80(amps, rates):
    """Smallest amplitude where detection reaches 0.8 (log-interpolated); inf if never. If the lowest
    amplitude already reaches 0.8, the value is that amplitude (a ceiling, not an estimate)."""
    amps, rates = np.asarray(amps, float), np.maximum.accumulate(np.asarray(rates, float))
    if len(rates) == 0 or rates[-1] < 0.8:
        return np.inf
    i = int(np.argmax(rates >= 0.8))
    if i == 0:
        return amps[0]
    la, lb = np.log(amps[i - 1]), np.log(amps[i])
    return float(np.exp(la + (0.8 - rates[i - 1]) / (rates[i] - rates[i - 1]) * (lb - la)))


def ring_key(kind, erp):
    return f"{kind}{' +ERP' if erp else ''}"


def summarise(t):
    t = t.copy()
    t["pipeline"] = t.apply(label, axis=1)
    for name, ms in RULES.items():
        t[name] = passes(t, ms)
    rate = t.groupby(["pipeline", "kind", "erp", "amp"])[list(RULES)].mean().reset_index()
    rows = []
    for pipe, g in rate.groupby("pipeline"):
        row = dict(pipeline=pipe)
        for rule in RULES:
            for kind, erp in RING_CONDS:
                c = g[(g.kind == kind) & (g.erp == erp) & (g.amp > 0)].sort_values("amp")
                if len(c):
                    row[f"A80 {ring_key(kind, erp)} [{rule}]"] = a80(c.amp, c[rule])
            c = t[(t.pipeline == pipe) & (t.kind == "None")]
            row[f"rate None [{rule}]"] = float(c[rule].mean())
            row["n None"] = len(c)
            for kind, col in (("ERP only", "erp"), ("Line", "amp")):
                for v, cc in g[g.kind == kind].groupby(col):
                    row[f"rate {kind} {v:g} uV [{rule}]"] = float(cc[rule].mean())
        rows.append(row)
    return t, rate, pd.DataFrame(rows)


def rank(summary, rule="area+decoding"):
    cols = [f"A80 {k} [{rule}]" for k, _ in RANK_CONDS]
    s = summary.copy()
    s["score (geo-mean A80, uV)"] = np.exp(np.log(s[cols].clip(upper=64)).mean(axis=1))
    return s.sort_values("score (geo-mean A80, uV)")


def style():
    plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRIDC,
                         "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRIDC, "grid.linewidth": 0.6, "legend.frameon": False})


def curves(rate, pipes, rule, path, title):
    style()
    conds = [(k, e) for k, e in RING_CONDS if ((rate.kind == k) & (rate.erp == e)).any()]
    fig, axes = plt.subplots(1, len(conds), figsize=(3.4 * len(conds) + 0.6, 3.4), sharey=True, squeeze=False)
    axes = axes[0]
    lo = rate.amp[rate.amp > 0].min()
    ticks = [a for a in (0.125, 0.25, 0.5, 1, 2, 4, 8) if a >= lo]
    for ax, (kind, erp) in zip(axes, conds):
        for color, pipe in zip(SERIES, pipes):
            c = rate[(rate.pipeline == pipe) & (rate.kind == kind) & (rate.erp == erp) & (rate.amp > 0)].sort_values("amp")
            ax.plot(c.amp, c[rule], color=color, lw=2, marker="o", ms=4.5, label=pipe,
                    markeredgecolor=SURFACE, markeredgewidth=1)
        ax.axhline(0.8, color=MUTED, lw=1, ls=(0, (4, 3)))
        ax.set_xscale("log", base=2)
        ax.set_xticks(ticks, [f"{a:g}" for a in ticks])
        ax.set_ylim(-0.03, 1.03)
        ax.set_title(f"{kind} ring{' + 2 µV ERP' if erp else ''}", loc="left", fontsize=9, fontweight="bold")
        ax.set_xlabel("Planted ring, µV (electrode-space RMS)")
    axes[0].set_ylabel(f"Detection rate ({rule})")
    axes[0].text(0.02, 0.82, "80%", color=MUTED, fontsize=7.5, transform=axes[0].get_yaxis_transform())
    axes[-1].legend(loc="lower right", fontsize=7.5, handlelength=1.6)
    fig.suptitle(title, x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def heatmap(ranked, rule, path):
    style()
    cols = [c for c in (f"A80 {ring_key(k, e)} [{rule}]" for k, e in RING_CONDS) if c in ranked]
    m = ranked[cols].to_numpy(float)
    fig, ax = plt.subplots(figsize=(7.4, 0.27 * len(ranked) + 1.4))
    shown = np.log2(np.clip(m, 0.125, 16))
    ax.imshow(shown, cmap="Blues", vmin=-3.5, vmax=4.5, aspect="auto")
    ax.grid(False)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m[i, j]
            txt = "never" if not np.isfinite(v) else f"{v:.2f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7.5, color=INK if shown[i, j] < 2.0 else SURFACE)
    names = [c.split(" [")[0].replace("A80 ", "").replace(" +ERP", "\n+ 2 µV ERP") for c in cols]
    ax.set_xticks(range(len(cols)), names)
    ax.set_yticks(range(len(ranked)), ranked.pipeline)
    ax.xaxis.tick_top()
    ax.set_title(f"Amplitude for 80% detection (µV), rule {rule}\nRanked by the ring-only columns",
                 loc="left", fontsize=8.5, fontweight="bold", pad=34)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def layout_thresholds(t, pipes, rule="area+decoding"):
    """Per planted layout: the smallest amplitude from which the rule passes at every larger amplitude."""
    lay = pd.read_csv(OUT / "planted_layouts.csv")
    rows = []
    for pipe in pipes:
        for (kind, seed), g in t[(t.pipeline == pipe) & t.kind.isin(["Separated", "Medial"]) & (t.erp == 0)].groupby(["kind", "seed"]):
            g = g.sort_values("amp")
            ok = g[rule].to_numpy()
            tail = np.flatnonzero(~ok)
            thr = g.amp.iloc[tail[-1] + 1] if len(tail) and tail[-1] + 1 < len(g) else (g.amp.iloc[0] if not len(tail) else np.inf)
            ratio = lay[(lay.kind == kind) & (lay.seed == seed)].scalp_axis_ratio.iloc[0]
            rows.append(dict(pipeline=pipe, kind=kind, seed=seed, scalp_axis_ratio=ratio, threshold_uv=thr))
    return pd.DataFrame(rows)


def minor_axis_rates(t, rule="area+decoding"):
    """Detection against the planted loop's minor semi-axis on the scalp (average reference, uV)."""
    lay = pd.read_csv(OUT / "planted_layouts.csv")[["kind", "seed", "scalp_axis_ratio"]]
    r = t[t.kind.isin(["Separated", "Medial"]) & (t.erp == 0)].merge(lay, on=["kind", "seed"])
    q = r.scalp_axis_ratio
    r["minor_uv"] = q * r.amp * np.sqrt(2 / (1 + q ** 2))     # RMS radius -> minor semi-axis
    edges = np.array([0, .03, .06, .1, .15, .2, .3, .45, .7, 1, 2, 5])
    r["bin"] = pd.cut(r.minor_uv, edges)
    out = r.groupby(["pipeline", "bin"], observed=True)[rule].agg(["mean", "size"]).reset_index()
    out["minor_uv_mid"] = out.bin.apply(lambda b: np.sqrt(max(b.left, 0.015) * b.right))
    return out


def threshold_figure(th, mr, pipes, path):
    style()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 3.8), gridspec_kw=dict(width_ratios=[1, 1.15]))
    pipe = pipes[0]
    c = th[th.pipeline == pipe]
    top = 6.0
    for kind, marker, color in (("Medial", "o", SERIES[0]), ("Separated", "s", SERIES[1])):
        k = c[c.kind == kind]
        ax.scatter(k.scalp_axis_ratio, k.threshold_uv.replace(np.inf, top), marker=marker, s=36, color=color,
                   edgecolor=SURFACE, linewidth=1, label=f"{kind} layouts", zorder=3)
    ax.axhspan(4.6, 8, color=GRIDC, alpha=0.6, lw=0, zorder=1)
    ax.text(0.99, top, "not detected by 4 µV", transform=ax.get_yaxis_transform(), ha="right", va="center",
            fontsize=7.5, color=INK2)
    ax.set_yscale("log", base=2)
    ax.set_yticks([0.25, 0.5, 1, 2, 4], ["0.25", "0.5", "1", "2", "4"])
    ax.set_ylim(0.2, 8)
    ax.set_xlim(-0.02, 0.95)
    ax.set_xlabel("Scalp axis ratio of the planted loop (minor / major)")
    ax.set_ylabel("Detected from (µV, RMS radius)")
    ax.set_title(f"Each planted layout, {pipe}", loc="left", fontsize=9, fontweight="bold")
    ax.legend(fontsize=7.5, loc="center right")
    for color, p in zip(SERIES, pipes):
        m = mr[mr.pipeline == p]
        bx.plot(m.minor_uv_mid, m["mean"], color=color, lw=2, marker="o", ms=4.5, markeredgecolor=SURFACE,
                markeredgewidth=1, label=p)
    bx.axhline(0.8, color=MUTED, lw=1, ls=(0, (4, 3)))
    bx.set_xscale("log", base=2)
    ticks = [0.03, 0.06, 0.125, 0.25, 0.5, 1, 2]
    bx.set_xticks(ticks, [f"{v:g}" for v in ticks])
    bx.set_ylim(-0.03, 1.03)
    bx.set_xlabel("Minor semi-axis of the planted loop on the scalp (µV)")
    bx.set_ylabel("Detection rate (area+decoding)")
    bx.set_title("Separated and Medial pooled: detection follows the minor axis", loc="left", fontsize=9,
                 fontweight="bold")
    bx.legend(fontsize=7.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main(stage, n_finalists):
    t = pd.read_csv(OUT / f"conditions_{stage}.csv", keep_default_na=False, na_values=[""])
    t, rate, summary = summarise(t)
    rate.to_csv(OUT / f"detection_rates_{stage}.csv", index=False)
    ranked = rank(summary)
    ranked.to_csv(OUT / f"pipeline_summary_{stage}.csv", index=False)
    heatmap(ranked, "area+decoding", OUT / f"a80_heatmap_{stage}.png")
    top = list(ranked.pipeline[:4])
    curves(rate, top, "area+decoding", OUT / f"sensitivity_{stage}.png",
           f"Phase 1 {stage}: planted-ring detection, rule area+decoding")
    curves(rate, top, "winding+decoding", OUT / f"sensitivity_{stage}_winding_rule.png",
           "Same pipelines under the plan's example rule (scale-free winding + decoding)")
    if stage == "screen":
        fin = [p.split("/") for p in ranked.pipeline[:n_finalists]]
        (OUT / "finalists.json").write_text(json.dumps(fin, indent=1))
    else:
        th = layout_thresholds(t, top)
        th.to_csv(OUT / f"layout_thresholds_{stage}.csv", index=False)
        mr = minor_axis_rates(t)
        mr.to_csv(OUT / f"minor_axis_rates_{stage}.csv", index=False)
        threshold_figure(th, mr, top, OUT / f"layout_thresholds_{stage}.png")
    rule = "[area+decoding]"
    cols = ["pipeline", "score (geo-mean A80, uV)"] + [c for c in ranked.columns if rule in c]
    pd.set_option("display.width", 300)
    print(ranked[cols].rename(columns=lambda c: c.replace(" " + rule, "")).round(3).to_string(index=False))
    return ranked


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="screen")
    ap.add_argument("--finalists", type=int, default=4)
    a = ap.parse_args()
    main(a.stage, a.finalists)
