"""EXPLORATORY: collect exploratory/<P>/tempo.json across participants into a table and one figure.

  ..\\.venv\\Scripts\\python.exe explore_summary.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from stimuli import HERE

OUT = HERE / "exploratory"
GROUPS = ["104-139 bpm", "158-167 bpm", "174-188 bpm", "198-212 bpm"]
SURFACE, INK, INK2, GRIDC = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def zmean(f):
    return float(np.mean(f["decoding_z_offset"] + f["decoding_z_fourier"]))


def one_sided(x):
    """Wilcoxon signed-rank (x > 0) and sign test, one-sided."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return dict(n=len(x), positive=int((x > 0).sum()), median=float(np.median(x)),
                wilcoxon_p=float(stats.wilcoxon(x, alternative="greater").pvalue) if len(x) >= 5 else None,
                sign_p=float(stats.binomtest(int((x > 0).sum()), len(x), alternative="greater").pvalue))


def cross_tests(df):
    """The three hypotheses P01 suggested, fixed before the held-out participants were summarised
    (only P04's per-subject log had been seen):
      H1 tempo-group fit decodes better than the pooled fit       tempo_z - pooled_z > 0
      H2 the 158-167 bpm group carries it                          z_158 - mean(z of other groups) > 0
      H3 response phase shifts with tempo (fixed latency)          count of p_tempo <= .05 vs a 5% rate
    Plus the area test: participants passing in both halves, and SNR vs the better half's area p."""
    others = df[[f"{g.split(' ')[0]}_z" for g in GROUPS if g != "158-167 bpm"]].mean(axis=1)
    k = int((df.p_tempo <= .05).sum())
    out = dict(
        participants=list(df.subject),
        H1_tempo_minus_pooled_z=one_sided(df.tempo_z - df.pooled_z),
        H2_158_minus_other_groups_z=one_sided(df["158-167_z"] - others),
        H3_latency_p_tempo_le_05=dict(count=k, n=len(df),
                                      binomial_p_vs_5pct=float(stats.binomtest(k, len(df), 0.05, alternative="greater").pvalue),
                                      tau_ms=[float(v) for v in df.tau_ms]),
        tempo_fit_decoding_passes_rule=int((df.tempo_pmax <= .05).sum()),
        pooled_fit_decoding_passes_rule=int((df.pooled_pmax <= .05).sum()),
        pooled_outcomes=df.pooled_outcome.value_counts().to_dict(),
        tempo_outcomes=df.tempo_outcome.value_counts().to_dict(),
        pooled_area_both_halves_pass=int(((df.pooled_area_p0 <= .05) & (df.pooled_area_p1 <= .05)).sum()),
        tempo_area_both_halves_pass=int(((df.tempo_area_p0 <= .05) & (df.tempo_area_p1 <= .05)).sum()),
        spearman_snr_vs_min_area_p=[float(v) for v in stats.spearmanr(
            df.pooled_snr, np.minimum(df.pooled_area_p0, df.pooled_area_p1))],
        best_group=df[[f"{g.split(' ')[0]}_z" for g in GROUPS]].idxmax(axis=1).value_counts().to_dict(),
    )
    raw = {"H1": out["H1_tempo_minus_pooled_z"]["wilcoxon_p"], "H2": out["H2_158_minus_other_groups_z"]["wilcoxon_p"],
           "H3": out["H3_latency_p_tempo_le_05"]["binomial_p_vs_5pct"]}
    if all(v is not None for v in raw.values()):
        order, m, run, holm = sorted(raw, key=raw.get), len(raw), 0.0, {}
        for i, h in enumerate(order):
            run = max(run, min(1.0, (m - i) * raw[h]))
            holm[h] = run
        out["holm_adjusted_p"] = holm
    return out


V1 = ("P01", "P04", "P05", "P06", "P07")


def main(suffix="", v1_suffix="", tag="", title="perception"):
    rows = []
    subs = ["P01", "P04", "P05", "P06", "P07", "P09", "P11", "P12", "P13", "P14"]
    paths = [OUT / (sj + suffix + (v1_suffix if sj in V1 else "")) / "tempo.json" for sj in subs]
    for p in [q for q in paths if q.exists()]:
        r = json.loads(p.read_text())
        ex = OUT / "states" / f"{r['subject']}_extract.json"
        ica = json.loads(ex.read_text())["ica"]["exclude"] if ex.exists() else None
        if r["subject"] == "P01":
            ica = [0, 1]
        F, L = r["fits"], r["latency"]
        row = dict(subject=r["subject"], trials=r["trials"], cycles=r["cycles"], channels=r["channels"],
                   ica_exclude=str(ica))
        for fit in ["pooled", "tempo"] + GROUPS:
            if fit not in F:
                continue
            f = F[fit]
            k = fit.split(" ")[0]
            row[f"{k}_dec0"], row[f"{k}_dec1"] = f["decoding"]
            row[f"{k}_z"] = zmean(f)
            row[f"{k}_pmax"] = max(f["decoding_p_offset"] + f["decoding_p_fourier"])
            row[f"{k}_area_p0"], row[f"{k}_area_p1"] = f["area_signflip_p"]
            row[f"{k}_snr"] = float(np.mean(f["radius_over_fourier_floor"]))
            row[f"{k}_outcome"] = f["rule_outcome"]
        row.update(tau_ms=L["tau_ms"], tau_lo=L["tau_ci_ms"][0], tau_hi=L["tau_ci_ms"][1],
                   R_tau=L["R_at_tau"], R_zero=L["R_at_zero"], p_tempo=L["p_tempo"], p_locked=L["p_locked"])
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"summary{tag}.csv", index=False)

    agg = {"primary: held-out participants (P01 excluded; discovery subject)": cross_tests(df[df.subject != "P01"]),
           "secondary: all participants incl. P01": cross_tests(df)}
    (OUT / f"summary{tag}.json").write_text(json.dumps(agg, indent=2), encoding="utf-8")
    pd.set_option("display.width", 250)
    cols = ["subject", "trials", "ica_exclude", "pooled_z", "tempo_z", "pooled_pmax", "tempo_pmax",
            "pooled_area_p0", "pooled_area_p1", "tempo_area_p0", "tempo_area_p1", "pooled_snr",
            "tau_ms", "tau_lo", "tau_hi", "p_tempo", "p_locked"]
    print(df[cols].round(3).to_string(index=False))
    print(df[["subject"] + [f"{g.split(' ')[0]}_z" for g in GROUPS]].round(2).to_string(index=False))
    print(json.dumps(agg, indent=1))
    figure(df, tag, title)


def figure(df, tag="", title="perception"):
    plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRIDC,
                         "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False})
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.9), gridspec_kw=dict(width_ratios=[1, 1.3, 1.2, 1]))
    for _, r in df.iterrows():
        c = "#8a8985" if r.subject == "P01" else "#2a78d6" if r.tempo_z > r.pooled_z else "#eb6834"
        ax[0].plot([0, 1], [r.pooled_z, r.tempo_z], color=c, lw=1.3, marker="o", ms=4,
                   ls="--" if r.subject == "P01" else "-")
        ax[0].text(1.04, r.tempo_z, r.subject + (" (discovery)" if r.subject == "P01" else ""), fontsize=7,
                   va="center", color=INK2)
    ax[0].axhline(1.645, color=GRIDC, ls="--", lw=1)
    ax[0].set_xticks([0, 1], ["pooled", "tempo groups"])
    ax[0].set_xlim(-0.2, 1.3)
    ax[0].set_ylabel("decoding z vs own nulls (mean of 2 nulls x 2 directions)")
    ax[0].set_title("Pooled vs tempo-group fit", loc="left", fontweight="bold")

    Z = df[[f"{g.split(' ')[0]}_z" for g in GROUPS]].to_numpy(float)
    im = ax[1].imshow(Z.T, cmap="RdBu_r", vmin=-4, vmax=4, aspect="auto")
    ax[1].set_yticks(range(len(GROUPS)), GROUPS)
    ax[1].set_xticks(range(len(df)), df.subject, fontsize=7.5)
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            if np.isfinite(Z[i, j]):
                ax[1].text(i, j, f"{Z[i, j]:.1f}", ha="center", va="center", fontsize=6.5)
    fig.colorbar(im, ax=ax[1], fraction=0.04)
    ax[1].set_title("Decoding z by tempo group", loc="left", fontweight="bold")

    y = np.arange(len(df))
    col = ["#2a78d6" if p <= .05 else "#8a8985" for p in df.p_tempo]
    ax[2].errorbar(df.tau_ms, y, xerr=[df.tau_ms - df.tau_lo, df.tau_hi - df.tau_ms], fmt="none", ecolor=GRIDC)
    ax[2].scatter(df.tau_ms, y, c=col, s=25, zorder=3)
    ax[2].axvline(0, color=INK2, lw=1)
    ax[2].axvspan(80, 220, color="#1f9e74", alpha=0.08, label="N1-P2 range")
    ax[2].set_yticks(y, df.subject, fontsize=7.5)
    ax[2].set_xlabel("fitted latency tau (ms); blue: phase depends on tempo (p <= .05)")
    ax[2].set_title("Fixed-latency fit across stimuli", loc="left", fontweight="bold")
    ax[2].legend(fontsize=7, loc="lower right")

    for k, (c, lab) in enumerate((("#2a78d6", "pooled"), ("#eb6834", "tempo groups"))):
        pre = "pooled" if k == 0 else "tempo"
        ax[3].scatter(df[f"{pre}_snr"], np.minimum(df[f"{pre}_area_p0"], df[f"{pre}_area_p1"]), color=c, s=20,
                      label=f"{lab}, better half")
        ax[3].scatter(df[f"{pre}_snr"], np.maximum(df[f"{pre}_area_p0"], df[f"{pre}_area_p1"]), color=c, s=20,
                      marker="x", label=f"{lab}, worse half")
    ax[3].axhline(0.05, color=INK2, ls="--", lw=1)
    ax[3].set_yscale("log")
    ax[3].set_xlabel("held-out radius / Fourier floor (SNR proxy)")
    ax[3].set_ylabel("area sign-flip p")
    ax[3].set_title("Area test vs SNR", loc="left", fontweight="bold")
    ax[3].legend(fontsize=6.5)
    fig.suptitle(f"EXPLORATORY · frozen pipeline across OpenMIIR participants ({title})", x=0.01, ha="left",
                 fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / f"summary{tag}.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="", help="folder suffix for every participant, e.g. _c2")
    ap.add_argument("--v1-suffix", default="", help="extra folder suffix for v1 participants, e.g. _v1audio")
    ap.add_argument("--tag", default="")
    ap.add_argument("--title", default="perception")
    a = ap.parse_args()
    main(a.suffix, a.v1_suffix, a.tag, a.title)
