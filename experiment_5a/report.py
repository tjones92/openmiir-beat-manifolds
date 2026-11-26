"""Descriptive comparisons at the trial or realization level."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from figures import COLORS, save


def controls_and_report(out,folder,d,audit):
    geo=pd.read_csv(out/"geometry.csv")
    controls=pd.read_csv(out/"control_geometry.csv")
    phases=pd.read_csv(out/"phase_organization.csv")
    held=pd.read_csv(out/"held_out_variance.csv")
    aligned=pd.read_csv(out/"midi_return_distances.csv")
    cfg=audit["config"]
    metrics=[("rms_radius_uv","RMS radius (µV)"),("closure_fraction","Closure / path length"),
             ("direction_consistency","Directional consistency")]
    fig,axs=plt.subplots(2,3,figsize=(12,7),layout="constrained")
    for j,(metric,label) in enumerate(metrics):
        ax=axs[0,j]
        ref=geo.groupby("trial")[metric].median().mean()
        null=controls[controls.condition=="Fourier"].groupby(["draw","trial"])[metric].median().groupby("draw").mean()
        ax.hist(null,bins=12,color="#91b4c3")
        ax.axvline(ref,color="#ae4623",lw=2,label="Observed music")
        ax.set(xlabel=label,ylabel="Fourier realizations")
        ax.legend(fontsize=8)
        ax=axs[1,j]
        baseline=controls[controls.condition.isin(["Matched music","Post-playback"])]
        for trial,group in baseline.groupby("trial"):
            values=group.groupby("condition")[metric].median()
            ax.plot([0,1],values.reindex(["Matched music","Post-playback"]),"o-",color=COLORS[trial-1],alpha=.8)
        ax.set(xticks=[0,1],xticklabels=["Matched music","Post-playback"],ylabel=label,xlim=(-.2,1.2))
    fig.suptitle("Geometry controls   /   Trial medians   /   Fourier comparisons average the five trial medians")
    save(fig,folder/"geometry_controls.png")
    fig,axs=plt.subplots(1,4,figsize=(13,3.8),layout="constrained")
    phase_lines=[]
    one_counts={}
    for ax,(p,g) in zip(axs,phases.groupby("period_beats")):
        obs=g[g.condition=="Music"].organization.item()
        for j,kind in enumerate(("Fourier","Offset")):
            y=g[g.condition==kind].organization
            if p==1:
                one_counts[kind]=(int((y>=obs).sum()),len(y))
            ax.scatter(np.full(len(y),j)+.105*np.sin(np.arange(len(y))*2.4),y,s=9,color=("#508590","#b67750")[j],alpha=.45)
        ax.axhline(obs,color="black",lw=1.5)
        ax.axhline(0,color="gray",lw=.6,ls=":")
        ax.set(xticks=[0,1],xticklabels=["Fourier","Offsets"],xlim=(-.4,1.4),title=f"{p:g}-beat period")
        rng=[(g[g.condition==k].organization.min(),g[g.condition==k].organization.max()) for k in ("Fourier","Offset")]
        phase_lines.append(f"| {p:g} | {obs:.4f} | {rng[0][0]:.4f} to {rng[0][1]:.4f} | {rng[1][0]:.4f} to {rng[1][1]:.4f} |")
    axs[0].set_ylabel("Cross-trial phase organization")
    fig.suptitle("Musical phase across trials   /   Horizontal black line shows the observed alignment")
    save(fig,folder/"phase_controls.png")
    v=d["variance_uv2"]/sum(d["variance_uv2"])
    h=held[held.pc<=3].groupby("held_out").held_out_fraction.sum()
    turn=geo.groupby("trial").angular_turns.mean()
    base=controls[controls.condition!="Fourier"].groupby("condition").closure_fraction.median()
    one=aligned[aligned.period_beats==1].groupby("space").flank_mean_minus_target_uv.mean()
    delay=pd.read_csv(out/"event_pairs.csv").marker_delay_ms
    region_lines=[]
    for name,(lo,hi) in cfg["sections"].items():
        group=geo[geo.beat.between(lo,hi)]
        region_lines.append(f"| {name} ({lo}–{hi}) | {group.rms_radius_uv.median():.1f} | {group.direction_consistency.median():.3f} | {group.closure_fraction.median():.3f} |")
    report=f"""# Experiment 5A · P01 listening to Imperial March

The broadband trajectories show frequent changes of direction. The results provide little evidence for a reproducible one-beat loop in the leading principal components. The same stimulus and participant supplied all five trials.

Explore the [five-trial animation with audio](trajectory_viewer.html), [individual beat trajectories](figures/individual_1_beat.png), [recurrence by temporal lag](figures/lag_recurrence.png), and [phase-alignment controls](figures/phase_controls.png).

## What the EEG shows

* Shared PC1 explains {100*v[0]:.1f}% of voltage variance. The first three explain {100*v[:3].sum():.1f}% and the first ten explain {100*v[:10].sum():.1f}%. PC1 has same-sign loadings on {max(sum(d['basis'][:,0]>0),sum(d['basis'][:,0]<0))} of {len(v)} channels. This broadly shared scalp variation has no established anatomical source here.
* A basis learned on four trials captures {100*h.min():.1f}–{100*h.max():.1f}% of the fifth trial’s variance in its first three PCs. This measures whether the voltage subspace carries over. Beat timing played no role in fitting it.
* Across {len(geo)} individual beats, the median three-dimensional RMS radius around each beat’s own centroid is {geo.rms_radius_uv.median():.1f} µV. Median endpoint distance is {geo.closure_uv.median():.1f} µV, or {100*geo.closure_fraction.median():.1f}% of path length. A long, reversing path can have a small closure fraction. Median directional consistency in PC1–PC2 is {geo.direction_consistency.median():.3f} on a scale from 0 to 1. Mean signed turns per beat by trial are {', '.join(f'{x:+.2f}' for x in turn)} in the shared basis.
* At the actual one-beat target, state distances exceed the average of the two nearby reference times by {-one['EEG']:.1f} µV in electrode space, {-one['PC3']:.1f} µV in three PCs and {-one['PC10']:.1f} µV in ten PCs. The flanks are one eighth of a local beat on either side. This comparison gives no one-beat return minimum on average. Short-lag similarity is visible in the real and spectrum-preserving data.
* In the paired four-beat comparison, median closure/path is {base.get('Matched music',np.nan):.3f} during music and {base.get('Post-playback',np.nan):.3f} after playback. These intertrial samples can contain anticipation, carryover and task-related activity.

## Does beat phase locate the neural state?

The score measures alignment of centered three-PC phase profiles across different listening trials, relative to within-cycle energy. Positive values indicate shared phase structure. The observed one-beat score was toward the upper end of both controls. {one_counts['Fourier'][0]} of {one_counts['Fourier'][1]} Fourier realizations and {one_counts['Offset'][0]} of {one_counts['Offset'][1]} independently shifted trial alignments matched or exceeded it. This suggests modest alignment worth distinguishing from a coherent rotation. The ranges below are descriptive minima and maxima across exploratory comparisons.

| Period in beats | Observed | Multivariate Fourier range | Independent trial-offset range |
|---|---:|---:|---:|
{chr(10).join(phase_lines)}

Four-beat timing is about 0.433 Hz, below the 0.5 Hz high-pass cutoff. Only three complete four-beat cycles per trial enter this comparison. Its sensitivity is limited.

## Evolution within the excerpt

| MIDI beats | Median RMS radius (µV) | Median direction consistency | Median closure/path |
|---|---:|---:|---:|
{chr(10).join(region_lines)}

These sections describe different musical material and contain different numbers of beats. Individual paths and their phase-bin variability are shown alongside the averages.

## Scope and timing

The run used {len(d['channels'])} usable scalp channels at {float(d['fs_hz']):g} Hz. Code 1000 followed code 231 by {delay.min():.2f}–{delay.max():.2f} ms. The synchronized MIDI matches all four supplied checkpoints. The exported beat-grid CSV is marked provisional and the end of beat 18 uses the final tempo extended to boundary 19. The native recording includes the cue and the audio tail. Phase after boundary 19 is undefined.

Scalp potentials mix sources, and sound-evoked responses can organize EEG at musical times. PCA also favors high-variance patterns and may miss weaker rhythmic activity. This experiment cannot establish an internal clock, a premotor source, or generalization to imagined music. See [methods and execution instructions](../README.md).
"""
    (out/"summary.md").write_text(report,encoding="utf-8")
