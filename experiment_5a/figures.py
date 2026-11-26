"""Native trajectories first, phase averages and controls in separate figures."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm, Normalize
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np
import pandas as pd

from geometry import at, phase_cycles, segment


COLORS = ["#1d6591","#cd602c","#27816d","#9a5282","#796925"]


def save(fig,path):
    fig.savefig(path,dpi=125,bbox_inches="tight")
    plt.close(fig)


def axes_label(ax,dims,frac):
    labels = [f"PC{k+1} ({100*frac[k]:.1f}%) · µV" for k in dims]
    ax.set_xlabel(labels[0])
    ax.set_ylabel(labels[1])
    if len(dims)==3:
        ax.set_zlabel(labels[2])


def trajectories(folder,pc,t,grid,coord,frac,first,end):
    bounds = np.max(abs(pc),axis=(0,1))*1.04
    label = "Open circles mark MIDI onsets. Arrows follow native sample order."
    palettes = [
        ("time",t,"viridis",Normalize(t[0],t[-1]),"Seconds from audio trigger"),
        ("phase",(coord%1)*360,"twilight_shifted",Normalize(0,360),"Single-beat phase (degrees)"),
        ("beat",np.floor(coord),"turbo",BoundaryNorm(np.arange(first-.5,end+.5),256),"MIDI beat index")]
    for trial,trace in enumerate(pc,1):
        onset = at(t,trace,grid[first:end])
        for kind,color,cmap,norm,bar in palettes:
            fig = plt.figure(figsize=(11,9),layout="constrained")
            fig.suptitle(f"S23 listening   /   Trial {trial}   /   {bar}\n{label}",fontsize=13)
            for panel,dims in enumerate(((0,1),(0,2),(1,2),(0,1,2)),1):
                is3 = len(dims)==3
                ax = fig.add_subplot(2,2,panel,projection="3d" if is3 else None)
                path = trace[:,dims]
                edges = np.stack((path[:-1],path[1:]),axis=1)
                valid = np.isfinite(color[:-1])
                collection = Line3DCollection if is3 else LineCollection
                if not valid.all():
                    ax.add_collection(collection(edges[~valid],colors="#aaaaaa",lw=.55,alpha=.65))
                line = collection(edges[valid],cmap=cmap,norm=norm,linewidths=.72,alpha=.84)
                line.set_array(color[:-1][valid])
                ax.add_collection(line)
                ax.scatter(*onset[:,dims].T,s=20,facecolors="none",edgecolors="#181818",linewidths=.9)
                for j in np.linspace(80,len(t)-25,5,dtype=int):
                    d = path[j+6]-path[j]
                    if is3:
                        ax.quiver(*path[j],*d,color="#17222c",arrow_length_ratio=.35,linewidth=1.3)
                    else:
                        ax.annotate("",xy=path[j+6],xytext=path[j],arrowprops=dict(arrowstyle="-|>",color="#17222c",lw=1.3))
                for axis,k in zip(("x","y","z"),dims):
                    getattr(ax,"set_"+axis+"lim")(-bounds[k],bounds[k])
                axes_label(ax,dims,frac)
                if is3:
                    ax.set_box_aspect(bounds[list(dims)])
                    ax.view_init(elev=22,azim=-55)
                else:
                    ax.set_aspect("equal",adjustable="box")
            cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),ax=fig.axes,location="bottom",shrink=.62,aspect=48)
            cb.set_label(bar + ("   ·   gray outside mapped interval" if kind!="time" else ""))
            if kind=="phase":
                cb.set_ticks([0,90,180,270,360])
            if kind=="beat":
                cb.set_ticks(range(first,end,2))
            save(fig,folder/f"trial_{trial}_{kind}.png")


def beat_figures(folder,pc,t,grid,cfg,frac):
    first,origin,end = cfg["first_music_beat"],cfg["phase_origin_beat"],cfg["boundary_beat"]
    n=len(pc)
    extent = np.max(abs(pc[:,:,:2]),axis=(0,1))*1.05
    def setup(ax):
        ax.set(xlim=(-extent[0],extent[0]),ylim=(-extent[1],extent[1]))
        ax.set_aspect("equal")
        axes_label(ax,(0,1),frac)
    def draw(ax,trace,a,b,color):
        path=segment(t,trace,grid[a],grid[b])
        ax.plot(*path[:,:2].T,color=color,lw=.65,alpha=.68)
        ax.scatter(*path[0,:2],s=14,color=color,edgecolors="black",linewidths=.45)
    for period,starts in [(1,range(first,end)),(2,range(origin,end-1,2))]:
        fig,axs=plt.subplots(2,3,figsize=(12,7),layout="constrained")
        for trial,(trace,ax) in enumerate(zip(pc,axs.flat),1):
            for j,a in enumerate(starts):
                draw(ax,trace,a,a+period,plt.cm.viridis(j/(len(starts)-1)))
            setup(ax)
            ax.set_title(f"Trial {trial}")
        axs.flat[-1].axis("off")
        fig.suptitle(f"Individual {period}-beat paths   /   Dot at start   /   Purple to yellow in onset order")
        save(fig,folder/f"individual_{period}_beat.png")
    fig,axs=plt.subplots(5,3,figsize=(13,16),layout="constrained")
    for a,ax in zip(range(first,end),axs.flat):
        for j,trace in enumerate(pc):
            draw(ax,trace,a,a+1,COLORS[j])
        ax.set_title(f"Beat {a}")
        setup(ax)
    fig.suptitle("Corresponding beats across listening trials")
    handles=[plt.Line2D([],[],color=c,label=f"Trial {j+1}") for j,c in enumerate(COLORS)]
    fig.legend(handles=handles,loc="outside lower center",ncols=5)
    save(fig,folder/"corresponding_beats.png")
    fig,axs=plt.subplots(n,3,figsize=(13,15),layout="constrained")
    for j,trace in enumerate(pc):
        for ax,(name,(lo,hi)) in zip(axs[j],cfg["sections"].items()):
            for a in range(lo,hi+1):
                draw(ax,trace,a,a+1,plt.cm.viridis((a-lo)/max(hi-lo,1)))
            setup(ax)
            ax.set_title(f"Trial {j+1} · {name} {lo}–{hi}")
    save(fig,folder/"early_middle_late.png")
    bins=cfg["phase_bins"]
    cycles=phase_cycles(t,pc[:,:,:3],grid,first,end,1,bins)
    np.savez_compressed(folder.parent/"phase_binned.npz",cycle_means_uv=cycles,beats=np.arange(first,end),
                        phase_bin_centers_deg=(np.arange(bins)+.5)*360/bins)
    fig,axs=plt.subplots(n,3,figsize=(12,14),layout="constrained")
    phase=(np.arange(bins)+.5)*360/bins
    for j,trial in enumerate(cycles):
        avg=trial.mean(axis=0)
        for path in trial:
            axs[j,0].plot(*path[:,:2].T,lw=.6,alpha=.26,color=COLORS[j])
        axs[j,0].plot(*avg[:,:2].T,color="black",lw=1.7)
        setup(axs[j,0])
        axs[j,0].set_title(f"Trial {j+1} · cycles and mean")
        for k in range(2):
            ax=axs[j,k+1]
            sd=trial[:,:,k].std(axis=0,ddof=1)
            ax.fill_between(phase,avg[:,k]-sd,avg[:,k]+sd,color=COLORS[j],alpha=.23)
            ax.plot(phase,avg[:,k],color=COLORS[j])
            ax.set(xlabel="Beat phase (degrees)",ylabel=f"PC{k+1} (µV)",ylim=(-extent[k],extent[k]),xticks=[0,90,180,270,360])
    fig.suptitle("Secondary phase-bin averages   /   Bands show ±1 SD across 15 individual beats")
    save(fig,folder/"phase_binned_variability.png")


def recurrence_figures(out,folder,grid,cfg):
    r=np.load(out/"recurrence.npz")
    tm=r["time_s"]
    marks=grid[cfg["first_music_beat"]:-1]
    fig,axs=plt.subplots(5,3,figsize=(12,16),layout="constrained")
    for k,name in enumerate(("EEG","PC3","PC10")):
        upper=np.quantile(r[name],.98)
        for j,ax in enumerate(axs[:,k]):
            im=ax.imshow(r[name][j],origin="lower",extent=[tm[0],tm[-1],tm[0],tm[-1]],vmin=0,vmax=upper,
                         interpolation="nearest",cmap="magma")
            ax.set(xticks=marks,yticks=marks)
            ax.set_xticklabels([str(b) if b%2==0 else "" for b in range(cfg["first_music_beat"],cfg["boundary_beat"])],fontsize=7)
            ax.set_yticklabels([str(b) if b%2==0 else "" for b in range(cfg["first_music_beat"],cfg["boundary_beat"])],fontsize=7)
            ax.set_title(f"Trial {j+1} · {name}")
            ax.set(xlabel="MIDI onset",ylabel="MIDI onset")
        fig.colorbar(im,ax=axs[:,k],location="bottom",label="Euclidean state distance (µV) · 98th pct. display limit")
    save(fig,folder/"recurrence.png")
    fig,axs=plt.subplots(3,1,figsize=(10,9),layout="constrained")
    real=pd.read_csv(out/"lag_distances.csv")
    control=pd.read_csv(out/"surrogate_example"/"lag_distances.csv")
    for ax,name in zip(axs,("EEG","PC3","PC10")):
        for j,group in real[real.space==name].groupby("trial"):
            ax.plot(group.lag_s,group.mean_distance_uv,lw=.7,color=COLORS[j-1],alpha=.6,label=f"Trial {j}")
        for table,style,label in ((real,"-","Music mean"),(control,"--","Fourier example mean")):
            avg=table[table.space==name].groupby("lag_s").mean(numeric_only=True)
            ax.plot(avg.index,avg.mean_distance_uv,style,color="black",label=label,lw=1.3)
        for p in (.5,1,2,4):
            ax.axvline(p*60/104,color="#875f41",lw=.8,alpha=.8)
        ax.set(title=name,xlabel="Elapsed lag (s)",ylabel="Mean distance (µV)")
    axs[0].legend(ncols=4,fontsize=8)
    fig.suptitle("Temporal recurrence   /   Vertical lines mark nominal half, one, two and four beats")
    save(fig,folder/"lag_recurrence.png")


def render(out):
    from viewer import viewer
    from report import controls_and_report
    audit=json.loads((out/"preprocessing.json").read_text())
    cfg=audit["config"]
    d=np.load(out/"states.npz")
    t,grid=d["time_s"],d["midi_time_s"]
    mask=d["fit_mask"]
    scores=d["scores_uv"][:,:,:3]
    frac=d["variance_uv2"]/sum(d["variance_uv2"])
    folder=out/"figures"
    folder.mkdir(exist_ok=True)
    fig,ax=plt.subplots(figsize=(8,4),layout="constrained")
    ax.bar(np.arange(len(frac))+1,frac*100,color="#316483")
    ax.set(xlabel="Principal component",ylabel="Explained variance (%)",title="Shared PCA · pooled broadband music samples")
    save(fig,folder/"scree.png")
    print("Rendering continuous trajectories and native beat overlays",flush=True)
    trajectories(folder,scores[:,mask],t[mask],grid,d["beat_coordinate"][mask],frac,cfg["first_music_beat"],cfg["boundary_beat"])
    beat_figures(folder,scores[:,mask],t[mask],grid,cfg,frac)
    fold=np.load(out/"held_out.npz")
    fig,axs=plt.subplots(2,3,figsize=(11,7),layout="constrained")
    lim=np.max(abs(fold["scores_uv"][:,mask,:2]),axis=(0,1))*1.04
    for j,ax in enumerate(axs.flat[:5]):
        path=fold["scores_uv"][j,mask,:2]
        ax.plot(*path.T,color=COLORS[j],lw=.55,alpha=.75)
        ax.scatter(*at(t[mask],path,grid[cfg["first_music_beat"]:-1]).T,s=12,facecolors="none",edgecolors="black")
        ax.set_title(f"Held-out trial {j+1}")
        axes_label(ax,(0,1),fold["variances_uv2"][j]/fold["variances_uv2"][j].sum())
        ax.set(xlim=(-lim[0],lim[0]),ylim=(-lim[1],lim[1]))
        ax.set_aspect("equal")
    axs.flat[-1].axis("off")
    fig.suptitle("Independent four-trial bases   /   Axes are specific to each fold")
    save(fig,folder/"held_out_trajectories.png")
    recurrence_figures(out,folder,grid,cfg)
    viewer(out,d,cfg)
    controls_and_report(out,folder,d,audit)
