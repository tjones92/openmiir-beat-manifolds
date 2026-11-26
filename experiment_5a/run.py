"""Run the complete Experiment 5A analysis or redraw its saved results."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from extract import extract
from geometry import fit_pca, fourier, measure, organization, phase_cycles, project, recurrence

HERE = Path(__file__).resolve().parent
PERIODS = (.5, 1, 2, 4)


def run(cfg, root, out):
    x,t,grid,ch,pairs,base,match,base_ids = extract(cfg,root,out)
    fs = 1/(t[1]-t[0])
    # WAV metadata selects the end of the cue independently of the musical phase labels.
    fit = np.arange(len(t)) >= int(np.floor(cfg["cue_duration_s"]*fs))
    music, mt = x[:,fit], t[fit]
    first, origin, end = cfg["first_music_beat"],cfg["phase_origin_beat"],cfg["boundary_beat"]
    model = fit_pca(music)
    center, basis, values = model
    pc = project(x,model,len(ch))
    cols = [f"PC{i+1}" for i in range(len(values))]
    pd.DataFrame(basis,index=ch,columns=cols).rename_axis("channel").to_csv(out/"loadings.csv")
    pd.DataFrame(dict(component=cols,variance_uv2=values,fraction=values/values.sum(),
                      cumulative_fraction=np.cumsum(values)/values.sum())).to_csv(out/"variance.csv",index=False)
    fold_models, heldout, fold_rows = [],[],[]
    for i in range(len(x)):
        train = np.arange(len(x)) != i
        fm = fit_pca(music[train])
        projected = project(x[i],fm,10)
        heldout.append(projected)
        fold_models.append(fm)
        power = np.var(projected[fit],axis=0)
        total = np.var(music[i],axis=0).sum()
        for k in range(10):
            fold_rows.append((i+1,k+1,fm[2][k]/fm[2].sum(),power[k]/total))
    pd.DataFrame(fold_rows,columns=["held_out","pc","training_fraction","held_out_fraction"]).to_csv(out/"held_out_variance.csv",index=False)
    np.savez_compressed(out/"held_out.npz",scores_uv=heldout,centers_uv=[m[0] for m in fold_models],
                        bases=[m[1] for m in fold_models],variances_uv2=[m[2] for m in fold_models])
    coord = np.interp(t,grid,np.arange(len(grid)),left=np.nan,right=np.nan)
    angles = np.stack([360*((coord-origin)%p)/p for p in PERIODS])
    np.savez_compressed(out/"states.npz",eeg_uv=x,scores_uv=pc,channels=ch,time_s=t,fit_mask=fit,
                        beat_coordinate=coord,periods_beats=PERIODS,phase_deg=angles,
                        midi_time_s=grid,center_uv=center,basis=basis,variance_uv2=values,
                        trials=[p["trial"] for p in pairs],audio_sample=[p["audio_marker_sample"] for p in pairs],
                        fs_hz=fs, baseline_uv=base,matched_mask=match,baseline_trials=base_ids+1)
    rng = np.random.default_rng(cfg["seed"])
    geometry, controls, phase = [],[],[]
    bins = cfg["phase_bins"]
    def measurements(traces,times,first_beat,last_beat,ids,kind,draw):
        rows = []
        for trace,trial in zip(traces,ids):
            rows.extend(measure(times,trace,grid,first_beat,last_beat,int(trial)))
        frame = pd.DataFrame(rows)
        frame["condition"],frame["draw"] = kind,draw
        return frame
    def phase_scores(traces,kind,draw):
        for period in PERIODS:
            cycles = phase_cycles(mt,traces,grid,origin,end,period,bins)
            phase.append((kind,draw,period,organization(cycles)))
            if kind == "Music":
                for rep in range(cfg["offset_draws"]):
                    phase.append(("Offset",rep+1,period,organization(cycles,rng.integers(bins,size=len(x)))))
    ids = np.arange(1,len(x)+1)
    geometry.append(measurements(pc[:,:,:3],t,first,end,ids,"Music",0))
    phase_scores(pc[:,fit,:3],"Music",0)
    if len(base_ids):
        for kind,data in (("Matched music",x[base_ids][:,match]),("Post-playback",base)):
            # Both short conditions have their own shared PCA fit, on identical sample counts.
            geo = measurements(project(data,fit_pca(data),3),t[match],origin,origin+4,base_ids+1,kind,0)
            controls.append(geo)
    print(f"Computing {cfg['surrogate_draws']} multivariate Fourier realizations",flush=True)
    for draw in range(1,cfg["surrogate_draws"]+1):
        surrogate = fourier(music,rng)
        sur_scores = project(surrogate,fit_pca(surrogate),10)
        controls.append(measurements(sur_scores[:,:,:3],mt,first,end,ids,"Fourier",draw))
        phase_scores(sur_scores[:,:,:3],"Fourier",draw)
        if draw == 1:
            target = out/"surrogate_example"
            target.mkdir(exist_ok=True)
            recurrence(surrogate,sur_scores,mt,grid,cfg,target)
    pd.concat(geometry,ignore_index=True).to_csv(out/"geometry.csv",index=False)
    pd.concat(controls,ignore_index=True).to_csv(out/"control_geometry.csv",index=False)
    pd.DataFrame(phase,columns=["condition","draw","period_beats","organization"]).to_csv(out/"phase_organization.csv",index=False)
    print("Computing recurrence in electrode space, PC1-3 and PC1-10",flush=True)
    recurrence(x,pc,t,grid,cfg,out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=HERE/"config.json")
    parser.add_argument("--out",type=Path,default=HERE/"results")
    parser.add_argument("--render-only",action="store_true")
    parser.add_argument("--compute-only",action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if not args.render_only:
        run(json.loads(args.config.read_text()),args.config.resolve().parent,args.out)
    if not args.compute_only:
        from figures import render
        render(args.out)
    print(f"Experiment 5A outputs: {args.out.resolve()}")
