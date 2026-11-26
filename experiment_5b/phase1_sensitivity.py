"""Experiment 5B Phase 1: choose the pipeline on planted rings, blind to the real data's loops.

Substrate (noise). The real cleaned perception EEG, with each trial's analysis block independently
time-reversed (p = 0.5) and circularly shifted by a random amount. This keeps the EEG's spectrum,
cross-channel covariance and non-stationarity, but any real beat-locked loop ends up with a random
phase and a random winding direction in every trial. Beat-phase averages of the unshuffled real data
are never computed in this script.

Planted signals. Dipoles in a 4-shell sphere head model (MNE defaults, BioSemi-64 positions, as in 5A),
expressed in the recording's CMS reference (CMS modelled midway between PO3 and POz), passed through the
same 0.5-30 Hz FIR, ocular ICA projection and optional 8 Hz low-pass as the data. Filtering is temporal
and ICA is spatial, so cleaning acts separately on each source time course and topography (5A verified
the superposition to 1e-11 uV).
  Separated  FC3/FC4 radial dipoles in quadrature (5A); best case for a scalp loop
  Medial     16 phase-tuned dipoles on the SMA/pre-SMA medial walls (5A); scalp image is a flat oval
  Line       one radial dipole under FCz oscillating once per beat; phase-locked but not a loop
  ERP        bilateral auditory-cortex N1 (+P1) and P2 sources with distinct orientations, firing at
             fixed millisecond latencies after every music beat. A beat-locked response to the sound
             whose phase position changes with tempo. Used as a distractor (2 uV) or on its own.
Amplitude = RMS radius of the cleaned signal in electrode space (average reference, 0.5-30 Hz),
over all analysis blocks, matching the 5A definition.

Every condition is analysed with all 24 pipelines (phase1_core) and both nulls.

Run from experiment_5b:  ..\\.venv\\Scripts\\python.exe phase1_sensitivity.py --stage screen
"""
import argparse
import json
import time
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from phase1_core import BINS, MEASURES, Stimulus, evaluate, offset_draws, p_value, reference_matrices
from stimuli import HERE, load_config, resolve

OUT = HERE / "phase1"
FMAX = {"bb": 40.0, "lp": 12.0}
STAGES = {
    # screen: every pipeline, doubling amplitudes, few seeds
    "screen": dict(seeds=5, amps=[0.5, 1, 2, 4, 8], distractor=[0.0, 2.0], line_amps=[2, 8], erp_only=[2.0],
                   offset_draws=100, fourier_draws=100, extra_null_seeds=0, pipelines=None),
    # detail: finalist pipelines, finer and lower amplitudes, more seeds, ring-only sweeps (the screen
    # showed a 2 uV ERP alone passes the rule, so ring+ERP rates measure the ERP), ERP-only and line
    # controls, and 100 no-ring substrates for the false-positive rate
    "detail": dict(seeds=20, amps=[0.125, 0.25, 0.375, 0.5, 0.75, 1, 1.5, 2, 3, 4], distractor=[0.0],
                   line_amps=[2, 4, 8], erp_only=[0.5, 1.0, 2.0], offset_draws=200, fourier_draws=200,
                   extra_null_seeds=80, pipelines="finalists"),
    "quick": dict(seeds=1, amps=[2, 8], distractor=[0.0, 2.0], line_amps=[8], erp_only=[2.0], offset_draws=20,
                  fourier_draws=20, extra_null_seeds=0, pipelines=None),
}
N_MEDIAL = 16
ERP_UV = 2.0


# --------------------------------------------------------------------------- head model
def head_model(channels, fs):
    info = mne.create_info(list(channels), fs, "eeg")
    info.set_montage("biosemi64")
    sphere = mne.make_sphere_model("auto", "auto", info, verbose=False)
    r0, radius = np.asarray(sphere["r0"]), float(sphere["layers"][-1]["rad"])
    elec = {c["ch_name"]: c["loc"][:3].copy() for c in info["chs"]}
    full = mne.create_info(mne.channels.make_standard_montage("biosemi64").ch_names, fs, "eeg")
    full.set_montage("biosemi64")                             # template positions, incl. bad channels,
    landmarks = {c["ch_name"]: c["loc"][:3].copy() for c in full["chs"]}   # for placing sources only
    mid = (elec["PO3"] + elec["POz"]) / 2
    rad = np.mean([np.linalg.norm(elec[c] - r0) for c in ("PO3", "POz")])
    cms = r0 + rad * (mid - r0) / np.linalg.norm(mid - r0)
    pos = dict(elec, CMS=cms)
    info2 = mne.create_info(list(channels) + ["CMS"], fs, "eeg")
    info2.set_montage(mne.channels.make_dig_montage(ch_pos=pos, coord_frame="head"))
    return info2, sphere, r0, radius, landmarks


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def gains(info2, sphere, rr, nn):
    """Scalp potential (uV per nAm) relative to CMS, one column per source; CMS row dropped."""
    src = mne.setup_volume_source_space(pos=dict(rr=rr, nn=nn), sphere=sphere, verbose=False)
    if src[0]["nuse"] != len(rr):
        raise ValueError("A planted dipole fell outside the sphere model's brain layer")
    fwd = mne.make_forward_solution(info2, trans=None, src=src, bem=sphere, eeg=True, meg=False, verbose=False)
    free = fwd["sol"]["data"].reshape(len(info2["ch_names"]), len(rr), 3)
    g = np.einsum("cks,ks->ck", free, nn) * 1e-9 * 1e6
    return g[:-1] - g[-1:]


def layout(kind, seed, r0, radius, elec):
    """Sources (rr, nn), preferred phases theta and start phase phi0, as in 5A for Separated/Medial."""
    rng = np.random.default_rng([52301, seed, {"Separated": 0, "Medial": 1, "Line": 2}[kind]])
    if kind == "Separated":
        u = unit(np.stack([elec["FC3"] - r0, elec["FC4"] - r0]))
        rr, nn, theta = r0 + (radius - 0.025) * u, u, np.array([0, np.pi / 2])
    elif kind == "Medial":
        u = unit(elec["FCz"] - r0)
        base = r0 + (radius - 0.030) * u
        side = np.repeat([-1.0, 1.0], N_MEDIAL // 2)
        offset = np.column_stack([side * 0.005, rng.uniform(-0.015, 0.020, N_MEDIAL),
                                  rng.uniform(-0.010, 0.005, N_MEDIAL)])
        rr = base + offset
        nn = unit(np.column_stack([-side, np.zeros(N_MEDIAL), np.zeros(N_MEDIAL)]) + 0.3 * u)
        theta = rng.permutation(2 * np.pi * np.arange(N_MEDIAL) / N_MEDIAL)
    else:
        u = unit(elec["FCz"] - r0)[None]
        rr, nn, theta = r0 + (radius - 0.025) * u, u, np.zeros(1)
    return rr, nn, theta, rng.uniform(0, 2 * np.pi)


def erp_sources(r0, radius, elec):
    """Bilateral auditory cortex, 4 cm under T7/T8. N1 dipoles point up (vertex negative when the
    moment is negative); P2 dipoles sit 1.5 cm more anterior and tilt forward."""
    out = {}
    for name, shift, tilt in (("N1", 0.0, 0.3), ("P2", 0.015, 0.8)):
        rr = np.stack([r0 + (radius - 0.040) * unit(elec[c] - r0) + np.array([0, shift, 0.005 if shift else 0])
                       for c in ("T7", "T8")])
        nn = unit(np.tile([0.0, tilt, 1.0], (2, 1)))
        out[name] = (rr, nn)
    return out


# --------------------------------------------------------------------------- cleaning
def ica_projection(ica, channels, fs, exclude):
    info = mne.create_info(list(channels), fs, "eeg")
    out = []
    for scale in (1e-6, 0.0):
        raw = mne.io.RawArray(np.eye(len(channels)) * scale, info, verbose=False)
        ica.apply(raw, exclude=exclude, verbose=False)
        out.append(raw.get_data())
    return (out[0] - out[1]) / 1e-6                          # x_clean = P @ x


def clean_course(x, fs, cfg, pad):
    """Temporal part of the cleaning for one source time course: 0.5-30 Hz FIR, then the 8 Hz low-pass."""
    z = np.concatenate([np.zeros(pad), x, np.zeros(pad)])[None]
    bb = mne.filter.filter_data(z, fs, *cfg["filter_hz"], verbose=False)
    lp = mne.filter.filter_data(bb, fs, None, cfg["phase1"]["lowpass_hz"], verbose=False)
    return {"bb": bb[0, pad:-pad], "lp": lp[0, pad:-pad]}


def courses(stim, g, fs):
    """Ring (cos, sin of beat phase under a raised-cosine envelope) and ERP (N1, P2) time courses."""
    u, t = stim.u, stim.t
    on = np.clip(u + 1, 0, 1)
    off = np.clip(len(g) - u, 0, 1)                           # boundary index len(g)-1, off over one beat
    env = np.sin(np.pi / 2 * on) ** 2 * np.sin(np.pi / 2 * off) ** 2
    gauss = lambda tau, m, s: np.exp(-0.5 * ((tau - m) / s) ** 2)
    n1, p2 = np.zeros_like(t), np.zeros_like(t)
    for onset in g:
        tau = t - onset
        n1 += 0.3 * gauss(tau, 0.050, 0.012) - gauss(tau, 0.100, 0.022)
        p2 += 0.8 * gauss(tau, 0.185, 0.035)
    return {"c": env * np.cos(2 * np.pi * u), "s": env * np.sin(2 * np.pi * u), "n1": n1, "p2": p2}


# --------------------------------------------------------------------------- set-up
def setup(cfg, draws, seeds, rng_seed=52301):
    p1 = cfg["phase1"]
    d = np.load(OUT / "perception_states.npz")
    channels, fs, margin = [str(c) for c in d["channels"]], float(d["fs_hz"]), float(d["margin_s"])
    stims, rows = [], []
    for j, sid in enumerate(p1["stimuli"]):
        g = d[f"S{sid:02d}_grid_s"]
        n = d[f"S{sid:02d}_bb"].shape[1]
        st = Stimulus(sid, g, fs, margin, n)
        stims.append(st)
        for pos, tr in enumerate(d[f"S{sid:02d}_trials"]):
            rows.append(dict(stimulus=sid, trial=int(tr), cycles=st.cycles, half=(pos + j) % 2,
                             group=next(k for k, v in enumerate(p1["tempo_groups"].values()) if sid in v),
                             stim_index=j, pos=pos))
    trials = pd.DataFrame(rows)
    T = len(trials)
    rng = np.random.default_rng(rng_seed)
    pad = round(cfg["padding_s"] * fs)

    # Planted time courses: per stimulus averages, Fourier banks (draws, trials, bins) and block energy
    planted_phase = {}
    names = ("c", "s", "n1", "p2")
    unit_ta = {b: {k: np.zeros((T, BINS)) for k in names} for b in FMAX}
    unit_four = {b: {k: np.zeros((draws, T, BINS), "float32") for k in names} for b in FMAX}
    gram = {k1: {k2: 0.0 for k2 in names} for k1 in names}   # sum over block samples (bb), for normalising
    n_samples = 0
    data_four = {b: np.zeros((draws, T, BINS, len(channels)), "float32") for b in FMAX}
    subs = {b: np.zeros((seeds, T, BINS, len(channels)), "float32") for b in FMAX}
    t0 = time.time()
    for st in stims:
        cs = courses(st, st.g, fs)
        cleaned = {k: clean_course(v, fs, cfg, pad) for k, v in cs.items()}
        idx = np.flatnonzero(trials.stimulus == st.sid)
        for k1 in names:
            for k2 in names:
                gram[k1][k2] += len(idx) * float(cleaned[k1]["bb"][st.sel] @ cleaned[k2]["bb"][st.sel])
        n_samples += len(idx) * len(st.sel)
        for i in idx:
            ph_x = rng.uniform(0, 2 * np.pi, (draws, len(st.freqs)))
            ph_p = rng.uniform(0, 2 * np.pi, (draws, len(st.freqs)))
            # Substrates: the block reversed (p = .5) and circularly shifted, independently per seed and trial
            shuffles = []
            for k in range(seeds):
                r = np.random.default_rng([rng_seed, 7, k, int(i)])
                shuffles.append((r.random() < 0.5, int(r.integers(len(st.sel)))))
            for b in FMAX:
                blk = d[f"S{st.sid:02d}_{b}"][trials.pos[i]].astype(float)[st.sel]
                data_four[b][:, i] = st.fourier_averages(blk, ph_x, FMAX[b])
                for k, (rev, shift) in enumerate(shuffles):
                    subs[b][k, i] = st.W @ np.roll(blk[::-1] if rev else blk, shift, axis=0)
                for k in names:
                    unit_ta[b][k][i] = st.average(cleaned[k][b])
                    unit_four[b][k][:, i] = st.fourier_averages(cleaned[k][b][st.sel], ph_p, FMAX[b])
        print(f"  S{st.sid:02d} banks ready ({time.time() - t0:.0f} s)", flush=True)

    return dict(channels=channels, fs=fs, trials=trials, stims=stims, unit_ta=unit_ta, unit_four=unit_four,
                gram=gram, n_samples=n_samples, data_four=data_four, subs=subs)


def topographies(cfg, S, seeds, layouts):
    """Cleaned channel vectors (alpha for the cos course, beta for the sin course, or N1/P2 for the ERP),
    scaled so the planted signal has 1 uV electrode-space RMS (average reference, 0.5-30 Hz)."""
    channels, fs = S["channels"], S["fs"]
    info2, sphere, r0, radius, elec = head_model(channels, fs)
    ica = mne.preprocessing.read_ica(resolve(cfg, cfg["ica"]), verbose=False)
    P = ica_projection(ica, channels, fs, cfg["ica_exclude"])
    C = len(channels)
    avg = np.eye(C) - 1.0 / C
    gm, N = S["gram"], S["n_samples"]

    def rms(vecs):                                           # vecs: {course: channel vector}
        e = sum(gm[a][b] * float((avg @ va) @ (avg @ vb)) for a, va in vecs.items() for b, vb in vecs.items())
        return np.sqrt(e / N)

    topo, meta = {}, []
    for kind in layouts:
        for seed in range(seeds):
            rr, nn, theta, phi0 = layout(kind, seed, r0, radius, elec)
            G = gains(info2, sphere, rr, nn)
            vec = {"c": P @ (G @ np.cos(phi0 - theta)), "s": -P @ (G @ np.sin(phi0 - theta))}
            raw_vec = {"c": G @ np.cos(phi0 - theta), "s": -G @ np.sin(phi0 - theta)}
            scale = rms(vec)
            topo[(kind, seed)] = {k: v / scale for k, v in vec.items()}
            M = np.stack([avg @ topo[(kind, seed)]["c"], avg @ topo[(kind, seed)]["s"]], 1)
            sv = np.linalg.svd(M, compute_uv=False)
            meta.append(dict(kind=kind, seed=seed, scalp_axis_ratio=float(sv[1] / sv[0]),
                             nAm_per_uv=float(1 / scale), ica_kept=float(scale / rms(raw_vec))))
    src = erp_sources(r0, radius, elec)
    vec = {"n1": P @ gains(info2, sphere, *src["N1"]).sum(1), "p2": P @ gains(info2, sphere, *src["P2"]).sum(1)}
    scale = rms(vec)
    topo[("ERP", 0)] = {k: v / scale for k, v in vec.items()}
    meta.append(dict(kind="ERP", seed=0, nAm_per_uv=float(1 / scale)))
    return topo, pd.DataFrame(meta), dict(r0=r0.tolist(), radius=radius)


# --------------------------------------------------------------------------- sweep
def planted(S, band, topo_ref, key, amp, which):
    """Observed (trials, bins, C) and Fourier (draws, trials, bins, C) planted contributions."""
    obs, four = 0.0, 0.0
    for course, vec in topo_ref[key].items():
        obs = obs + amp * S["unit_ta"][band][course][:, :, None] * vec[None, None, :]
        four = four + amp * S["unit_four"][band][course][..., None] * vec[None, None, None, :].astype("float32")
    return obs, four


def run(stage, out):
    cfg = load_config()
    p1 = cfg["phase1"]
    st = STAGES[stage]
    draws = st["fourier_draws"]
    null_seeds = st["seeds"] + st["extra_null_seeds"]
    t0 = time.time()
    print(f"Stage {stage}: building substrates and Fourier banks", flush=True)
    S = setup(cfg, draws, null_seeds)
    trials = S["trials"]
    weights, half = trials.cycles.to_numpy(float), trials.half.to_numpy()
    groups_tempo, groups_all = trials.group.to_numpy(), np.zeros(len(trials), int)
    kinds = ["Separated", "Medial"] + (["Line"] if st["line_amps"] else [])
    topo, topo_meta, geom = topographies(cfg, S, st["seeds"], kinds)
    topo_meta.to_csv(out / "planted_layouts.csv", index=False)
    refs = reference_matrices(S["channels"], S["fs"])
    print(f"  set-up done ({time.time() - t0:.0f} s)", flush=True)

    conds = [dict(kind="None", seed=k, amp=0.0, erp=0.0) for k in range(null_seeds)]
    conds += [dict(kind="ERP only", seed=k, amp=0.0, erp=e) for e in st["erp_only"] for k in range(st["seeds"])]
    for kind in ("Separated", "Medial"):
        for k in range(st["seeds"]):
            for a in st["amps"]:
                for e in st["distractor"]:
                    conds.append(dict(kind=kind, seed=k, amp=a, erp=e))
    for k in range(st["seeds"]):
        for a in st["line_amps"]:
            conds.append(dict(kind="Line", seed=k, amp=a, erp=0.0))

    pipelines = [(b, r, f, p) for b in FMAX for r in refs for f in ("pca", "jpca") for p in ("all", "tempo")]
    if st["pipelines"] == "finalists":
        keep = set(map(tuple, json.loads((OUT / "finalists.json").read_text())))
        pipelines = [q for q in pipelines if q in keep]
    print(f"  {len(conds)} conditions x {len(pipelines)} pipelines, {st['offset_draws']} offset + "
          f"{draws} Fourier draws each", flush=True)

    rows = []
    for band in FMAX:
        for ref, R in refs.items():
            todo = [q for q in pipelines if q[0] == band and q[1] == ref]
            if not todo:
                continue
            Rt = R.T.astype("float32")
            FX = S["data_four"][band] @ Rt
            topo_ref = {k: {c: R @ v for c, v in vec.items()} for k, vec in topo.items()}
            for ci, cond in enumerate(conds):
                rng = np.random.default_rng([52301, 99, ci])
                obs = S["subs"][band][cond["seed"]] @ Rt
                four = FX.copy()
                if cond["amp"]:
                    o, f = planted(S, band, topo_ref, (cond["kind"], cond["seed"]), cond["amp"], "ring")
                    obs, four = obs + o, four + f
                if cond["erp"]:
                    o, f = planted(S, band, topo_ref, ("ERP", 0), cond["erp"], "erp")
                    obs, four = obs + o, four + f
                obs = obs[None].astype("float32")
                off = offset_draws(obs, rng, st["offset_draws"])
                for (_, _, fit, pool) in todo:
                    groups = groups_tempo if pool == "tempo" else groups_all
                    res = {}
                    for name, batch in (("obs", obs), ("offset", off), ("fourier", four)):
                        parts = [evaluate(batch[i:i + 50], weights, half, groups, fit) for i in range(0, len(batch), 50)]
                        res[name] = {m: np.concatenate([p[m] for p in parts]) for m in MEASURES}
                    row = dict(band=band, ref=ref, fit=fit, pool=pool, **cond)
                    for m in MEASURES:
                        for dirn in (0, 1):
                            row[f"{m}_{dirn}"] = float(res["obs"][m][0, dirn])
                    for m in ("area", "winding", "rotation", "decoding", "radius"):
                        for nl in ("offset", "fourier"):
                            pv = p_value(res["obs"][m][0], res[nl][m])
                            row[f"p_{m}_{nl}_0"], row[f"p_{m}_{nl}_1"] = float(pv[0]), float(pv[1])
                    row["p_area_signflip_0"], row["p_area_signflip_1"] = (float(v) for v in res["obs"]["area_signflip_p"][0])
                    row["radius_floor_fourier"] = float(np.median(res["fourier"]["radius"]))
                    rows.append(row)
                if ci % 20 == 0:
                    print(f"  {band}/{ref}: condition {ci + 1}/{len(conds)} ({time.time() - t0:.0f} s)", flush=True)
            pd.DataFrame(rows).to_csv(out / f"conditions_{stage}.csv", index=False)
    table = pd.DataFrame(rows)
    table.to_csv(out / f"conditions_{stage}.csv", index=False)
    audit = dict(stage=stage, settings=st, conditions=len(conds), pipelines=len(pipelines), trials=len(trials),
                 cycles=int(weights.sum()), tempo_groups=p1["tempo_groups"], erp_uv=ERP_UV, head=geom,
                 fourier_fmax_hz=FMAX, minutes=(time.time() - t0) / 60, mne=mne.__version__)
    (out / f"audit_{stage}.json").write_text(json.dumps(audit, indent=2))
    print(f"Done in {(time.time() - t0) / 60:.1f} min", flush=True)
    return table


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=list(STAGES), default="screen")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    run(a.stage, OUT)
