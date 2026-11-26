"""EXPLORATORY (after Phase 2): pooled vs tempo-group fits against their own nulls, per-group decoding, and a
fixed-latency (ERP) vs fixed-phase check. Not pre-registered; does not change the Phase 2 outcome.

Same pipeline and code as Phase 2 (phase1_core.evaluate, lp band, surface Laplacian, PCA plane, fixed
trial split, both directions). For one participant it evaluates, on the real data and on 1,000 trial-offset
and 1,000 Fourier null draws:
  pooled  one plane for all stimuli (the frozen Phase 2 fit)
  tempo   one plane per tempo group, statistics weighted by held-out cycles (Phase 2's descriptive fit)
  <group> each tempo group alone
and reports one-sided decoding p-values and z-scores against each fit's own nulls, plus the area
sign-flip p (10,000 flips).

ERP check. A response at a fixed latency tau (ms) after each beat sits at beat phase -tau / IOI, so the
phase of the beat-rate fundamental falls linearly with beat rate f0: phase = phi0 - 2 pi tau f0. A response
locked to beat phase has the same phase at every tempo (tau = 0). Per stimulus, the fundamental of the
beat-phase average (Laplacian, all channels) is projected on the common complex scalp pattern (first
singular vector across stimuli); tau is fitted by circular regression of its phase on f0.
  R(tau)      weighted resultant length of the phases after removing 2 pi tau f0 (1 = perfect fit)
  p_tempo     does phase depend on tempo? R(tau_hat) - R(0) against 2,000 shuffles of f0 across SONGS
              (lyrics and no-lyrics versions keep one shared f0). The first version shuffled f0 across
              stimuli, which credits any song-specific phase to tempo; it is kept as
              p_tempo_stimulus_shuffle. tau_at_edge flags a best fit at the end of the -300..600 ms grid.
  p_locked    is there a consistent fundamental at all? max R against 200 trial-offset draws
  tau CI      500 bootstrap resamples of trials within stimulus
Waveforms: each tempo group's beat-phase average on the top PC of the four group averages, against beat
phase and against milliseconds after the beat. A fixed-latency ERP lines up in ms; a phase-locked
response lines up in phase.

  ..\\.venv\\Scripts\\python.exe explore_tempo.py --subject P01
"""
import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from phase1_core import BINS, Stimulus, evaluate, offset_draws, p_value, reference_matrices
from stimuli import HERE, load_config

OUT = HERE / "exploratory"
DRAWS, FLIPS, FMAX = 1000, 10000, 12.0
TAU = np.arange(-0.300, 0.6005, 0.001)
SURFACE, INK, INK2, GRIDC = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
GROUP_C = ["#2a78d6", "#1f9e74", "#eb6834", "#8e5bd0"]


def load(subj, shift_ms=None, cond=1, skip_beats=0, drop=()):
    cfg = load_config()
    if subj == "P01" and cond == 1:
        d = np.load(HERE / "phase1" / "perception_states.npz")
        stim_ids = cfg["phase1"]["stimuli"]
    else:
        d = np.load(OUT / "states" / f"{subj}{'_c2' if cond == 2 else ''}.npz")
        stim_ids = [int(s) for s in d["stimuli"]]
    stim_ids = [s for s in stim_ids if s not in drop]
    channels, fs, margin = [str(c) for c in d["channels"]], float(d["fs_hz"]), float(d["margin_s"])
    groups = cfg["phase1"]["tempo_groups"]
    stims, rows, blocks = [], [], []
    for j, sid in enumerate(stim_ids):
        g = d[f"S{sid:02d}_grid_s"][skip_beats:] + (shift_ms or {}).get(sid, 0.0) / 1000
        x_all = d[f"S{sid:02d}_lp"]
        st = Stimulus(sid, g, fs, margin, x_all.shape[1])
        st.f0 = 1.0 / np.median(np.diff(g[1:]))
        stims.append(st)
        for pos, tr in enumerate(d[f"S{sid:02d}_trials"]):
            rows.append(dict(stimulus=sid, trial=int(tr), cycles=st.cycles, half=(pos + j) % 2,
                             group=next(k for k, v in enumerate(groups.values()) if sid in v), stim_index=j))
            blocks.append(x_all[pos].astype(float)[st.sel])
    return channels, fs, stims, pd.DataFrame(rows), blocks, list(groups)


def fits(trials, group_names):
    """name -> (trial mask, grouping vector) for every fit evaluated."""
    T = len(trials)
    tempo = trials.group.to_numpy()
    out = {"pooled": (np.ones(T, bool), np.zeros(T, int)), "tempo": (np.ones(T, bool), tempo)}
    for k, name in enumerate(group_names):
        m = tempo == k
        if m.any() and len(np.unique(trials.half[m])) == 2:
            out[name] = (m, np.zeros(T, int))
    return out


def evaluate_all(X, w, half, F, signflips):
    return {name: evaluate(X[:, m], w[m], half[m], g[m], "pca", signflips=signflips) for name, (m, g) in F.items()}


# --------------------------------------------------------------------------- ERP latency check
def fundamentals(TA):
    """Beat-rate Fourier coefficient of each trial's beat-phase average: (..., trials, channels) complex."""
    e = np.exp(-2j * np.pi * (np.arange(BINS) + 0.5) / BINS)
    return np.tensordot(TA - TA.mean(axis=-2, keepdims=True), e, axes=([-2], [0])) / BINS * 2


def latency_fit(C, trials, stims):
    """C: (trials, channels) complex fundamentals. Returns tau_hat, R(tau) curve, per-stimulus z and f0."""
    sidx = trials.stim_index.to_numpy()
    S = np.unique(sidx)
    cs = np.stack([C[sidx == s].mean(0) for s in S])
    cyc = np.array([stims[s].cycles * np.sum(sidx == s) for s in S], float)
    vh = np.linalg.svd(cs * np.sqrt(cyc)[:, None], full_matrices=False)[2][0]
    z = cs @ vh.conj()
    f0 = np.array([stims[s].f0 for s in S])
    a = np.abs(z)
    u = z / np.maximum(a, 1e-30)
    R = np.abs((a * u) @ np.exp(2j * np.pi * np.outer(f0, TAU))) / a.sum()
    return TAU[np.argmax(R)], R, z, f0, vh


SONG = {1: 1, 11: 1, 2: 2, 12: 2, 3: 3, 13: 3, 4: 4, 14: 4, 21: 21, 22: 22, 23: 23, 24: 24}


def latency_analysis(TA, trials, stims, rng):
    C = fundamentals(TA)
    tau, R, z, f0, vh = latency_fit(C, trials, stims)
    i0 = np.argmin(np.abs(TAU))
    a, u = np.abs(z), z / np.abs(z)
    Rf = lambda f: np.abs((a * u) @ np.exp(2j * np.pi * np.outer(f, TAU))) / a.sum()
    gain = R.max() - R[i0]
    # Old test (kept for transparency): f0 shuffled across all stimuli. Anti-conservative, because the
    # lyrics / no-lyrics versions of a song share tempo AND any song-specific response phase.
    perm_stim = []
    for _ in range(2000):
        Rp = Rf(rng.permutation(f0))
        perm_stim.append(Rp.max() - Rp[i0])
    # Song-level test: each song gets one f0 (mean of its versions); f0 is shuffled across songs.
    sids = np.array([stims[s].sid for s in np.unique(trials.stim_index)])
    songs = np.array([SONG[s] for s in sids])
    us, inv = np.unique(songs, return_inverse=True)
    fsong = np.array([f0[songs == s].mean() for s in us])
    Rs = Rf(fsong[inv])
    gain_song = Rs.max() - Rs[i0]
    perm = []
    for _ in range(2000):
        Rp = Rf(rng.permutation(fsong)[inv])
        perm.append(Rp.max() - Rp[i0])
    locked = []
    for X in offset_draws(TA[None], rng, 200):
        locked.append(latency_fit(fundamentals(X), trials, stims)[1].max())
    sidx = trials.stim_index.to_numpy()
    boots = []
    for _ in range(500):
        idx = np.concatenate([rng.choice(np.flatnonzero(sidx == s), np.sum(sidx == s)) for s in np.unique(sidx)])
        boots.append(latency_fit(C[idx], trials.iloc[idx].reset_index(drop=True), stims)[0])
    return dict(tau_ms=1000 * float(tau), tau_ci_ms=[1000 * float(v) for v in np.quantile(boots, [.025, .975])],
                R_at_tau=float(R.max()), R_at_zero=float(R[i0]),
                p_tempo=float((1 + np.sum(np.array(perm) >= gain_song)) / 2001),
                p_tempo_stimulus_shuffle=float((1 + np.sum(np.array(perm_stim) >= gain)) / 2001),
                songs=int(len(us)), tau_at_edge=bool(abs(tau - TAU[0]) < 1e-9 or abs(tau - TAU[-1]) < 1e-9),
                p_locked=float((1 + np.sum(np.array(locked) >= R.max())) / 201),
                per_stimulus=[dict(stimulus=stims[s].sid, f0_hz=float(f), phase_rad=float(np.angle(zz)),
                                   amplitude=float(abs(zz))) for s, f, zz in zip(np.unique(sidx), f0, z)]), R


# --------------------------------------------------------------------------- main
V1_AUDIO_SHIFT_MS = {1: 17.5, 2: 34.1, 22: -121.9}   # measured on the fixed v1 WAVs (commit 69eaf40) vs v2
V1_AUDIO_DROP = (11, 12)                            # v1 S11/S12 play 2-3% slower: v2 hand grids do not fit


def run(subj, v1cue=False, cond=1, skip_beats=0, v1audio=False):
    t0 = time.time()
    shift = None
    if v1cue:
        from explore_cohort import cue_offsets_ms
        shift = {k: v for k, v in cue_offsets_ms()[0].items() if abs(v) > 0}
        print("grid shifts (ms):", {k: round(v) for k, v in shift.items()}, flush=True)
    drop = ()
    if v1audio:
        shift, drop = dict(V1_AUDIO_SHIFT_MS), V1_AUDIO_DROP
        print("v1 audio fix: shifts (ms)", shift, "dropped", drop, flush=True)
    channels, fs, stims, trials, blocks, group_names = load(subj, shift, cond, skip_beats, drop)
    R = reference_matrices(channels, fs)["laplacian"].T.astype("float32")
    w, half = trials.cycles.to_numpy(float), trials.half.to_numpy()
    TA = np.stack([stims[r.stim_index].W @ blocks[i] for i, r in trials.iterrows()]).astype("float32") @ R
    F = fits(trials, group_names)
    print(f"{subj}: {len(trials)} trials, {int(w.sum())} cycles, {len(channels)} channels; fits {list(F)}", flush=True)

    obs = evaluate_all(TA[None], w, half, F, FLIPS)
    rng = np.random.default_rng([52301, 9, int(subj[1:])])
    nulls = {"offset": [], "fourier": []}
    for start in range(0, DRAWS, 100):
        nulls["offset"].append(evaluate_all(offset_draws(TA[None], rng, 100), w, half, F, 10))
        Fx = np.zeros((100, len(trials), BINS, len(channels)), "float32")
        for i, r in trials.iterrows():
            st = stims[r.stim_index]
            Fx[:, i] = st.fourier_averages(blocks[i], rng.uniform(0, 2 * np.pi, (100, len(st.freqs))), FMAX)
        nulls["fourier"].append(evaluate_all(Fx @ R, w, half, F, 10))
        print(f"  null draws {start + 100}/{DRAWS} ({time.time() - t0:.0f} s)", flush=True)
    nd = {nl: {f: {m: np.concatenate([b[f][m] for b in v]) for m in ("decoding", "radius")} for f in F}
          for nl, v in nulls.items()}

    res = dict(subject=subj, exploratory=True, trials=len(trials), cycles=int(w.sum()), channels=len(channels),
               stimuli=[int(s.sid) for s in stims], fits={})
    for f in F:
        o = obs[f]
        r = dict(trials=int(F[f][0].sum()), decoding=[float(v) for v in o["decoding"][0]],
                 area=[float(v) for v in o["area"][0]], area_signflip_p=[float(v) for v in o["area_signflip_p"][0]],
                 radius_over_fourier_floor=[float(v) for v in o["radius"][0] / np.median(nd["fourier"][f]["radius"], 0)])
        for nl in ("offset", "fourier"):
            null = nd[nl][f]["decoding"]
            r[f"decoding_p_{nl}"] = [float(v) for v in p_value(o["decoding"][0], null)]
            r[f"decoding_z_{nl}"] = [float(v) for v in (o["decoding"][0] - null.mean(0)) / null.std(0)]
            r[f"decoding_null95_{nl}"] = [float(v) for v in np.quantile(null, .95, axis=0)]
        dec_ok = all(max(r[f"decoding_p_{nl}"]) <= 0.05 for nl in ("offset", "fourier"))
        r["rule_outcome"] = ("ring present" if dec_ok and max(r["area_signflip_p"]) <= 0.05 else
                             "beat-locked structure, no ring" if dec_ok else "nothing beat-locked detected")
        res["fits"][f] = r
        print(f"  {f:12s} dec {r['decoding'][0]:+.3f} {r['decoding'][1]:+.3f}  "
              f"p_off {r['decoding_p_offset'][0]:.3f} {r['decoding_p_offset'][1]:.3f}  "
              f"p_four {r['decoding_p_fourier'][0]:.3f} {r['decoding_p_fourier'][1]:.3f}  "
              f"area p {r['area_signflip_p'][0]:.3f} {r['area_signflip_p'][1]:.3f}  -> {r['rule_outcome']}", flush=True)

    lat, Rcurve = latency_analysis(TA, trials, stims, rng)
    res["latency"] = lat
    print(f"  latency: tau {lat['tau_ms']:.0f} ms (95% CI {lat['tau_ci_ms'][0]:.0f} to {lat['tau_ci_ms'][1]:.0f}), "
          f"R {lat['R_at_tau']:.2f} vs {lat['R_at_zero']:.2f} at 0; p_tempo {lat['p_tempo']:.3f}, "
          f"p_locked {lat['p_locked']:.3f}", flush=True)

    wave = group_waveforms(TA, trials, stims, group_names)
    res["minutes"] = (time.time() - t0) / 60
    od = OUT / (subj + ("_c2" if cond == 2 else "") + ("_v1cuefix" if v1cue else "") + ("_v1audio" if v1audio else "") + (f"_skip{skip_beats}" if skip_beats else ""))
    res.update(condition=cond, skip_beats=skip_beats, dropped_stimuli=list(drop))
    res["grid_shift_ms"] = shift
    od.mkdir(parents=True, exist_ok=True)
    (od / "tempo.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    np.savez_compressed(od / "tempo_nulls.npz", **{f"{nl}_{f}_decoding": nd[nl][f]["decoding"] for nl in nd for f in F})
    figure(res, nd, Rcurve, wave, group_names, od / "tempo.png")
    return res


def group_waveforms(TA, trials, stims, group_names):
    tempo, w = trials.group.to_numpy(), trials.cycles.to_numpy(float)
    avgs, iois, names = [], [], []
    for k, name in enumerate(group_names):
        m = tempo == k
        if not m.any():
            continue
        A = np.tensordot(w[m] / w[m].sum(), TA[m], axes=(0, 0))
        avgs.append(A - A.mean(0))
        ioi = [1 / stims[s].f0 for s in trials.stim_index[m]]
        iois.append(float(np.average(ioi, weights=w[m])))
        names.append(name)
    stack = np.concatenate(avgs)
    pc = np.linalg.svd(stack, full_matrices=False)[2][0]
    ys = [a @ pc for a in avgs]
    if np.abs(np.min(np.concatenate(ys))) > np.max(np.concatenate(ys)):
        ys = [-y for y in ys]
    return dict(names=names, ioi=iois, y=ys)


def figure(res, nd, Rcurve, wave, group_names, path):
    plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRIDC,
                         "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False})
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.8), gridspec_kw=dict(width_ratios=[1.4, 1, 1, 1]))
    fnames = list(res["fits"])
    x = np.arange(len(fnames))
    for d, (off, c) in enumerate(((-0.15, "#2a78d6"), (0.15, "#eb6834"))):
        obs = [res["fits"][f]["decoding"][d] for f in fnames]
        n95 = [max(res["fits"][f]["decoding_null95_offset"][d], res["fits"][f]["decoding_null95_fourier"][d]) for f in fnames]
        ax[0].bar(x + off, obs, 0.3, color=c, alpha=0.8, label=f"direction {d}")
        ax[0].scatter(x + off, n95, marker="_", s=200, color=INK, zorder=3, label="null 95th (higher of two)" if d == 0 else None)
    ax[0].axhline(0, color=GRIDC, lw=1)
    ax[0].set_xticks(x, [f.replace(" bpm", "\nbpm") for f in fnames], fontsize=7.5)
    ax[0].set_ylabel("held-out decoding, mean cos(error)")
    ax[0].set_title("Decoding by fit, against each fit's own nulls", loc="left", fontweight="bold")
    ax[0].legend(fontsize=7, loc="upper left")

    lat = res["latency"]
    f0 = np.array([s["f0_hz"] for s in lat["per_stimulus"]])
    ph = np.array([s["phase_rad"] for s in lat["per_stimulus"]])
    amp = np.array([s["amplitude"] for s in lat["per_stimulus"]])
    tau = lat["tau_ms"] / 1000
    resid = np.angle(np.sum(amp * np.exp(1j * (ph + 2 * np.pi * tau * f0))))
    ff = np.linspace(f0.min() - .1, f0.max() + .1, 50)
    for k in (-1, 0, 1):
        ax[1].scatter(f0, ph + 2 * np.pi * k, s=12 + 60 * amp / amp.max(), color=INK, alpha=0.7 if k == 0 else 0.15)
        ax[1].plot(ff, resid - 2 * np.pi * tau * ff + 2 * np.pi * k, color="#eb6834", lw=1.5, alpha=1 if k == 0 else 0.3)
    ax[1].set_ylim(-np.pi * 1.5, np.pi * 1.5)
    ax[1].set_xlabel("beat rate f0 (Hz)")
    ax[1].set_ylabel("phase of beat-rate fundamental (rad)")
    ax[1].set_title(f"Phase vs tempo: tau = {lat['tau_ms']:.0f} ms\n"
                    f"[{lat['tau_ci_ms'][0]:.0f}, {lat['tau_ci_ms'][1]:.0f}], p_tempo {lat['p_tempo']:.3f}, "
                    f"p_locked {lat['p_locked']:.3f}", loc="left", fontweight="bold")

    for name, ioi, y in zip(wave["names"], wave["ioi"], wave["y"]):
        c = GROUP_C[group_names.index(name)]
        ph_ = (np.arange(BINS) + 0.5) / BINS
        ax[2].plot(np.r_[ph_, ph_ + 1], np.r_[y, y], color=c, lw=1.6, label=name)
        ax[3].plot(1000 * ioi * np.r_[ph_, ph_ + 1], np.r_[y, y], color=c, lw=1.6, label=name)
    ax[2].set_xlabel("beat phase (cycles, shown twice)")
    ax[3].set_xlabel("time after beat (ms, two cycles)")
    ax[3].set_xlim(0, 700)
    for a_ in ax[2:]:
        a_.axhline(0, color=GRIDC, lw=1)
        a_.set_ylabel("top PC of group averages")
    ax[2].set_title("Group averages vs beat phase", loc="left", fontweight="bold")
    ax[3].set_title("Group averages vs ms after the beat", loc="left", fontweight="bold")
    ax[2].legend(fontsize=7)
    fig.suptitle(f"EXPLORATORY · {res['subject']}{' · IMAGERY (cond 2)' if res.get('condition') == 2 else ''}{(' (v1 audio fix, S11/S12 dropped)' if res.get('dropped_stimuli') else ' (v1 cue fix)') if res.get('grid_shift_ms') else ''}{f" skip {res['skip_beats']} beats" if res.get('skip_beats') else ''} · {res['trials']} trials, {res['cycles']} cycles · "
                 f"pooled: {res['fits']['pooled']['rule_outcome']}", x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subject", required=True)
    ap.add_argument("--v1-cue-fix", action="store_true",
                    help="shift S01/S02/S11/S12/S22 grids by (v1 - v2) metadata cue length: the v1 participants heard "
                         "the v1 cues (explore_cohort.py). Output to exploratory/<P>_v1cuefix/")
    ap.add_argument("--v1-audio-fix", action="store_true",
                    help="v1 participants: shift S01/S02/S22 by the lags measured on the fixed v1 audio and drop S11/S12")
    ap.add_argument("--cond", type=int, default=1, choices=[1, 2], help="2 = cued imagination (states/<P>_c2.npz)")
    ap.add_argument("--skip-beats", type=int, default=0, help="drop the first k music beats from the grid")
    a = ap.parse_args()
    run(a.subject, a.v1_cue_fix, a.cond, a.skip_beats, a.v1_audio_fix)
