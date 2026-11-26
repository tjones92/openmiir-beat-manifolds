"""Experiment 5B Phase 2: run the frozen pipeline and decision rule ONCE on P01's pooled perception data.

Guards
  * phase1/decision_rule.json must have a status starting with FROZEN.
  * Every file hashed in decision_rule.json["files"] (data, beat grids, code) must match. Any change to
    the data, the grids or the analysis code after the freeze stops the real run.
  * The real run refuses to start if phase2/result.json already exists.

Pipeline (frozen at the Phase 1 checkpoint): 8 Hz low-passed band, surface Laplacian, PCA on the
training-half beat-phase average, all stimuli pooled, fixed trial split, both directions.

Dry runs exercise the identical code path without touching the real loop. The input is the Phase 1
substrate (each trial's block time-reversed with p = 1/2 and circularly shifted), optionally plus a
planted ring. Outputs go to phase2/dryrun_<tag>/.

  ..\\.venv\\Scripts\\python.exe phase2_run.py --dry-run --seed 0
  ..\\.venv\\Scripts\\python.exe phase2_run.py --dry-run --seed 0 --plant Separated --plant-uv 2
  ..\\.venv\\Scripts\\python.exe phase2_run.py --real
"""
import argparse
import hashlib
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from phase1_core import (BINS, Stimulus, _area, _winding, evaluate, offset_draws, p_value, plane_pca,
                         reference_matrices)
from stimuli import HERE, load_config

P1, OUT = HERE / "phase1", HERE / "phase2"
SURFACE, INK, INK2, MUTED, GRIDC = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8985", "#e4e3df"
TRAIN_C, TEST_C = "#8a8985", "#2a78d6"


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_rule(real):
    rule = json.loads((P1 / "decision_rule.json").read_text(encoding="utf-8"))
    if not str(rule["status"]).startswith("FROZEN"):
        raise SystemExit("decision_rule.json is not FROZEN; Phase 2 will not run.")
    bad = [f for f, h in rule.get("files", {}).items() if sha256(HERE / f) != h]
    if bad:
        msg = "Files changed since the freeze: " + ", ".join(bad)
        if real:
            raise SystemExit(msg)
        print("WARNING (dry run only):", msg)
    if real and not rule.get("files"):
        raise SystemExit("decision_rule.json has no file hashes; refusing the real run.")
    return rule


# --------------------------------------------------------------------------- inputs
def trials_and_blocks(rule, mode, seed, plant, plant_uv):
    """Per-trial analysis blocks (lp band, stored reference) for the real data or a dry-run substrate."""
    cfg = load_config()
    stim_ids = rule["data"]["stimuli"]
    if stim_ids != cfg["phase1"]["stimuli"]:
        raise SystemExit("Stimulus list differs between decision_rule.json and config.json")
    d = np.load(P1 / "perception_states.npz")
    channels, fs, margin = [str(c) for c in d["channels"]], float(d["fs_hz"]), float(d["margin_s"])
    groups = cfg["phase1"]["tempo_groups"]
    stims, rows, blocks = [], [], []
    planted = None
    if plant:
        planted = planted_courses(cfg, channels, fs, plant, seed)
    for j, sid in enumerate(stim_ids):
        g = d[f"S{sid:02d}_grid_s"]
        x_all = d[f"S{sid:02d}_lp"]
        st = Stimulus(sid, g, fs, margin, x_all.shape[1])
        stims.append(st)
        for pos, tr in enumerate(d[f"S{sid:02d}_trials"]):
            i = len(rows)
            rows.append(dict(stimulus=sid, trial=int(tr), cycles=st.cycles, half=(pos + j) % 2,
                             group=next(k for k, v in enumerate(groups.values()) if sid in v), stim_index=j))
            blk = x_all[pos].astype(float)[st.sel]
            if mode == "dry":
                r = np.random.default_rng([52301, 7, seed, i])          # same shuffle as Phase 1 seed
                rev, shift = r.random() < 0.5, int(r.integers(len(st.sel)))
                blk = np.roll(blk[::-1] if rev else blk, shift, axis=0)
                if planted is not None:
                    blk = blk + planted.block(st, "lp")
            blocks.append(blk.astype("float32"))
    trials = pd.DataFrame(rows)
    if planted is not None:
        planted.normalise(stims, trials, plant_uv, blocks)
    return channels, fs, stims, trials, blocks


class planted_courses:
    """A Phase 1 planted ring (Separated or Medial layout `seed`), for dry runs only."""

    def __init__(self, cfg, channels, fs, kind, seed):
        import mne
        from phase1_sensitivity import clean_course, courses, gains, head_model, ica_projection, layout
        from stimuli import resolve
        info2, sphere, r0, radius, elec = head_model(channels, fs)
        ica = mne.preprocessing.read_ica(resolve(cfg, cfg["ica"]), verbose=False)
        P = ica_projection(ica, channels, fs, cfg["ica_exclude"])
        rr, nn, theta, phi0 = layout(kind, seed, r0, radius, elec)
        G = gains(info2, sphere, rr, nn)
        self.alpha, self.beta = P @ (G @ np.cos(phi0 - theta)), -P @ (G @ np.sin(phi0 - theta))
        self.cfg, self.fs, self.cache = cfg, fs, {}
        self._courses, self._clean = courses, clean_course
        self.scale = 1.0

    def _get(self, st):
        if st.sid not in self.cache:
            cs = self._courses(st, st.g, self.fs)
            pad = round(self.cfg["padding_s"] * self.fs)
            self.cache[st.sid] = {k: self._clean(cs[k], self.fs, self.cfg, pad) for k in ("c", "s")}
        return self.cache[st.sid]

    def block(self, st, band):
        c = self._get(st)
        return np.outer(c["c"][band][st.sel], self.alpha) + np.outer(c["s"][band][st.sel], self.beta)

    def normalise(self, stims, trials, uv, blocks):
        """Rescale the added ring to `uv` electrode-space RMS (average reference, 0.5-30 Hz), as in Phase 1."""
        C = len(self.alpha)
        avg = np.eye(C) - 1.0 / C
        e, n = 0.0, 0
        for i, row in trials.iterrows():
            st = stims[row.stim_index]
            b = self.block(st, "bb") @ avg.T
            e += float(np.sum(b ** 2))
            n += len(b)
        k = uv / np.sqrt(e / n)
        for i, row in trials.iterrows():
            st = stims[row.stim_index]
            blocks[i] = (blocks[i] + (k - 1) * self.block(st, "lp")).astype("float32")


# --------------------------------------------------------------------------- analysis
def heldout_loops(TA, w, half):
    """Training and held-out average loops in the fitted plane, oriented as in phase1_core.evaluate."""
    TA = TA - TA.mean(axis=1, keepdims=True)
    out = []
    for d in (0, 1):
        tr, te = half == d, half != d
        P = np.tensordot(TA[tr], w[tr] / w[tr].sum(), axes=([0], [0]))[None]
        Q = plane_pca(P)
        Ytr = (P @ Q)[0]
        if _winding(Ytr) < 0:
            Q[:, :, 1] *= -1
            Ytr[:, 1] *= -1
        Yte = np.tensordot(TA[te] @ Q[0], w[te] / w[te].sum(), axes=([0], [0]))
        out.append((Ytr, Yte))
    return out


def run(rule, mode, seed, plant, plant_uv, out):
    t0 = time.time()
    tests = rule["phase2_draws"]
    channels, fs, stims, trials, blocks = trials_and_blocks(rule, mode, seed, plant, plant_uv)
    R = reference_matrices(channels, fs)["laplacian"].T.astype("float32")
    w, half = trials.cycles.to_numpy(float), trials.half.to_numpy()
    pooled, tempo = np.zeros(len(trials), int), trials.group.to_numpy()
    TA = np.stack([stims[r.stim_index].W @ blocks[i] for i, r in trials.iterrows()]).astype("float32") @ R
    print(f"{len(trials)} trials, {int(w.sum())} cycles; inputs ready ({time.time() - t0:.0f} s)", flush=True)

    obs = evaluate(TA[None], w, half, pooled, "pca", signflips=tests["area_signflips"])
    rng = np.random.default_rng([52301, 2, 0 if mode == "real" else 1, seed])
    nulls = {"offset": [], "fourier": []}
    for start in range(0, tests["offset"], 100):
        n = min(100, tests["offset"] - start)
        nulls["offset"].append(evaluate(offset_draws(TA[None], rng, n), w, half, pooled, "pca", signflips=10))
    for start in range(0, tests["fourier"], 100):
        n = min(100, tests["fourier"] - start)
        F = np.zeros((n, len(trials), BINS, len(channels)), "float32")
        for i, r in trials.iterrows():
            st = stims[r.stim_index]
            F[:, i] = st.fourier_averages(blocks[i].astype(float), rng.uniform(0, 2 * np.pi, (n, len(st.freqs))),
                                          rule["fourier_fmax_hz"])
        nulls["fourier"].append(evaluate(F @ R, w, half, pooled, "pca", signflips=10))
        print(f"  Fourier draws {start + n}/{tests['fourier']} ({time.time() - t0:.0f} s)", flush=True)
    nulls = {k: {m: np.concatenate([p[m] for p in v]) for m in obs} for k, v in nulls.items()}

    p = {"area_signflip": obs["area_signflip_p"][0]}
    for nl in ("offset", "fourier"):
        p[f"decoding_{nl}"] = p_value(obs["decoding"][0], nulls[nl]["decoding"])
    a = rule["alpha"]
    decoding_ok = all(np.all(p[f"decoding_{nl}"] <= a) for nl in ("offset", "fourier"))
    area_ok = bool(np.all(p["area_signflip"] <= a))
    outcome = ("ring present" if decoding_ok and area_ok else
               "beat-locked structure, no ring" if decoding_ok else "nothing beat-locked detected")

    desc = evaluate(TA[None], w, half, tempo, "pca", signflips=tests["area_signflips"])
    floor = np.median(nulls["fourier"]["radius"], axis=0)
    result = dict(
        mode=mode, outcome=outcome, alpha=a, rule_status=rule["status"],
        dry_run=None if mode == "real" else dict(substrate_seed=seed, plant=plant, plant_uv=plant_uv),
        trials=len(trials), cycles=int(w.sum()),
        p_values={k: [float(v[0]), float(v[1])] for k, v in p.items()},
        decisive=dict(area=[float(v) for v in obs["area"][0]], decoding=[float(v) for v in obs["decoding"][0]]),
        null_decoding_95th=dict((nl, [float(v) for v in np.quantile(nulls[nl]["decoding"], .95, axis=0)])
                                for nl in ("offset", "fourier")),
        descriptive=dict(radius=[float(v) for v in obs["radius"][0]], radius_over_fourier_floor=[float(v) for v in obs["radius"][0] / floor],
                         axis_ratio=[float(v) for v in obs["axis_ratio"][0]], winding=[float(v) for v in obs["winding"][0]],
                         rotation=[float(v) for v in obs["rotation"][0]],
                         tempo_group_fits=dict(area=[float(v) for v in desc["area"][0]], area_signflip_p=[float(v) for v in desc["area_signflip_p"][0]],
                                               decoding=[float(v) for v in desc["decoding"][0]])),
        units="Laplacian units (arbitrary scale) for area and radius; decoding is mean cos(error)",
        minutes=(time.time() - t0) / 60)
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    np.savez_compressed(out / "nulls.npz", **{f"{k}_{m}": v for k, d_ in nulls.items() for m, v in d_.items()},
                        **{f"obs_{m}": v for m, v in obs.items()})
    figure(TA, w, half, obs, nulls, p, outcome, out / "phase2_result.png", mode, plant, plant_uv)
    print(json.dumps({k: result[k] for k in ("outcome", "p_values", "decisive")}, indent=1))
    return result


def figure(TA, w, half, obs, nulls, p, outcome, path, mode, plant, plant_uv):
    plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRIDC,
                         "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False})
    loops = heldout_loops(TA, w, half)
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), gridspec_kw=dict(width_ratios=[1, 1, 1.2, 1.2]))
    for d, (ax, (Ytr, Yte)) in enumerate(zip(axes[:2], loops)):
        for Y, c, lab in ((Ytr, TRAIN_C, "training half"), (Yte, TEST_C, "held-out half")):
            Z = np.vstack([Y, Y[:1]])
            ax.plot(Z[:, 0], Z[:, 1], color=c, lw=2, label=lab)
            ax.scatter(Y[0, 0], Y[0, 1], color=c, s=30, zorder=3, edgecolor=SURFACE)
        ax.set_aspect("equal", "datalim")
        ax.set_title(f"Fit on half {d}, test on half {1 - d}\narea p = {p['area_signflip'][d]:.3g}",
                     loc="left", fontsize=8.5, fontweight="bold")
        ax.set_xlabel("PC1 of training average")
        ax.set_ylabel("PC2")
        if d == 0:
            ax.legend(fontsize=7.5, loc="best")
    for ax, nl in zip(axes[2:], ("offset", "fourier")):
        for d, c in ((0, TEST_C), (1, "#eb6834")):
            ax.hist(nulls[nl]["decoding"][:, d], bins=40, color=c, alpha=0.45, label=f"null, direction {d}")
            ax.axvline(obs["decoding"][0, d], color=c, lw=2)
        ax.set_title(f"Decoding vs {nl} null\np = {p[f'decoding_{nl}'][0]:.3g}, {p[f'decoding_{nl}'][1]:.3g}",
                     loc="left", fontsize=8.5, fontweight="bold")
        ax.set_xlabel("Held-out decoding, mean cos(error)")
        ax.legend(fontsize=7, loc="upper left")
    tag = "REAL DATA" if mode == "real" else f"DRY RUN on substrate{f' + {plant} ring {plant_uv:g} µV' if plant else ''}"
    fig.suptitle(f"Phase 2 · {tag} · outcome: {outcome}", x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--real", action="store_true", help="the one real run on P01's data")
    g.add_argument("--dry-run", action="store_true", help="identical code path on a Phase 1 substrate")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plant", choices=["Separated", "Medial"])
    ap.add_argument("--plant-uv", type=float, default=2.0)
    a = ap.parse_args()
    rule = load_rule(a.real)
    if a.real:
        if (OUT / "result.json").exists():
            raise SystemExit("phase2/result.json exists: the real run has already been done.")
        run(rule, "real", 0, None, None, OUT)
    else:
        tag = f"seed{a.seed}" + (f"_{a.plant}{a.plant_uv:g}uV" if a.plant else "")
        run(rule, "dry", a.seed, a.plant, a.plant_uv, OUT / f"dryrun_{tag}")
