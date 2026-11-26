"""Experiment 5B core for Phases 1 and 2: beat-phase binning, candidate pipelines, held-out loop measures, nulls.

Data layout used everywhere: per-trial beat-phase averages TA with shape (draws, trials, bins, channels).
Every pipeline step is linear up to the plane fit, so references, bands and planted signals combine by
addition, and the nulls can be built from per-trial averages.

Pipeline options (all applied identically to data, planted signals and surrogates):
  reference  stored (BioSemi CMS) | average | laplacian (spherical-spline CSD, MNE defaults)
  band       bb (0.5-30 Hz, as 5A) | lp (additionally low-passed at 8 Hz)
  fit        pca  : top-2 PCs of the training-half beat-phase average
             jpca : the rotational plane of the skew-symmetric dynamics matrix (fitted within the
                    top-6 PCs of the same average) whose rotation rate is closest to one cycle per
                    beat. Plain jPCA takes the fastest rotation, which on averaged noise is a
                    high-frequency noise plane.
  pool       all   : one fit on every stimulus together
             tempo : a separate fit per tempo group; statistics combined, weighted by held-out cycles

Held-out measures. Fit on one half of the trials, measured on the other (and the reverse):
  area      signed area of the held-out average loop in the fitted plane, sign set so the training
            loop winds positive: sum cross(y_b, y_b+1) / (bins sin(2 pi / bins)), so a circle of
            radius r scores r^2 and an oval with semi-axes a, b about ab (uV^2). This is the
            direction test. It is not scale-free on purpose: under either null a strong ring leaves
            a residual of roughly r / sqrt(trials) per half, which still forms a clean ellipse. A
            scale-free direction measure scores that residual like the real ring, so it can never
            beat its null.
  area_signflip_p  the direction test used for decisions. Statistic: S = sum_i w_i a_i, with
            a_i = cross(mean of the other held-out trials, trial i) (leave-one-out, symmetrised over
            the bin shift), an unbiased estimate of the locked loop's area. A beat-locked line, or
            any other non-rotating locked signal, gives E[S] = 0 exactly whatever its size or tilt,
            and so does unlocked rotation intrinsic to the EEG (independent across trials). Null:
            random sign flips of each trial's influence term psi_i = 2 [a_i - area(mean of the
            others)]. S is a U-statistic, so flipping the a_i themselves understates its variance
            2-4 fold; flipping psi_i is exact when a locked signal dominates and conservative for
            pure noise. The offset and
            Fourier nulls cannot serve here: they average a strong locked line away, understate
            the area's spread, and let a planted line pass as a ring (20-40% of runs in the screen).
  winding   signed net-turning consistency of the held-out average loop in the fitted plane, with
            the sign set so the training loop winds positive. +1 = a clean held-out rotation in the
            training direction; noise loops are symmetric about 0.
  rotation  area-weighted version: sum of cross(y_b, y_b+1) / sum |y_b||y_b+1|, divided by
            sin(2 pi / bins) so a uniformly traversed circle scores 1 (an oval with axis ratio r
            scores about 2r / (1 + r^2)). Jitter near the loop centre carries little weight.
  decoding  beat phase decoded from each held-out trial's average by nearest point on the training
            loop; mean cos(error), weighted by cycles. 1 = perfect, 0 = chance.
  radius    RMS radius of the held-out average loop in the plane (compared with the Fourier floor).
  axis_ratio  minor/major axis of that loop.
  winding, rotation and axis_ratio are descriptive only (scale-free; see area).
Nulls:
  offset    each trial's phase bins rotated by an independent random number of bins
  fourier   each trial's analysis block phase-randomized (same random phases on every channel)
Both nulls keep any rotation that is not locked to the beat (Fourier keeps the cross-spectrum, the
offset null keeps each trial's own loop), so intrinsic rotational structure in the EEG cannot pass
for a beat-locked ring.
"""
import numpy as np

BINS = 24
MEASURES = ("area", "area_signflip_p", "decoding", "radius", "winding", "rotation", "axis_ratio")
SIGNFLIPS = 2000


# --------------------------------------------------------------------------- timing and binning
def beat_coordinate(t, g):
    """Beat coordinate from music beats g (g[0] = first music beat = 0), extended linearly past both ends."""
    k = np.arange(len(g))
    c = np.interp(t, g, k)
    early, late = t < g[0], t > g[-1]
    c[early] = (t[early] - g[0]) / (g[1] - g[0])
    c[late] = k[-1] + (t[late] - g[-1]) / (g[-1] - g[-2])
    return c


class Stimulus:
    """Analysis block of one stimulus: cycles 1 .. len(g)-2 (every music beat after the first, up to the
    boundary beat), each split into BINS phase bins. TA = W @ block gives the per-trial average over cycles
    of the per-cycle bin means."""

    def __init__(self, sid, g, fs, margin_s, n, bins=BINS):
        self.sid, self.g, self.fs, self.bins = sid, np.asarray(g), fs, bins
        self.t = np.arange(n) / fs - margin_s
        self.u = beat_coordinate(self.t, self.g)
        self.cycles = len(g) - 2
        self.sel = np.flatnonzero((self.u >= 1) & (self.u < self.cycles + 1))
        u = self.u[self.sel]
        k = np.floor(u).astype(int)
        j = np.minimum(((u - k) * bins).astype(int), bins - 1)
        count = np.zeros((self.cycles + 1, bins))
        np.add.at(count, (k, j), 1)
        if (count[1:] == 0).any():
            raise ValueError(f"S{sid:02d}: empty phase bin")
        self.W = np.zeros((bins, len(self.sel)))
        self.W[j, np.arange(len(self.sel))] = 1.0 / (self.cycles * count[k, j])
        nb = len(self.sel)
        self.freqs = np.fft.rfftfreq(nb, 1 / fs)
        c = np.full(len(self.freqs), 2.0)
        c[0] = 1
        if nb % 2 == 0:
            c[-1] = 1
        # W @ irfft(X) == Re(Kf @ X): lets surrogates be binned without an inverse FFT
        self.Kf = (c / nb) * np.conj(np.fft.rfft(self.W, axis=1))

    def average(self, x):
        """Per-trial beat-phase average of window data x (samples x channels, or samples)."""
        return self.W @ x[self.sel]

    def fourier_averages(self, block, phases, fmax):
        """Beat-phase averages of phase-randomized copies of one block (samples x channels or samples).
        phases: (draws, n_freqs) random angles; the same angle is applied to every channel."""
        m = self.freqs <= fmax
        X = np.fft.rfft(block, axis=0)[m]
        E = np.exp(1j * phases[:, m])
        E[:, 0] = 1.0                                   # keep the DC term
        if len(self.sel) % 2 == 0 and m[-1]:
            E[:, -1] = np.sign(np.cos(phases[:, -1]))   # Nyquist stays real
        Kd = self.Kf[None, :, m] * E[:, None, :]       # (draws, bins, freqs)
        if X.ndim == 1:
            return np.real(Kd @ X)
        D = len(phases)
        return np.real(Kd.reshape(D * self.bins, -1) @ X).reshape(D, self.bins, -1)


# --------------------------------------------------------------------------- references
def reference_matrices(channels, fs=512.0):
    """x_ref = R @ x for each reference option. The Laplacian is rescaled to unit RMS gain on
    average-referenced white noise (units are arbitrary; only ratios are used)."""
    import mne
    C = len(channels)
    avg = np.eye(C) - 1.0 / C
    info = mne.create_info(list(channels), fs, "eeg")
    info.set_montage("biosemi64")
    raw = mne.io.RawArray(np.eye(C), info, verbose=False)
    G = mne.preprocessing.compute_current_source_density(raw, verbose=False).get_data()
    G = G @ avg
    G /= np.sqrt(np.sum(G ** 2) / C)
    return {"stored": np.eye(C), "average": avg, "laplacian": G}


# --------------------------------------------------------------------------- planes
def _winding(Y):
    """Signed net-turning consistency of closed loops Y (..., bins, 2) about the origin."""
    v = np.roll(Y, -1, axis=-2)
    d = np.arctan2(Y[..., 0] * v[..., 1] - Y[..., 1] * v[..., 0], np.sum(Y * v, axis=-1))
    return d.sum(-1) / np.maximum(np.abs(d).sum(-1), 1e-30)


def _area(Y):
    """Signed area of closed loops Y (..., bins, 2), scaled so a circle of radius r gives r^2."""
    v = np.roll(Y, -1, axis=-2)
    cross = Y[..., 0] * v[..., 1] - Y[..., 1] * v[..., 0]
    return cross.sum(-1) / (Y.shape[-2] * np.sin(2 * np.pi / Y.shape[-2]))


def _rotation(Y):
    """Area-weighted signed rotation of closed loops Y (..., bins, 2); 1 for a uniform circle."""
    v = np.roll(Y, -1, axis=-2)
    cross = Y[..., 0] * v[..., 1] - Y[..., 1] * v[..., 0]
    norm = np.linalg.norm(Y, axis=-1) * np.linalg.norm(v, axis=-1)
    return cross.sum(-1) / np.maximum(norm.sum(-1), 1e-30) / np.sin(2 * np.pi / Y.shape[-2])


def plane_pca(P):
    vt = np.linalg.svd(P, full_matrices=False)[2]
    return np.swapaxes(vt[:, :2], 1, 2).copy()


def plane_jpca(P, k=6):
    """jPCA (Churchland et al. 2012) on the beat-phase average: dZ/dphase = Z M with M skew-symmetric,
    fitted by least squares within the top-k PCs; returns the rotation plane whose rate is closest to
    one cycle per beat (central-difference rate sin(2 pi / bins) per bin)."""
    n, bins, _ = P.shape
    V = np.linalg.svd(P, full_matrices=False)[2][:, :k]          # (n, k, C)
    Z = P @ np.swapaxes(V, 1, 2)                                 # (n, bins, k)
    dZ = (np.roll(Z, -1, axis=1) - np.roll(Z, 1, axis=1)) / 2
    pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
    A = np.zeros((n, bins, k, len(pairs)))
    for p, (i, j) in enumerate(pairs):
        A[:, :, j, p] = Z[:, :, i]
        A[:, :, i, p] = -Z[:, :, j]
    A = A.reshape(n, bins * k, len(pairs))
    At = np.swapaxes(A, 1, 2)
    m = np.linalg.solve(At @ A + 1e-12 * np.eye(len(pairs)), At @ dZ.reshape(n, -1, 1))[..., 0]
    M = np.zeros((n, k, k))
    for p, (i, j) in enumerate(pairs):
        M[:, i, j], M[:, j, i] = m[:, p], -m[:, p]
    w, v = np.linalg.eig(M)
    target = np.sin(2 * np.pi / bins)
    top = np.argmin(np.where(w.imag > 0, np.abs(w.imag - target), np.inf), axis=1)
    vec = v[np.arange(n), :, top]                                # (n, k) complex
    plane = np.linalg.qr(np.stack([vec.real, vec.imag], axis=2))[0]
    return np.swapaxes(V, 1, 2) @ plane                          # (n, C, 2)


# --------------------------------------------------------------------------- evaluation
def evaluate(TA, weights, half, groups, fit, signflips=SIGNFLIPS):
    """Held-out loop measures for TA (draws, trials, bins, channels), already referenced and band-limited.
    Returns {measure: (draws, 2)}; column d = fit on trials with half == d, measured on the others."""
    TA = TA - TA.mean(axis=2, keepdims=True)
    n, _, bins, _ = TA.shape
    plane = plane_pca if fit == "pca" else plane_jpca
    errcos = np.cos(2 * np.pi * (np.arange(bins)[None, :] - np.arange(bins)[:, None]) / bins)
    scale = bins * np.sin(2 * np.pi / bins)
    out = {k: np.zeros((n, 2)) for k in MEASURES}
    for d in (0, 1):
        acc, total = {k: np.zeros(n) for k in MEASURES if k != "area_signflip_p"}, 0.0
        terms, infl, tw = [], [], []
        for gid in np.unique(groups):
            tr, te = (half == d) & (groups == gid), (half != d) & (groups == gid)
            wtr, wte = weights[tr] / weights[tr].sum(), weights[te] / weights[te].sum()
            P = np.tensordot(TA[:, tr], wtr.astype(TA.dtype), axes=([1], [0]))
            Q = plane(P)
            Ytr = P @ Q
            s = np.where(_winding(Ytr) < 0, -1.0, 1.0)
            Q[:, :, 1] *= s[:, None]
            Ytr[..., 1] *= s[:, None]
            Q = Q.astype(TA.dtype)
            tte = int(te.sum())
            Yte = (TA[:, te].reshape(n, tte * bins, -1) @ Q).reshape(n, tte, bins, 2)
            Ybar = np.tensordot(Yte, wte.astype(TA.dtype), axes=([1], [0]))
            sv = np.linalg.svd(Ybar, compute_uv=False)
            dist = np.sum((Yte[:, :, :, None, :] - Ytr[:, None, None, :, :]) ** 2, axis=-1)
            dec = errcos[np.arange(bins)[None, None, :], dist.argmin(-1)].mean(-1)
            vals = dict(area=_area(Ybar), winding=_winding(Ybar), rotation=_rotation(Ybar), decoding=dec @ wte,
                        radius=np.sqrt(np.mean(np.sum(Ybar ** 2, -1), -1)), axis_ratio=sv[:, 1] / sv[:, 0])
            w = weights[te].sum()
            for k in acc:
                acc[k] += w * vals[k]
            total += w
            # leave-one-out per-trial area terms (same plane and orientation as above)
            wl = wte.astype(TA.dtype)[None, :, None, None]
            loo = (Ybar[:, None] - wl * Yte) / (1 - wl)
            nxt_y, nxt_l = np.roll(Yte, -1, axis=2), np.roll(loo, -1, axis=2)
            cross = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
            a_i = 0.5 * (cross(loo, nxt_y) + cross(Yte, nxt_l)).sum(-1) / scale
            terms.append(a_i)
            infl.append(2 * (a_i - cross(loo, nxt_l).sum(-1) / scale))     # 2 [a_i - area(loo mean)]
            tw.append(weights[te])
        for k in acc:
            out[k][:, d] = acc[k] / total
        a, psi, wts = np.concatenate(terms, axis=1), np.concatenate(infl, axis=1), np.concatenate(tw)
        wts = wts / wts.sum()
        flips = np.random.default_rng([52301, 5, d]).choice([-1.0, 1.0], size=(signflips, len(wts)))
        stat, null = a @ wts, psi @ (flips * wts).T
        out["area_signflip_p"][:, d] = (1 + np.sum(null >= stat[:, None], axis=1)) / (1 + signflips)
    return out


def offset_draws(TA, rng, draws):
    """Each trial's phase bins rotated by an independent random number of bins."""
    _, T, bins, _ = TA.shape
    r = rng.integers(bins, size=(draws, T))
    idx = (np.arange(bins)[None, None, :] - r[:, :, None]) % bins
    return TA[0][np.arange(T)[None, :, None], idx]


def p_value(obs, null):
    """One-sided p (obs larger than null), per column; obs (2,), null (draws, 2)."""
    return (1 + np.sum(null >= obs[None, :], axis=0)) / (1 + len(null))


def apply_rule(obs, nulls, rule):
    """Decision rule (see PHASE1.md). obs: {measure: (2,)}, nulls: {name: {measure: (draws, 2)}}.
    Returns (passes, p-value table)."""
    p = {(m, k): p_value(obs[m], nulls[k][m]) for m in rule["measures"] for k in rule["nulls"]}
    passes = all(np.all(v <= rule["alpha"]) for v in p.values())
    return passes, p
