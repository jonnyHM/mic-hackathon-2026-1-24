"""Region I-V and dI/dV curves with uncertainty; gap ranges and defect contrast runs; per-pixel feature map."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

I_SCALE = 10.0   # pA, scale of the arcsinh transform used for the GP (linear below ~10 pA, log above)


def region_iv(cube, mask, shift_sd=None, n_mc=30, rng=0):
    """Mean current in `mask` per (sweep, bias) with standard error.

    SE combines (a) the spread of the 4 repeats (2 scans x trace/retrace) and (b) registration uncertainty,
    by re-evaluating the mean with the mask moved by random offsets drawn from shift_sd[sweep, bias] (px).
    """
    rs = np.random.default_rng(rng)
    K, V, Rn = cube.shape[:3]
    mean = np.full((K, V), np.nan); se = np.full((K, V), np.nan); se_reg = np.zeros((K, V))
    for k in range(K):
        for v in range(V):
            reps = np.array([np.nanmean(cube[k, v, r][mask]) for r in range(Rn)])
            reps = reps[np.isfinite(reps)]
            if not len(reps):
                continue
            mean[k, v] = reps.mean()
            se[k, v] = reps.std(ddof=1) / np.sqrt(len(reps)) if len(reps) > 1 else np.nan
            if shift_sd is not None and shift_sd[k, v] > 0.05:
                M = np.nanmean(cube[k, v], axis=0)
                vals = []
                for _ in range(n_mc):
                    dy, dx = rs.normal(0, shift_sd[k, v], 2)
                    mm = ndi.shift(mask.astype(float), (dy, dx), order=0) > 0.5
                    if mm.any():
                        vals.append(np.nanmean(M[mm]))
                se_reg[k, v] = np.std(vals)
    return mean, np.sqrt(np.nan_to_num(se) ** 2 + se_reg ** 2), se_reg


def gp_iv(vs, mean, se, n_grid=161, n_samp=400, rng=0, band_scale=1.0):
    """GP smoothing of one I-V curve in arcsinh(I / I_SCALE) units.

    Returns grid V, I (median, 2.5 %, 97.5 %) and dI/dV (median, 2.5 %, 97.5 %) from posterior samples.
    """
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern, ConstantKernel as C, WhiteKernel
    ok = np.isfinite(mean)
    y = np.arcsinh(mean[ok] / I_SCALE)
    # delta-method noise in transformed units
    dy = np.nan_to_num(se[ok] / np.sqrt(I_SCALE ** 2 + mean[ok] ** 2), nan=0.05)
    dy = np.maximum(dy, 0.01)   # floor: 1 % in the log regime, 0.1 pA near zero
    kern = C(1.0) * Matern(0.4, (0.15, 2.0), nu=2.5) + WhiteKernel(1e-3, (1e-6, 0.1))
    gp = GaussianProcessRegressor(kern, alpha=dy ** 2, normalize_y=True,
                                  n_restarts_optimizer=5, random_state=rng).fit(vs[ok][:, None], y)
    g = np.linspace(vs.min(), vs.max(), n_grid)
    S = gp.sample_y(g[:, None], n_samp, random_state=rng)          # (n_grid, n_samp)
    if band_scale != 1.0:   # conformal widening from held-out scans (scripts/calibrate_bands.py)
        mu = gp.predict(g[:, None])[:, None]
        S = mu + (S - mu) * band_scale
    I = I_SCALE * np.sinh(S)
    dIdV = np.gradient(I, g, axis=0)
    q = lambda a: np.percentile(a, [50, 2.5, 97.5], axis=1)
    return g, q(I), q(dIdV), gp


def gap_and_midgap(vs, bg_mean, bg_se, d_mean, d_se, offset, noise_k=3.0, min_run=2):
    """Background gap = biases where |I_bg - offset| is within noise; mid-gap = gap biases where
    the defect differs from background by more than noise_k standard errors (runs of >= min_run steps)."""
    floor = max(np.nanmedian(bg_se) * noise_k, 5.0)
    in_gap = np.abs(bg_mean - offset) < np.maximum(noise_k * bg_se, floor) + 0.05 * np.abs(offset) + 10.0
    diff = d_mean - bg_mean
    sig = np.abs(diff) > noise_k * np.sqrt(d_se ** 2 + bg_se ** 2)
    hit = in_gap & sig
    runs, start = [], None
    for i, h in enumerate(list(hit) + [False]):
        if h and start is None:
            start = i
        if not h and start is not None:
            if i - start >= min_run:
                runs.append((vs[start], vs[i - 1], float(np.sign(np.nanmean(diff[start:i])))))
            start = None
    return in_gap, sig, runs


def gap_from_dIdV(g, dIdV_med, thr=30.0):
    """Background transport gap: the contiguous bias range around 0 V where the background dI/dV (GP median)
    stays below thr (pA/V). Returns (V_low, V_high)."""
    i0 = int(np.argmin(np.abs(g)))
    lo = i0
    while lo > 0 and dIdV_med[lo - 1] < thr:
        lo -= 1
    hi = i0
    while hi < len(g) - 1 and dIdV_med[hi + 1] < thr:
        hi += 1
    return g[lo], g[hi]


def midgap_runs(vs, diff, diff_se, gap, k=3.0, min_run=2):
    """Bias runs inside the gap where |defect - background| > k standard errors."""
    hit = (vs >= gap[0]) & (vs <= gap[1]) & (np.abs(diff) > k * diff_se)
    runs, start = [], None
    for i, h in enumerate(list(hit) + [False]):
        if h and start is None:
            start = i
        if not h and start is not None:
            if i - start >= min_run:
                runs.append((float(vs[start]), float(vs[i - 1]), float(np.sign(np.nanmean(diff[start:i])))))
            start = None
    return runs, hit


def core_mask(A, region_mask, frac=0.5):
    """Core of a region: pixels whose anomaly score exceeds frac x the region maximum."""
    a = np.where(region_mask, A, 0)
    return region_mask & (a >= frac * a.max())


def pixel_features(C, vs, cond_win=(0.8, 2.0), gap_win=(-0.6, 0.3), neg_win=(-2.0, -1.7)):
    """Three physical axes per pixel (mean robust z over both sweeps):
    conduction-band contrast, in-gap contrast, valence-side (-2 V) contrast."""
    def win(a, b):
        m = (vs >= a - 1e-9) & (vs <= b + 1e-9)
        return C[:, m].mean(axis=(0, 1))
    return np.stack([win(*cond_win), win(*gap_win), win(*neg_win)], axis=-1)


def gap_from_current(vs, bg_down, bg_up, offset, thr=25.0):
    """Background gap: biases where the background current stays within thr pA of its 0 V value in both sweeps
    (contiguous run around 0 V)."""
    ok = (np.abs(bg_down - offset) < thr) & (np.abs(bg_up - offset) < thr)
    i0 = int(np.argmin(np.abs(vs)))
    lo = hi = i0
    while lo > 0 and ok[lo - 1]:
        lo -= 1
    while hi < len(vs) - 1 and ok[hi + 1]:
        hi += 1
    return float(vs[lo]), float(vs[hi])


def contrast_fingerprint(C, labels, valid, q=95.0, bg_q=99.9):
    """Per region, sweep and bias: +1 if the region's q-th percentile of contrast z exceeds the background's
    bg_q-th percentile (bright), -1 if its (100-q)-th percentile is below the background's (100-bg_q)-th (dark), else 0.
    Comparing a region percentile with a stricter background percentile keeps the false-flag rate low
    without picking single pixels."""
    K, V = C.shape[:2]
    R = labels.max()
    bgm = valid & (labels == 0)
    fp = np.zeros((K, V, R), int); hi = np.zeros((K, V, R)); lo = np.zeros((K, V, R))
    for k in range(K):
        for v in range(V):
            z = C[k, v]
            b_hi, b_lo = np.percentile(z[bgm], [bg_q, 100 - bg_q])
            for r in range(1, R + 1):
                zr = z[labels == r]
                h, l = np.percentile(zr, [q, 100 - q])
                hi[k, v, r - 1], lo[k, v, r - 1] = h, l
                if h > b_hi and h - 0 > abs(l):
                    fp[k, v, r - 1] = 1
                elif l < b_lo:
                    fp[k, v, r - 1] = -1
    return fp, hi, lo


def runs_in(vs, flags, window):
    """Contiguous runs of nonzero flags inside window -> list of (v0, v1, sign)."""
    out, start = [], None
    m = (vs >= window[0] - 1e-9) & (vs <= window[1] + 1e-9)
    f = np.where(m, flags, 0)
    for i in range(len(vs) + 1):
        cur = f[i] if i < len(vs) else 0
        if start is not None and (cur != f[start]):
            out.append((float(vs[start]), float(vs[i - 1]), int(f[start]))); start = None
        if start is None and cur != 0:
            start = i
    return out
