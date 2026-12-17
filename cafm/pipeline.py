"""Registration of one scan area (two opposite sweeps) into an aligned current cube."""
from __future__ import annotations

import numpy as np

from . import register as R
from .io import load_dataset

SERIES = {  # area -> datasets (first = downward sweep +2 -> -2 V, second = upward)
    "86nm": (1, 2),
    "10nm": (3, 4),
}
DOG = {"86nm": (2.0, 12.0), "10nm": (8.0, 40.0)}
# 10 nm field: the atomic lattice (period ~7 px) and broad line streaks make the trace/retrace peak high even
# without sample contrast, so informative scans are chosen by signal-to-noise (trace+retrace vs trace-retrace).
CFG = {"86nm": dict(select="peak", min_peak=0.4, max_shift=60),
       "10nm": dict(select="snr", min_snr=4.0, min_peak=0.5, max_shift=80)}


def load_series(root, area):
    scans, sweep = [], []
    for k, ds in enumerate(SERIES[area]):
        s = load_dataset(f"{root}/Dataset{ds}")
        scans += s
        sweep += [k] * len(s)
    return scans, np.array(sweep)


DENOISE = None   # optional pre-denoising used for registration only (tested: scripts/denoise_test.py)


def register_series(scans, area):
    s1, s2 = DOG[area]
    cfg = CFG[area]; min_peak = cfg["min_peak"]; max_shift = cfg["max_shift"]
    dogf = lambda im: R.dog(DENOISE(im) if DENOISE else im, s1, s2)
    # 1. trace/retrace
    tr = []
    for s in scans:
        dy, dx, pk, _ = R.xcorr(dogf(s.data["CurrentTrace"]), dogf(s.data["CurrentRetrace"]), 4)
        tr.append((dy, dx, pk))
    tr = np.array(tr)
    tr_ok = np.abs(tr[:, 2]) >= min_peak
    tr_med = np.median(tr[tr_ok, :2], axis=0) if tr_ok.any() else np.zeros(2)
    tr_used = np.where(tr_ok[:, None], tr[:, :2], tr_med)
    imgs = [R.combined_current(s, tr_used[i]) for i, s in enumerate(scans)]
    # 2. pairwise graph between informative scans
    if cfg["select"] == "peak":
        inf = tr_ok.copy()
    else:
        snr = np.array([dogf(0.5 * (s.data["CurrentTrace"] + s.data["CurrentRetrace"])).std()
                        / dogf(0.5 * (s.data["CurrentTrace"] - s.data["CurrentRetrace"])).std() for s in scans])
        inf = snr >= cfg["min_snr"]
    D = {i: dogf(imgs[i]) for i in np.flatnonzero(inf)}
    pairs, allp = [], []
    idx = np.flatnonzero(inf)
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            i, j = idx[a], idx[b]
            dy, dx, pk, _ = R.xcorr(D[i], D[j], max_shift)
            allp.append((i, j, dy, dx, pk))
            if abs(pk) >= (min_peak - 0.05 if cfg["select"] == "peak" else min_peak):
                pairs.append((i, j, dy, dx, pk ** 2))
    ref = int(idx[0]) if len(idx) else 0
    pos, conn, kept = R.solve_positions(len(scans), pairs, ref=ref)
    # residual scatter per scan -> measurement sd
    res = {i: [] for i in range(len(scans))}
    for i, j, dy, dx, w in kept:
        r = pos[j] - pos[i] - (dy, dx)
        res[i].append(r); res[j].append(r)
    meas_sd = np.array([np.sqrt(np.mean(np.square(res[i]))) / np.sqrt(2) if len(res[i]) > 1 else np.nan
                        for i in range(len(scans))])
    # 3. GP drift vs time for every scan (fills the gaps where correlation is poor)
    t = np.array([s.seconds for s in scans]); t = t - t[0]
    gmean, gsd, models = R.fit_drift_gp(t, pos, conn)
    final = np.where(conn[:, None], pos, gmean)
    final_sd = np.where(conn[:, None], np.nan_to_num(meas_sd, nan=0.3)[:, None] * np.ones((1, 2)), gsd)
    return dict(tr=tr, tr_ok=tr_ok, tr_used=tr_used, imgs=imgs, pairs_all=np.array(allp), pairs_kept=np.array(kept),
                pos=pos, connected=conn, t=t, gp_mean=gmean, gp_sd=gsd, offset=final, offset_sd=final_sd,
                gp_models=models)


def drift_vs_bias_test(t, bias, pos, ok, deg=3):
    """Separate a bias-linked displacement from time drift: pos = poly(t, deg) + c * V.

    Works because the two sweeps run in opposite directions, so V and t are not collinear.
    Returns c (px/V) and its standard error for y and x.
    """
    tt = (t - t.mean()) / t.std()
    X = np.column_stack([tt ** k for k in range(deg + 1)] + [bias])
    out = []
    for k in range(2):
        y = pos[ok, k]; Xo = X[ok]
        beta, res, *_ = np.linalg.lstsq(Xo, y, rcond=None)
        r = y - Xo @ beta
        s2 = r @ r / max(len(y) - Xo.shape[1], 1)
        cov = s2 * np.linalg.pinv(Xo.T @ Xo)   # pinv: too few measured scans in one sweep makes Xo rank-deficient
        out.append((beta[-1], np.sqrt(cov[-1, -1])))
    return np.array(out)


def build_cube(scans, sweep, reg, pad=None):
    """Aligned current images on a common grid. Returns biases, cube[sweep, bias, rep(4), y, x] (pA), valid mask."""
    off = reg["offset"]
    biases = np.round(np.array([s.bias for s in scans]), 2)
    vs = np.unique(biases)
    H, W = scans[0].data["CurrentTrace"].shape
    cube = np.full((2, len(vs), 4, H, W), np.nan, np.float32)
    count = np.zeros((2, len(vs)), int)
    for i, s in enumerate(scans):
        k = sweep[i]; v = np.searchsorted(vs, biases[i])
        dy, dx = -off[i]
        tr = R.shift_image(s.data["CurrentTrace"], dy, dx, order=1)
        rr = R.shift_image(s.data["CurrentRetrace"], dy - reg["tr_used"][i][0], dx - reg["tr_used"][i][1], order=1)
        for im in (tr, rr):
            if count[k, v] < 4:
                cube[k, v, count[k, v]] = im * 1e12
                count[k, v] += 1
    # valid region: pixels that stay inside the field of view for every scan
    oy, ox = off[:, 0], off[:, 1]
    y0 = int(np.ceil(max(0, -oy.min()))); y1 = int(np.floor(H - max(0, oy.max())))
    x0 = int(np.ceil(max(0, -ox.min()))); x1 = int(np.floor(W - max(0, ox.max())))
    valid = np.zeros((H, W), bool); valid[y0:y1, x0:x1] = True
    return vs, cube, valid, (y0, y1, x0, x1)
