"""Defect detection on the aligned (x, y, bias) cube without prior positions or voltages."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def robust_z(a, mask=None):
    v = a[mask] if mask is not None else a[np.isfinite(a)]
    med = np.median(v)
    mad = 1.4826 * np.median(np.abs(v - med)) + 1e-12
    return (a - med) / mad


def contrast_cube(cube, valid, smooth=1.0, level="rows", bg_sigma=None):
    """cube[sweep, bias, rep, y, x] -> C[sweep, bias, y, x]: row-levelled, robust z-scored mean image per bias.

    Row levelling removes the horizontal streaks (tip conductance changes line to line); the z-score puts all
    biases on one scale, so a defect that is bright at one bias and dark at another counts at both.
    """
    M = np.nanmean(cube, axis=2)
    C = np.zeros_like(M)
    for k in range(M.shape[0]):
        for v in range(M.shape[1]):
            im = M[k, v].copy()
            im[~valid] = np.nan
            if level == "rows":
                im = im - np.nanmedian(im, axis=1, keepdims=True)
            else:   # plane: for fields where a defect spans a large part of each line (10 nm)
                yy, xx = np.nonzero(valid & np.isfinite(im))
                G = np.column_stack([np.ones(len(yy)), yy, xx])
                coef, *_ = np.linalg.lstsq(G, im[yy, xx], rcond=None)
                Y, X = np.mgrid[: im.shape[0], : im.shape[1]]
                im = im - (coef[0] + coef[1] * Y + coef[2] * X)
            im = np.nan_to_num(im)
            if smooth:
                im = ndi.gaussian_filter(im, smooth)
            if bg_sigma:   # remove broad gradients (tip/feedback changes), keep defect-sized features
                w = ndi.gaussian_filter(valid.astype(float), bg_sigma) + 1e-9
                im = im - ndi.gaussian_filter(np.where(valid, im, 0), bg_sigma) / w
            C[k, v] = robust_z(im, valid)
            C[k, v][~valid] = 0
    return C


def informative_biases(C, valid, z=6.0, frac=0.002):
    """A bias is informative if more than `frac` of pixels exceed |z| (well above the Gaussian tail)."""
    n = valid.sum()
    return np.array([[(np.abs(C[k, v][valid]) > z).sum() / n > frac for v in range(C.shape[1])] for k in range(C.shape[0])])


def anomaly_map(C, valid, use=None):
    """Root-mean-square contrast over the (sweep, bias) images marked in `use`."""
    if use is None:
        use = np.ones(C.shape[:2], bool)
    if not use.any():
        use = np.ones(C.shape[:2], bool)
    A = np.sqrt(np.mean(np.nan_to_num(C[use]) ** 2, axis=0))
    A[~valid] = 0
    return A


def segment(A, valid, z_thr=4.0, min_area=30, open_r=1, split_sigma=None):
    """Threshold the robust z of the anomaly map, clean up, label connected regions (OpenCV)."""
    import cv2
    z = robust_z(A, valid)
    m = ((z > z_thr) & valid).astype(np.uint8)
    if m.sum() < min_area:
        # one defect covering a large part of the field (10 nm): robust z fails, fall back to Otsu on A
        from skimage.filters import threshold_otsu
        m = ((A > threshold_otsu(A[valid])) & valid).astype(np.uint8)
    if open_r:
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * open_r + 1, 2 * open_r + 1))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ker)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m, connectivity=8)
    if split_sigma:
        lab = split_touching(z, lab, split_sigma)
        n = lab.max() + 1
        stats = np.zeros((n, 5), int); stats[:, cv2.CC_STAT_AREA] = np.bincount(lab.ravel(), minlength=n)
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    out = np.zeros_like(lab)
    for new, i in enumerate(keep, 1):
        out[lab == i] = new
    return out, z


def split_touching(z, lab, sigma, ratio=2.0):
    """Split a connected region that holds two or more separate anomaly peaks (watershed on log z).

    A peak counts only if it rises at least `ratio` times above the saddle that joins it to a higher peak
    (h-maxima of log z with h = log ratio), so noise wiggles and rings inside one defect do not split it.
    """
    from skimage.morphology import h_maxima
    from skimage.segmentation import watershed
    zs = ndi.gaussian_filter(np.nan_to_num(z), sigma)
    lz = np.log(np.clip(zs, 1e-3, None))
    out = np.zeros_like(lab); nxt = 1
    for r in range(1, lab.max() + 1):
        m = lab == r
        if not m.any():
            continue
        pk = h_maxima(np.where(m, lz, lz[m].min()), np.log(ratio)) & m
        mk, k = ndi.label(pk)
        if k <= 1:
            out[m] = nxt; nxt += 1
            continue
        ws = watershed(-lz, mk, mask=m)
        for j in range(1, k + 1):
            out[ws == j] = nxt; nxt += 1
    return out


def best_contrast_image(cube, valid, sat_pA=19500.0):
    """The single (sweep, bias) mean image with the highest defect contrast and no saturation."""
    M = np.nanmean(cube, axis=2)
    best, score = None, -1
    for k in range(M.shape[0]):
        for v in range(M.shape[1]):
            if np.nanmax(np.abs(cube[k, v])) >= sat_pA:
                continue
            im = M[k, v] - np.nanmedian(M[k, v], axis=1, keepdims=True)
            g = ndi.gaussian_filter(np.nan_to_num(im), 2) - ndi.gaussian_filter(np.nan_to_num(im), 12)
            z = robust_z(g, valid)
            s = np.percentile(np.abs(z[valid]), 99.9)
            if s > score:
                best, score = (k, v), s
    return best, score


def segment_best_image(cube, valid, smooth, min_area, sat_pA=19500.0):
    """Detector 2: take the single mean image with the highest contrast and no saturation,
    smooth it, remove a plane, threshold |robust z| with Otsu, label connected regions (OpenCV)."""
    import cv2
    from skimage.filters import threshold_otsu
    M = np.nanmean(cube, axis=2)
    best, score = None, -1
    for k in range(M.shape[0]):
        for v in range(M.shape[1]):
            if np.nanmax(np.abs(cube[k, v])) >= sat_pA:
                continue
            im = np.nan_to_num(M[k, v] - np.nanmedian(M[k, v][valid]))
            g = ndi.gaussian_filter(im, (2 * smooth, smooth))   # stronger along y: averages out line streaks
            # no plane removal: a defect that fills a third of the field would be absorbed by the plane
            z = robust_z(g, valid)
            inner = ndi.binary_erosion(valid, iterations=int(3 * smooth))   # edges carry interpolation artefacts
            s = np.percentile(np.abs(z[inner]), 99.5)
            if s > score:
                best, score, zbest = (k, v), s, z
    a = np.abs(zbest)
    m = ((a > threshold_otsu(a[valid])) & valid & (np.sign(zbest) == np.sign(np.median(zbest[a > np.percentile(a[valid], 99)])))).astype(np.uint8)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ker)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = np.zeros_like(lab)
    for new, i in enumerate([i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area], 1):
        out[lab == i] = new
    return out, best, score, zbest


def confirm_regions(C, valid, labels, use, factor=2.0):
    """Held-out check with the opposite sweep: a region is confirmed only if, in EACH sweep separately,
    its peak anomaly z exceeds `factor` x the 99.9th percentile of the anomaly z outside all regions."""
    out = []
    for k in range(C.shape[0]):
        u = np.zeros_like(use); u[k] = use[k]
        z = robust_z(anomaly_map(C, valid, u), valid)
        ref = np.percentile(z[valid & (labels == 0)], 99.9)
        out.append([(float(z[labels == r].max()), float(ref)) for r in range(1, labels.max() + 1)])
    peaks = np.array([[p for p, _ in o] for o in out])          # (sweep, region)
    refs = np.array([o[0][1] if o else np.nan for o in out])
    ok = (peaks > factor * refs[:, None]).all(axis=0) if labels.max() else np.zeros(0, bool)
    return ok, peaks, refs


def heldout_confirm(C, valid, labels_by_sweep, n_perm=200, alpha=0.01, rng=0):
    """Opposite sweep as a held-out check.

    labels_by_sweep[k] = regions detected using sweep k only. Each region is tested on the OTHER sweep:
    T = max over biases of |mean contrast z inside the region|. Null: the same mask moved to random positions
    inside the valid area, away from all detected regions. Returns, per sweep, a list of (region id, T, p).
    """
    rs = np.random.default_rng(rng)
    H, W = valid.shape
    out = []
    for k, lab in enumerate(labels_by_sweep):
        o = 1 - k
        Z = C[o]                                       # (V, H, W)
        busy = ndi.binary_dilation((labels_by_sweep[0] > 0) | (labels_by_sweep[1] > 0), iterations=5)
        res = []
        for r in range(1, lab.max() + 1):
            m = lab == r
            ys, xs = np.nonzero(m)
            T = np.abs(Z[:, ys, xs].mean(axis=1)).max()
            null = []
            tries = 0
            while len(null) < n_perm and tries < 50 * n_perm:
                tries += 1
                dy = rs.integers(-ys.min(), H - ys.max()); dx = rs.integers(-xs.min(), W - xs.max())
                y2, x2 = ys + dy, xs + dx
                if not valid[y2, x2].all() or busy[y2, x2].any():
                    continue
                null.append(np.abs(Z[:, y2, x2].mean(axis=1)).max())
            null = np.array(null)
            p = (1 + (null >= T).sum()) / (1 + len(null)) if len(null) else np.nan
            res.append((r, float(T), float(p), len(null)))
        out.append(res)
    return out
