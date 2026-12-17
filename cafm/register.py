"""Registration: trace/retrace alignment, scan-to-scan drift by a graph of pairwise shifts."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def level_rows(im: np.ndarray) -> np.ndarray:
    """Remove per-line offsets (median), keep the global median level."""
    return im - np.median(im, axis=1, keepdims=True) + np.median(im)


def dog(im: np.ndarray, s1: float = 2.0, s2: float = 12.0) -> np.ndarray:
    """Difference of Gaussians on row-levelled data: keeps defect-sized features, drops the lattice and slow trends."""
    a = level_rows(im)
    return ndi.gaussian_filter(a, s1) - ndi.gaussian_filter(a, s2)


def _prep(im):
    a = im - im.mean()
    w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    a = a * w
    n = np.sqrt((a ** 2).sum())
    return a / n if n > 0 else a


def xcorr(a: np.ndarray, b: np.ndarray, max_shift: float = 20, signed: bool = False):
    """Shift d such that b(x) ~ a(x - d) (b's features sit at a's position + d).

    Returns (dy, dx, peak, psr). With signed=False the peak with the largest |corr| is used,
    so a contrast inversion (bias-dependent sign flip) still registers. psr = peak-to-sidelobe ratio.
    """
    A, B = _prep(a), _prep(b)
    c = np.fft.ifft2(np.conj(np.fft.fft2(A)) * np.fft.fft2(B)).real
    c = np.fft.fftshift(c)
    cy, cx = np.array(c.shape) // 2
    yy, xx = np.mgrid[: c.shape[0], : c.shape[1]]
    win = (np.abs(yy - cy) <= max_shift) & (np.abs(xx - cx) <= max_shift)
    score = c if signed else np.abs(c)
    sc = np.where(win, score, -np.inf)
    py, px = np.unravel_index(np.argmax(sc), sc.shape)
    peak = c[py, px]
    # sub-pixel parabolic refinement on |c|
    def para(m1, m0, p1):
        d = m1 - 2 * m0 + p1
        return 0.0 if d == 0 else 0.5 * (m1 - p1) / d
    s = np.abs(c)
    oy = para(s[py - 1, px], s[py, px], s[(py + 1) % c.shape[0], px]) if 0 < py < c.shape[0] - 1 else 0
    ox = para(s[py, px - 1], s[py, px], s[py, (px + 1) % c.shape[1]]) if 0 < px < c.shape[1] - 1 else 0
    # peak-to-sidelobe ratio inside the search window, excluding 5x5 around the peak
    side = s[win & ~((np.abs(yy - py) <= 2) & (np.abs(xx - px) <= 2))]
    psr = (abs(peak) - side.mean()) / (side.std() + 1e-12)
    return py - cy + oy, px - cx + ox, float(peak), float(psr)


def shift_image(im, dy, dx, order=3):
    return ndi.shift(im, (dy, dx), order=order, mode="nearest")


def solve_positions(n, pairs, ref=0):
    """Least squares absolute offsets p_i from pair measurements d_ij = p_j - p_i (weights w).

    pairs: list of (i, j, dy, dx, w). Returns positions (n,2) and a mask of scans connected to ref.
    Robust: two passes, dropping pairs whose residual > 3 x MAD.
    """
    pairs = list(pairs)
    for _ in range(3):
        # connectivity
        adj = {i: set() for i in range(n)}
        for i, j, *_ in pairs:
            adj[i].add(j); adj[j].add(i)
        seen, stack = {ref}, [ref]
        while stack:
            k = stack.pop()
            for m in adj[k]:
                if m not in seen:
                    seen.add(m); stack.append(m)
        idx = sorted(seen)
        pos_index = {k: t for t, k in enumerate(idx)}
        rows, rhs, ws = [], [], []
        for i, j, dy, dx, w in pairs:
            if i in seen and j in seen:
                r = np.zeros(len(idx)); r[pos_index[j]] = 1; r[pos_index[i]] = -1
                rows.append(r); rhs.append((dy, dx)); ws.append(w)
        r = np.zeros(len(idx)); r[pos_index[ref]] = 1
        rows.append(r); rhs.append((0, 0)); ws.append(1e3)
        M = np.array(rows) * np.sqrt(ws)[:, None]
        R = np.array(rhs) * np.sqrt(ws)[:, None]
        P, *_ = np.linalg.lstsq(M, R, rcond=None)
        pos = np.full((n, 2), np.nan)
        for k, t in pos_index.items():
            pos[k] = P[t]
        res = np.array([np.hypot(*(pos[j] - pos[i] - (dy, dx))) for i, j, dy, dx, w in pairs])
        mad = np.median(res) * 1.4826 + 1e-3
        keep = res <= max(3 * mad, 0.5)
        if keep.all():
            break
        pairs = [p for p, k in zip(pairs, keep) if k]
    connected = np.zeros(n, bool); connected[list(seen)] = True
    return pos, connected, pairs


# ---------------------------------------------------------------- series registration
def trace_retrace_shifts(scans, min_peak=0.4, max_shift=4):
    """Shift of CurrentRetrace relative to CurrentTrace per scan; series median where the peak is weak."""
    out = []
    for s in scans:
        dy, dx, pk, _ = xcorr(dog(s.data["CurrentTrace"]), dog(s.data["CurrentRetrace"]), max_shift)
        out.append((dy, dx, pk))
    out = np.array(out)
    good = np.abs(out[:, 2]) >= min_peak
    med = np.median(out[good, :2], axis=0) if good.any() else np.zeros(2)
    used = np.where(good[:, None], out[:, :2], med)
    return used, good, out


def combined_current(s, tr_shift):
    """Trace and aligned retrace averaged (noise / sqrt 2)."""
    r = shift_image(s.data["CurrentRetrace"], -tr_shift[0], -tr_shift[1])
    return 0.5 * (s.data["CurrentTrace"] + r)


def pairwise_shifts(imgs, informative, max_shift=60, min_peak=0.35, max_lag=None):
    idx = np.flatnonzero(informative)
    D = {i: dog(imgs[i]) for i in idx}
    pairs, allp = [], []
    for a_ in range(len(idx)):
        for b_ in range(a_ + 1, len(idx)):
            i, j = idx[a_], idx[b_]
            if max_lag is not None and j - i > max_lag:
                continue
            dy, dx, pk, psr = xcorr(D[i], D[j], max_shift)
            allp.append((i, j, dy, dx, pk))
            if abs(pk) >= min_peak:
                pairs.append((i, j, dy, dx, pk ** 2))
    return pairs, allp


def fit_drift_gp(t, pos, ok, t_new=None):
    """Gaussian-process fit of drift (y and x separately) vs time. Returns mean, sd at t_new (default t)."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C, DotProduct
    t_new = t if t_new is None else t_new
    tm = t[ok].mean(); ts = max(t[ok].std(), 1.0)
    X = ((t[ok] - tm) / ts)[:, None]; Xn = ((t_new - tm) / ts)[:, None]
    mean = np.zeros((len(t_new), 2)); sd = np.zeros((len(t_new), 2)); models = []
    for k in range(2):
        y = pos[ok, k]
        kern = C(1.0) * DotProduct(sigma_0=1.0) + C(1.0) * RBF(0.5, (0.05, 10)) + WhiteKernel(0.05, (1e-4, 5))
        gp = GaussianProcessRegressor(kern, normalize_y=True, n_restarts_optimizer=3, random_state=0).fit(X, y)
        m, s = gp.predict(Xn, return_std=True)
        mean[:, k] = m; sd[:, k] = s; models.append(gp)
    return mean, sd, models
