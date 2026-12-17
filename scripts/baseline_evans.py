"""Baseline: the analysis published by the data owners (Evans et al., ACS Omega 2026) run on these data, next to ours.

Their steps: no registration; per defect and image a 2D Gaussian (+ plane) is fitted, its amplitude is the defect
signal, averaged over the images of one bias; dI/dV from a 5th-degree polynomial; no error bars.
Two comparisons, both without ground truth:
 1. coverage: at how many biases does the Gaussian fit give a usable value (converged, centre within 2 nm of the
    defect, |amplitude| > 3 x fit residual sd)? Ours gives a value with an error bar at every bias.
 2. held-out curve error: fit the I-V of scan A (poly-5 vs our GP), predict scan B of the same biases;
    RMS error in arcsinh(I / 10 pA) units.
We are generous to the baseline: the window is centred on the true (drift-corrected) defect position mapped back
into each raw image.

python -m scripts.baseline_evans --data data/raw
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.optimize import curve_fit

from cafm import iv as IV, pipeline as P, register as R


def gauss2d(xy, a, x0, y0, s, c0, cx, cy):
    x, y = xy
    return (a * np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / (2 * s ** 2)) + c0 + cx * x + cy * y).ravel()


def fit_defect(im, cy, cx, half, s0):
    y0_, x0_ = int(round(cy)), int(round(cx))
    sl = (slice(max(y0_ - half, 0), y0_ + half), slice(max(x0_ - half, 0), x0_ + half))
    w = im[sl]
    Y, X = np.mgrid[sl[0].start: sl[0].start + w.shape[0], sl[1].start: sl[1].start + w.shape[1]]
    p0 = [w[w.shape[0] // 2, w.shape[1] // 2] - np.median(w), cx, cy, s0, np.median(w), 0, 0]
    try:
        p, _ = curve_fit(gauss2d, (X, Y), w.ravel(), p0=p0, maxfev=4000)
        res = w.ravel() - gauss2d((X, Y), *p)
        return p, res.std()
    except Exception:
        return None, None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/raw"); ap.add_argument("--res", default="results")
    a = ap.parse_args(argv)
    out = {}
    cov_rows, err_rows = [], []
    for area in ("86nm", "10nm"):
        d = np.load(f"{a.res}/{area}/arrays.npz")
        reg = pd.read_csv(f"{a.res}/{area}/regions.csv")
        scans, sweep = P.load_series(a.data, area)
        px = scans[0].px_nm
        off = d["offset"]
        lab, A = d["labels"], d["anomaly"]
        for _, r in reg.iterrows():
            core = IV.core_mask(A, lab == r.region)
            s0 = max(2.0, np.sqrt(core.sum() / np.pi) / 1.5)
            half = int(min(60, 3 * s0 + 10))
            ok_per_sweep = {0: set(), 1: set()}
            for i, s in enumerate(scans):
                im = 0.5 * (s.data["CurrentTrace"] + s.data["CurrentRetrace"]) * 1e12
                im = im - np.median(im, axis=1, keepdims=True)
                cy, cx = r.centre_y_px + off[i, 0], r.centre_x_px + off[i, 1]   # true position in the raw frame
                p, rs = fit_defect(im, cy, cx, half, s0)
                good = (p is not None and np.hypot(p[1] - cx, p[2] - cy) * px < 2.0 and abs(p[0]) > 3 * rs
                        and 0.5 < abs(p[3]) < 3 * half)
                if good:
                    ok_per_sweep[sweep[i]].add(round(s.bias, 2))
            for k in range(2):
                cov_rows.append(dict(area=area, region=int(r.region), sweep=["down", "up"][k],
                                     baseline_biases_with_value=len(ok_per_sweep[k]), ours=41))
        # held-out curve error, background + regions: poly-5 vs GP, fitted on scan A, tested on scan B
        tr = pd.read_csv(f"{a.res}/{area}/drift.csv")
        med = np.median(tr[["tr_dy", "tr_dx"]].values[tr.tr_reliable.values], axis=0) if tr.tr_reliable.any() else np.zeros(2)
        regd = dict(offset=off, tr_used=np.where(tr.tr_reliable.values[:, None], tr[["tr_dy", "tr_dx"]].values, med))
        vs, cube, valid, _ = P.build_cube(scans, sweep, regd)
        masks = {"background": valid & ~ndi.binary_dilation(lab > 0, iterations=10)}
        for _, r in reg.iterrows():
            masks[f"region{int(r.region)}"] = IV.core_mask(A, lab == r.region)
        for name, m in masks.items():
            for k in range(2):
                vals = np.array([[np.nanmean(cube[k, v, rep][m]) for rep in range(4)] for v in range(len(vs))])
                ia, ib = vals[:, :2].mean(1), vals[:, 2:].mean(1)
                sa = np.abs(vals[:, 0] - vals[:, 1]) / 2
                t = lambda x: np.arcsinh(x / IV.I_SCALE)
                poly = np.polyval(np.polyfit(vs, ia, 5), vs)
                _, _, _, gp = IV.gp_iv(vs, ia, sa)
                gpm = IV.I_SCALE * np.sinh(gp.predict(vs[:, None]))
                err_rows.append(dict(area=area, curve=name, sweep=["down", "up"][k],
                                     rmse_poly5=float(np.sqrt(np.mean((t(poly) - t(ib)) ** 2))),
                                     rmse_gp=float(np.sqrt(np.mean((t(gpm) - t(ib)) ** 2))),
                                     rmse_scanA_raw=float(np.sqrt(np.mean((t(ia) - t(ib)) ** 2))),
                                     rmse_poly5_pA=float(np.sqrt(np.mean((poly - ib) ** 2))),
                                     rmse_gp_pA=float(np.sqrt(np.mean((gpm - ib) ** 2))),
                                     rmse_poly5_pA_gap=float(np.sqrt(np.mean(((poly - ib) ** 2)[np.abs(vs) <= 1.0]))),
                                     rmse_gp_pA_gap=float(np.sqrt(np.mean(((gpm - ib) ** 2)[np.abs(vs) <= 1.0])))))
    cov, err = pd.DataFrame(cov_rows), pd.DataFrame(err_rows)
    cov.to_csv(f"{a.res}/baseline_coverage.csv", index=False); err.to_csv(f"{a.res}/baseline_heldout_error.csv", index=False)
    out = dict(baseline_mean_biases_with_value=float(cov.baseline_biases_with_value.mean()),
               baseline_min=int(cov.baseline_biases_with_value.min()), baseline_max=int(cov.baseline_biases_with_value.max()),
               rmse_poly5_median=float(err.rmse_poly5.median()), rmse_gp_median=float(err.rmse_gp.median()),
               rmse_raw_scanA_median=float(err.rmse_scanA_raw.median()), gp_better_in=int((err.rmse_gp < err.rmse_poly5).sum()), n_curves=len(err),
               rmse_poly5_pA_median=float(err.rmse_poly5_pA.median()), rmse_gp_pA_median=float(err.rmse_gp_pA.median()),
               rmse_poly5_pA_absV_le1_median=float(err.rmse_poly5_pA_gap.median()), rmse_gp_pA_absV_le1_median=float(err.rmse_gp_pA_gap.median()),
               gp_better_pA_in=int((err.rmse_gp_pA < err.rmse_poly5_pA).sum()))
    json.dump(out, open(f"{a.res}/baseline_summary.json", "w"), indent=1)
    print(cov.to_string(index=False)); print(err.round(3).to_string(index=False)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
