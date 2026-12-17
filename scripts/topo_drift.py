"""Is the drift measured on the current also seen in the topography channels?

For Height, ZSensor and Deflection (trace + retrace mean, per-line offset and slope removed, then the same
difference-of-Gaussians band as the current registration):
 A. independent registration: all scan pairs cross-correlated (signed: topography does not flip with bias),
    pairs kept if peak >= --min-peak, solved to one position per scan as for the current; compared with the
    current-based offsets on scans measured by both (RMS difference in nm, correlation per axis);
 B. alignment test: each scan correlated with the mean of all other scans (leave-one-out), (i) without any
    shift, (ii) with the current-based drift applied, (iii) with the drift applied to a shuffled scan order.

python -m scripts.topo_drift --data data/raw --area 86nm   ->  results/<area>/topo_drift.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from cafm import pipeline as P, register as R


def flatten_lines(im):
    x = np.arange(im.shape[1]) - im.shape[1] / 2
    A = np.column_stack([np.ones_like(x), x])
    coef = np.linalg.lstsq(A, im.T, rcond=None)[0]
    return im - (A @ coef).T


def loo_corr(F, off):
    S = np.stack([R.shift_image(f, -o[0], -o[1], order=1) for f, o in zip(F, off)])
    c = S[:, 20:-20, 20:-20]
    tot = c.sum(0)
    r = []
    for i in range(len(c)):
        a = c[i].ravel(); b = (tot - c[i]).ravel()
        r.append(np.corrcoef(a, b)[0, 1])
    return float(np.median(r))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/raw"); ap.add_argument("--area", default="86nm")
    ap.add_argument("--min-peak", type=float, default=0.15)
    a = ap.parse_args(argv)
    scans, sweep = P.load_series(a.data, a.area)
    dr = pd.read_csv(f"results/{a.area}/drift.csv")
    cur = dr[["dy_px", "dx_px"]].values; cur_meas = dr.measured.values
    px = scans[0].px_nm
    s1, s2 = P.DOG[a.area]
    rng = np.random.default_rng(0)
    out = dict(px_nm=px)
    for ch in ("Height", "ZSensor", "Deflection"):
        F = []
        for s in scans:
            im = 0.5 * (s.data[f"{ch}Trace"] + s.data[f"{ch}Retrace"])
            im = flatten_lines(im)
            F.append(R.dog(im, s1, s2))
        n = len(F)
        pairs = []; peaks = []
        for i in range(n):
            for j in range(i + 1, n):
                dy, dx, pk, psr = R.xcorr(F[i], F[j], P.CFG[a.area]["max_shift"], signed=True)
                peaks.append(pk)
                if pk >= a.min_peak:
                    pairs.append((i, j, dy, dx, pk ** 2))
        res = dict(n_pairs_kept=len(pairs), peak_median=float(np.median(peaks)), peak_p99=float(np.percentile(peaks, 99)))
        if pairs:
            ref = pairs[0][0]
            pos, conn, kept = R.solve_positions(n, pairs, ref=ref)
            both = conn & cur_meas
            res["n_scans_topo"] = int(conn.sum()); res["n_scans_both"] = int(both.sum())
            if both.sum() >= 5:
                d = pos[both] - cur[both]; d = d - d.mean(0)
                res["rms_diff_nm"] = float(np.sqrt((d ** 2).mean()) * px)
                res["corr_y"] = float(np.corrcoef(pos[both, 0], cur[both, 0])[0, 1])
                res["corr_x"] = float(np.corrcoef(pos[both, 1], cur[both, 1])[0, 1])
                res["topo_range_px"] = (np.ptp(pos[both], 0)).tolist(); res["current_range_px"] = (np.ptp(cur[both], 0)).tolist()
        res["loo_corr_no_shift"] = loo_corr(F, np.zeros_like(cur))
        res["loo_corr_current_drift"] = loo_corr(F, cur)
        res["loo_corr_shuffled_drift"] = loo_corr(F, cur[rng.permutation(n)])
        out[ch] = res
        print(ch, json.dumps(res, default=float))
    json.dump(out, open(f"results/{a.area}/topo_drift.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
