"""Check and calibrate the GP I-V bands with held-out repeats (split conformal).

Each bias has two scans (A, B), each with trace and retrace. The GP is fitted to scan A only (its error bars from
trace vs retrace); scan B is held out. Score = |I_B - GP_A| / predictive sd (GP sd and B's own noise, in arcsinh
units). The 95th percentile q of the scores replaces 1.96: the calibrated band is q/1.96 times wider (or narrower).
Run after scripts.run_area (needs the per-scan cube, rebuilt here from the data).

python -m scripts.calibrate_bands --data data/raw
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from scipy import ndimage as ndi

from cafm import iv as IV, pipeline as P


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/raw"); ap.add_argument("--res", default="results")
    a = ap.parse_args(argv)
    scores, rows = [], []
    for area in ("86nm", "10nm"):
        d = np.load(f"{a.res}/{area}/arrays.npz")
        scans, sweep = P.load_series(a.data, area)
        reg = dict(offset=d["offset"], tr_used=np.zeros((len(scans), 2)))
        import pandas as pd
        tr = pd.read_csv(f"{a.res}/{area}/drift.csv")
        tr_ok = tr.tr_reliable.values
        med = np.median(tr[["tr_dy", "tr_dx"]].values[tr_ok], axis=0) if tr_ok.any() else np.zeros(2)
        reg["tr_used"] = np.where(tr_ok[:, None], tr[["tr_dy", "tr_dx"]].values, med)
        vs, cube, valid, _ = P.build_cube(scans, sweep, reg)
        lab, A = d["labels"], d["anomaly"]
        masks = {"background": valid & ~ndi.binary_dilation(lab > 0, iterations=10)}
        for r in range(1, lab.max() + 1):
            masks[f"region{r}"] = IV.core_mask(A, lab == r)
        for name, m in masks.items():
            for k in range(2):
                vals = np.array([[np.nanmean(cube[k, v, rep][m]) for rep in range(4)] for v in range(len(vs))])
                ia = vals[:, :2].mean(1); sa = np.abs(vals[:, 0] - vals[:, 1]) / 2       # SE of a 2-image mean
                ib = vals[:, 2:].mean(1); sb = np.abs(vals[:, 2] - vals[:, 3]) / 2
                g, Iq, dq, gp = IV.gp_iv(vs, ia, sa)
                Xs = vs[:, None]
                mu, sd = gp.predict(Xs, return_std=True)
                yb = np.arcsinh(ib / IV.I_SCALE)
                sb_t = np.maximum(sb / np.sqrt(IV.I_SCALE ** 2 + ib ** 2), 0.01)
                sc = np.abs(yb - mu) / np.sqrt(sd ** 2 + sb_t ** 2)
                scores += list(sc)
                rows.append(dict(area=area, curve=name, sweep=["down", "up"][k],
                                 coverage_196=float((sc <= 1.96).mean()), n=len(sc)))
    scores = np.array(scores)
    # split conformal: calibrate on half of the curves, check coverage on the other half
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(scores)); cal, test = idx[: len(idx) // 2], idx[len(idx) // 2:]
    q = float(np.quantile(scores[cal], 0.95 * (1 + 1 / len(cal))))
    out = dict(coverage_nominal95_all=float((scores <= 1.96).mean()), q95_all=float(np.quantile(scores, 0.95)),
               q95_calibration_half=q, coverage_test_half_with_q=float((scores[test] <= q).mean()),
               coverage_test_half_uncalibrated=float((scores[test] <= 1.96).mean()),
               band_scale=q / 1.96, n_points=int(len(scores)), per_curve=rows)
    json.dump(out, open(f"{a.res}/band_calibration.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "per_curve"}, indent=1))


if __name__ == "__main__":
    main()
