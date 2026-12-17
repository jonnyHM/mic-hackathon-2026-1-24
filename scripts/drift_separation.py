"""Separate time drift from a voltage-linked displacement, using the measured scan offsets (results/<area>/drift.csv).

Two tests.
A. Fast (step) response, local. Scans come in pairs per bias, and the slow-scan direction alternates file by file.
   For three consecutive measured scans i, i+1 (same bias), i+2 (next bias):
       D_within = p[i+1] - p[i]     (dt = 1 scan, dV = 0,      scan direction flips one way)
       D_cross  = p[i+2] - p[i+1]   (dt = 1 scan, dV = +-0.1 V, scan direction flips the other way)
   If the drift rate is constant over the three scans (about 50 s), D_cross - D_within = c * dV + 2 s, where c is an
   immediate shift per volt and s the offset between the two scan directions. dV has opposite signs in the two
   sweeps, so a least-squares fit of (D_cross - D_within) on [dV, sign of the direction flip] gives c and s.
B. Slow response, global: p(t) = spline(t, K knots) + c * V + s * direction, with K chosen by leave-one-block-out
   cross-validation (8 time blocks). c is reported for every K, to show how much it depends on the time model.

python -m scripts.drift_separation   ->  results/<area>/drift_separation.json, results/drift_separation.csv
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.interpolate import BSpline


def step_test(dr, n_boot=4000, rng=0):
    p = dr[["dy_px", "dx_px"]].values; m = dr.measured.values; v = dr.bias_V.values; sd = dr.scan_down.values
    sw = dr.sweep.values
    rows = []
    for i in range(len(dr) - 2):
        if not (m[i] and m[i + 1] and m[i + 2]) or sw[i] != sw[i + 2]:
            continue
        if v[i] != v[i + 1] or v[i + 2] == v[i + 1]:
            continue
        dw = p[i + 1] - p[i]; dc = p[i + 2] - p[i + 1]
        # direction flip sign: +1 if the cross step goes 0 -> 1 (down-scan), -1 otherwise
        flip = 1.0 if sd[i + 2] > sd[i + 1] else -1.0
        rows.append(dict(i=i, dV=v[i + 2] - v[i + 1], flip=flip, ddy=dc[0] - dw[0], ddx=dc[1] - dw[1]))
    t = pd.DataFrame(rows)
    if len(t) < 4:
        return dict(n=len(t)), t
    X = np.column_stack([t.dV, t.flip])
    out = dict(n=len(t), n_down=int((t.dV < 0).sum()), n_up=int((t.dV > 0).sum()))
    g = np.random.default_rng(rng)
    for ax in ("ddy", "ddx"):
        y = t[ax].values
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        bs = []
        for _ in range(n_boot):
            j = g.integers(0, len(y), len(y))
            bs.append(np.linalg.lstsq(X[j], y[j], rcond=None)[0])
        bs = np.array(bs)
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        out[ax] = dict(c_px_per_V=float(beta[0]), c_ci=[float(lo[0]), float(hi[0])],
                       s_px=float(beta[1] / 2), s_ci=[float(lo[1] / 2), float(hi[1] / 2)])
    return out, t


def spline_basis(t, K, deg=3):
    knots = np.r_[[t.min()] * deg, np.linspace(t.min(), t.max(), K), [t.max()] * deg]
    n = len(knots) - deg - 1
    return np.column_stack([BSpline(knots, np.eye(n)[j], deg, extrapolate=True)(t) for j in range(n)])


def global_test(dr, Ks=range(4, 31, 2), n_blocks=8):
    m = dr.measured.values
    t = dr.t_min.values[m]; v = dr.bias_V.values[m]; sd = dr.scan_down.values[m] - 0.5
    P = dr[["dy_px", "dx_px"]].values[m]
    blocks = np.minimum((np.argsort(np.argsort(t)) * n_blocks) // len(t), n_blocks - 1)
    rows = []
    for K in Ks:
        Bt = spline_basis(t, K)
        for with_v in (False, True):
            X = np.column_stack([Bt, sd] + ([v] if with_v else []))
            cv = 0.0
            for b in range(n_blocks):
                tr = blocks != b
                beta = np.linalg.lstsq(X[tr], P[tr], rcond=None)[0]
                cv += ((X[~tr] @ beta - P[~tr]) ** 2).sum()
            beta, *_ = np.linalg.lstsq(X, P, rcond=None)
            r = P - X @ beta
            s2 = (r ** 2).sum(0) / max(len(t) - X.shape[1], 1)
            cov = np.linalg.pinv(X.T @ X)
            row = dict(K=K, with_V=with_v, cv_mse=cv / len(t))
            if with_v:
                for k, ax in enumerate("yx"):
                    row[f"c_{ax}"] = float(beta[-1, k]); row[f"c_{ax}_se"] = float(np.sqrt(s2[k] * cov[-1, -1]))
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    summ_rows = []
    for area in ("86nm", "10nm"):
        dr = pd.read_csv(f"results/{area}/drift.csv")
        px = json.load(open(f"results/{area}/summary.json"))["px_nm"]
        A, tab = step_test(dr)
        G = global_test(dr)
        best = G.loc[G.cv_mse.idxmin()]
        bv = G[G.with_V].loc[G[G.with_V].cv_mse.idxmin()]
        out = dict(px_nm=px, step_test=A, global_best=best.to_dict(), global_best_with_V=bv.to_dict(),
                   global_c_range_y=[float(G.c_y.min()), float(G.c_y.max())], global_c_range_x=[float(G.c_x.min()), float(G.c_x.max())])
        json.dump(out, open(f"results/{area}/drift_separation.json", "w"), indent=1, default=float)
        G.assign(area=area).to_csv(f"results/{area}/drift_separation_global.csv", index=False)
        tab.assign(area=area).to_csv(f"results/{area}/drift_separation_steps.csv", index=False)
        print(area, json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
