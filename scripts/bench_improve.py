"""Two candidate improvements, scored on the synthetic benchmark (run scripts.benchmark --keep DIR first).

1. Change-point (CUSUM-style) bright-state detection: on z = (region - background) / SE for biases <= 0 V,
   the run that maximises sum(z - k) is the bright state if the sum exceeds h. Compared with the percentile
   fingerprint used by run_area (detection rate vs bump amplitude, centre error, false calls when there is no bump).
2. Uncertainty-guided choice of the next bias: with a budget of B of the 41 biases (one scan each), pick biases
   (a) evenly spaced, (b) at random, (c) where the GP posterior sd of the defect curve is largest. Score: RMSE of
   the GP reconstruction against the true defect current over all 41 biases, in arcsinh(I / 10 pA) units.
   Per-bias noise = the measured standard error of a real defect core (results/86nm/iv_points.csv, region2) x sqrt 2.

python -m scripts.bench_improve --keep DIR
"""
from __future__ import annotations

import argparse
import glob
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern

from scripts.benchmark import defect_curve, load_refs, PX

warnings.filterwarnings("ignore")


def max_run(z, k):
    best, cur, s0, bs = 0.0, 0.0, 0, (0, -1)
    for i, x in enumerate(z - k):
        if cur <= 0:
            cur, s0 = 0.0, i
        cur += x
        if cur > best:
            best, bs = cur, (s0, i)
    return best, bs


def changepoint(keep, k=2.0, h=8.0):
    refs = load_refs(); bg = refs[0]
    rows = []
    for f in sorted(glob.glob(f"{keep}/c*_truth.pkl")):
        seed = int(os.path.basename(f)[1:].split("_")[0])
        truth = pd.read_pickle(f)["truth"]
        rd = f"{keep}/c{seed}_ours/86nm"
        regs = pd.read_csv(f"{rd}/regions.csv") if os.path.getsize(f"{rd}/regions.csv") > 1 else pd.DataFrame()
        if not len(regs):
            continue
        pts = pd.read_csv(f"{rd}/iv_points.csv")
        dr = pd.read_csv(f"{rd}/drift.csv")
        c = (dr[["dy_px", "dx_px"]].values - truth["off"]).mean(0)
        used = set()
        for j, d in enumerate(truth["defs"]):
            p = d["c"] - c
            dist = np.hypot(regs.centre_y_px - p[0], regs.centre_x_px - p[1]) * PX
            cand = [(dd, ii) for ii, dd in enumerate(dist) if dd <= max(d["r"], 2.0) and ii not in used]
            if not cand:
                continue
            _, ii = min(cand); used.add(ii); r = regs.iloc[ii]
            for sw in ("down", "up"):
                q = pts[(pts.curve == f"region{int(r.region)}") & (pts.sweep == sw)].sort_values("bias_V")
                b = pts[(pts.curve == "background") & (pts.sweep == sw)].sort_values("bias_V")
                v = q.bias_V.values; m = (v <= 0.0) & (v >= -1.2)
                z = ((q.I_pA.values - b.I_pA.values) / np.sqrt(q.se_pA.values ** 2 + b.se_pA.values ** 2))[m]
                sc, (i0, i1) = max_run(z, k)
                found = sc > h and i1 > i0
                row = dict(case=seed, defect=j, sweep=sw, A_pA=d["A"], Vc=d["Vc"], cp_found=found, cp_score=sc)
                if found:
                    row["cp_centre_err"] = abs((v[m][i0] + v[m][i1]) / 2 - d["Vc"])
                rows.append(row)
    return pd.DataFrame(rows)


def fit_gp(v, y, noise):
    k = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(0.5, (0.15, 2.0), nu=2.5)
    return GaussianProcessRegressor(k, alpha=noise ** 2 + 1e-4, normalize_y=True).fit(v[:, None], y)


def next_bias(keep, budgets=(8, 12, 16, 20), seed=0):
    refs = load_refs(); bg = refs[0]
    pts = pd.read_csv("results/86nm/iv_points.csv")
    rng = np.random.default_rng(seed)
    rows = []
    for f in sorted(glob.glob(f"{keep}/c*_truth.pkl")):
        truth = pd.read_pickle(f)["truth"]
        for j, d in enumerate(truth["defs"]):
            for k, sw in enumerate(("down", "up")):
                v = bg[k].bias_V.values; I = defect_curve(v, v, bg[k].I_pA.values, d, k)
                se = pts[(pts.curve == "region2") & (pts.sweep == sw)].sort_values("bias_V").se_pA.values * np.sqrt(2)
                t = lambda x: np.arcsinh(x / 10.0)
                y_true = t(I)
                obs = I + rng.normal(0, se)
                nse = se / np.sqrt(100 + I ** 2)      # noise in arcsinh units (d asinh(x/10)/dx = 1/sqrt(100+x^2))
                for B in budgets:
                    picks = {"uniform": list(np.unique(np.round(np.linspace(0, len(v) - 1, B)).astype(int))),
                             "random": list(rng.choice(len(v), B, replace=False))}
                    sel = list(np.unique(np.round(np.linspace(0, len(v) - 1, 5)).astype(int)))
                    while len(sel) < B:
                        g = fit_gp(v[sel], t(obs[sel]), nse[sel])
                        _, sd = g.predict(v[:, None], return_std=True)
                        sd[sel] = -1
                        sel.append(int(np.argmax(sd)))
                    picks["gp_uncertainty"] = sel
                    for name, s in picks.items():
                        s = sorted(s)
                        g = fit_gp(v[s], t(obs[s]), nse[s])
                        rows.append(dict(budget=B, strategy=name, sweep=sw, A_pA=d["A"],
                                         rmse_asinh=float(np.sqrt(np.mean((g.predict(v[:, None]) - y_true) ** 2)))))
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--keep", required=True)
    a = ap.parse_args(argv)
    cp = changepoint(a.keep); cp.to_csv("results/benchmark/changepoint.csv", index=False)
    nb = next_bias(a.keep); nb.to_csv("results/benchmark/next_bias.csv", index=False)
    print(nb.groupby(["budget", "strategy"]).rmse_asinh.median().unstack())


if __name__ == "__main__":
    main()
