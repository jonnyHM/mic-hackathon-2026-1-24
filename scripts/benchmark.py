"""Synthetic benchmark with known truth for the 86 nm pipeline (the challenge has no official score).

Each case is a full 164-scan bias series (both sweeps, 2 scans x trace/retrace per bias) built to match the real data:
 - background I-V per sweep = the measured background curve (results/86nm/iv_points.csv);
 - per-scan pixel noise and line offsets = the values measured on the real scan with the same index
   (scripts/measure_noise.py); trace and retrace share line offsets, have independent pixel noise and a 0.6 px shift;
 - drift = the real drift track scaled by 0.5-1.5 per axis plus a random walk; scan times from the real files;
 - 0-5 defects, radius 1.5-5 nm, soft edge 0.5 nm. Defect current = background shifted by delta (0.02-0.3 V) above 0 V
   (lower conduction, like the real defects) plus a positive Gaussian bump (amplitude 0-10 pA at -0.6..-0.2 V, i.e. current closer to zero than the
   background there = a wider low-current window, sd
   0.08-0.15 V; real defects: about 6 pA at -0.35 V);
 - traps: a left-right conduction gradient (0-30 % at > +0.5 V) in half of the cases, and short bursts of shifted
   lines in 5 % of scans.
Ours, ours with plain (signed) correlation drift, and the data owners' Gaussian-fit analysis are scored on the same
cases.

python -m scripts.benchmark --cases 24 --workers 4      ->  results/benchmark/*.csv
"""
from __future__ import annotations

import argparse
import warnings
import contextlib
import io
import json
import os
import re
import shutil
import tempfile
from functools import partial
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.special import erfc

from cafm import pipeline as P, register as R
from cafm.io import Scan

RES = "results"
PX = 86.0 / 256          # nm per pixel, nominal 86 nm field (the real files give 0.3359)


def load_refs(res=RES):
    pts = pd.read_csv(f"{res}/86nm/iv_points.csv")
    bg = {k: pts[(pts.curve == "background") & (pts.sweep == s)].sort_values("bias_V") for k, s in enumerate(("down", "up"))}
    noise = pd.read_csv(f"{res}/benchmark/noise_86nm.csv")
    drift = pd.read_csv(f"{res}/86nm/drift.csv")
    summ = json.load(open(f"{res}/86nm/summary.json"))
    return bg, noise, drift, summ


def defect_curve(vs, bgv, bgI, d, k=0):
    """Defect current at biases vs for sweep k (background curve bgv, bgI).

    Above 0 V: background shifted by delta and scaled by m (conduction); below: background plus a Gaussian bump
    (positive = less negative current, i.e. a wider low-current window). Sweep k = 1 (up) may add ddelta / dVc (hysteresis between sweeps). Defaults reproduce the
    benchmark defects (m = 1, no hysteresis)."""
    delta = d["delta"] + (d.get("ddelta", 0.0) if k == 1 else 0.0)
    Vc = d["Vc"] + (d.get("dVc", 0.0) if k == 1 else 0.0)
    shifted = d.get("m", 1.0) * np.interp(vs - delta, bgv, bgI)
    base = np.where(vs > 0, shifted, np.interp(vs, bgv, bgI))
    return base + d["A"] * np.exp(-0.5 * ((vs - Vc) / d["w"]) ** 2)


CLASSES = {   # simulated defect types for the classifier (scripts/train_classifier.py): positive bump A (pA) at -0.6..-0.2 V,
    # onset shift delta (V), conduction factor m; every type also gets sweep hysteresis (ddelta, dVc)
    "wider gap + low conduction": dict(A=(3, 10), delta=(0.0, 0.3), m=(0.4, 1.0)),
    "low conduction only": dict(A=(0, 0), delta=(0.0, 0.3), m=(0.4, 1.0)),
    "high conduction": dict(A=(0, 0), delta=(-0.3, 0.0), m=(1.0, 1.6)),
    "wider gap only": dict(A=(3, 10), delta=(-0.01, 0.01), m=(0.95, 1.05)),
}


def make_case(seed, refs, n_def=None, drift_mode="real", c_inj=(0.0, 0.0), r_range=(1.5, 5.0), typed=False):
    """drift_mode="real": real track (contains its own bias-step pattern, see drift_separation); "smooth": a 6-knot
    spline through the real track (no step pattern). c_inj adds a displacement c * V (px/V, y and x)."""
    bg, noise, drift, summ = refs
    rng = np.random.default_rng(seed)
    px = summ["px_nm"]; H = W = 256
    n = len(noise)
    sweep = noise.sweep.values; bias = noise.bias_V.values
    # drift truth
    sc = rng.uniform(0.5, 1.5, 2)
    track = drift[["dy_px", "dx_px"]].values
    if drift_mode == "smooth":
        from scripts.drift_separation import spline_basis
        tt = drift.t_min.values; Bt = spline_basis(tt, 6)
        track = Bt @ np.linalg.lstsq(Bt, track, rcond=None)[0]
    off = track * sc + np.cumsum(rng.normal(0, 0.15 if drift_mode == "real" else 0.03, (n, 2)), 0)
    off = off + np.outer(bias, c_inj)
    tr = np.array([-0.5, -0.6])
    # defects (centres in field pixels), at least 12 nm apart
    n_def = int(rng.integers(0, 6)) if n_def is None else n_def
    defs = []
    while len(defs) < n_def:
        c = rng.uniform(15, 241, 2)
        if all(np.hypot(*(c - e["c"])) * px > 12 for e in defs):
            d = dict(c=c, r=rng.uniform(*r_range), delta=rng.uniform(0.02, 0.3), A=rng.uniform(0, 10),
                     Vc=rng.uniform(-0.6, -0.2), w=rng.uniform(0.08, 0.15))
            if typed:
                name = list(CLASSES)[rng.integers(len(CLASSES))]; spec = CLASSES[name]
                d.update(type=name, A=rng.uniform(*spec["A"]), delta=rng.uniform(*spec["delta"]), m=rng.uniform(*spec["m"]),
                         ddelta=rng.uniform(-0.05, 0.2), dVc=rng.uniform(-0.2, 0.05))
                if name == "low conduction only" and d["delta"] < 0.05 and d["m"] > 0.85:   # keep it a defect
                    d["m"] = rng.uniform(0.4, 0.85)
                if name == "high conduction" and d["delta"] > -0.05 and d["m"] < 1.15:
                    d["m"] = rng.uniform(1.15, 1.6)
            defs.append(d)
    grad = rng.uniform(0, 0.3) if rng.random() < 0.5 else 0.0
    yy, xx = np.mgrid[:H, :W].astype(float)
    scans = []
    for i in range(n):
        k, v = sweep[i], bias[i]
        bgv, bgI = bg[k].bias_V.values, bg[k].I_pA.values
        Ib = float(np.interp(v, bgv, bgI))

        def field(y, x):
            F = np.full(y.shape, Ib)
            for d in defs:
                rho = np.hypot(y - d["c"][0], x - d["c"][1]) * px
                f = 0.5 * erfc((rho - d["r"]) / (np.sqrt(2) * 0.5))
                F += f * (defect_curve(np.array([v]), bgv, bgI, d, k)[0] - Ib)
            if v > 0.5 and grad:
                F *= 1 + grad * (x / W - 0.5)
            return F
        rows = rng.normal(0, noise.line_sd_pA[i], H)[:, None]
        if rng.random() < 0.05:                       # burst of shifted lines
            r0 = rng.integers(0, H - 8); rows[r0:r0 + rng.integers(3, 8)] += 5 * noise.line_sd_pA[i] + 20
        T = field(yy - off[i, 0], xx - off[i, 1]) + rows + rng.normal(0, noise.pix_sd_pA[i], (H, W))
        Rr = field(yy - off[i, 0] - tr[0], xx - off[i, 1] - tr[1]) + rows + rng.normal(0, noise.pix_sd_pA[i], (H, W))
        scans.append(Scan(path=f"syn{seed}_{i:03d}.ibw", number=i, bias=float(v), scan_size=summ["scan_size_nm"] * 1e-9,
                          x_offset=0.0, y_offset=0.0, scan_down=i % 2, seconds=float(noise.t_s[i]), scan_rate=1.0,
                          data=dict(CurrentTrace=T * 1e-12, CurrentRetrace=Rr * 1e-12)))
    truth = dict(off=off, defs=defs, grad=grad, sweep=sweep, bias=bias)
    return scans, np.asarray(sweep), truth


def run_pipeline(scans, sweep, out, plain=False):
    """Run scripts.run_area on synthetic scans; plain=True uses signed correlation (no |corr|) for registration."""
    from scripts import run_area
    orig_load, orig_x = P.load_series, R.xcorr
    P.load_series = lambda root, area: (scans, sweep)
    if plain:
        R.xcorr = lambda a, b, max_shift=20, signed=False: orig_x(a, b, max_shift, signed=True)
    os.makedirs(out, exist_ok=True)
    shutil.copy(f"{RES}/band_calibration.json", out)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            run_area.main(["--data", "-", "--area", "86nm", "--out", out])
    finally:
        P.load_series, R.xcorr = orig_load, orig_x
    return os.path.join(out, "86nm")


def bright_runs(s):
    if not isinstance(s, str):
        return []
    return [(float(a), float(b)) for a, b in re.findall(r"([+-]?\d\.\d)\.\.([+-]?\d\.\d) V \(bright\)", s)]


def score_case(seed, truth, rd, refs, method):
    bg, *_ = refs
    dr = pd.read_csv(f"{rd}/drift.csv")
    summ = json.load(open(f"{rd}/summary.json"))
    est = dr[["dy_px", "dx_px"]].values
    c = (est - truth["off"]).mean(0)
    err = est - truth["off"] - c
    meas = dr.measured.values
    y0, y1, x0, x1 = summ["valid_box"]
    regs = pd.read_csv(f"{rd}/regions.csv") if os.path.getsize(f"{rd}/regions.csv") > 1 else pd.DataFrame()
    pts = pd.read_csv(f"{rd}/iv_points.csv"); gp = pd.read_csv(f"{rd}/iv_gp.csv")
    used = set(); drows = []
    for j, d in enumerate(truth["defs"]):
        p = d["c"] - c                          # position in the pipeline's aligned frame
        inside = (y0 <= p[0] < y1) and (x0 <= p[1] < x1)
        row = dict(case=seed, method=method, defect=j, r_nm=d["r"], delta_V=d["delta"], A_pA=d["A"], Vc=d["Vc"],
                   grad=truth["grad"], inside=inside, found=False, found_as_defect=False)
        for k, sw in enumerate(("down", "up")):
            bgv, bgI = bg[k].bias_V.values, bg[k].I_pA.values
            cond = bgv >= 1.0
            row[f"true_ratio_{sw}"] = float(np.mean(defect_curve(bgv[cond], bgv, bgI, d, k) / bgI[cond]))
        if len(regs):
            dist = np.hypot(regs.centre_y_px - p[0], regs.centre_x_px - p[1]) * PX
            cand = [(dd, ii) for ii, dd in enumerate(dist) if dd <= max(d["r"], 2.0) and ii not in used]
            if cand:
                _, ii = min(cand); used.add(ii); r = regs.iloc[ii]
                row.update(found=True, found_as_defect=r["class"] == "defect", pos_err_nm=float(min(cand)[0]))
                name = f"region{int(r.region)}"
                for k, sw in enumerate(("down", "up")):
                    bgv, bgI = bg[k].bias_V.values, bg[k].I_pA.values
                    row[f"ratio_{sw}"] = r[f"cond_ratio_{sw}"]
                    runs = bright_runs(r[f"midgap_{sw}"])
                    row[f"bright_found_{sw}"] = bool(runs)
                    if runs:
                        mid = [(a + b) / 2 for a, b in runs]
                        row[f"bright_centre_err_{sw}"] = float(min(abs(m - d["Vc"]) for m in mid))
                    q = pts[(pts.curve == name) & (pts.sweep == sw)].sort_values("bias_V")
                    b0 = pts[(pts.curve == "background") & (pts.sweep == sw)].sort_values("bias_V")
                    vs = q.bias_V.values
                    gfac = 1 + (truth["grad"] * (p[1] / 256 - 0.5) if truth["grad"] else 0) * (vs > 0.5)
                    tI = defect_curve(vs, bgv, bgI, d, k) * gfac
                    tdiff = defect_curve(vs, bgv, bgI, d, k) - np.interp(vs, bgv, bgI)
                    gap = np.abs(vs) <= 1.0
                    row[f"diff_rmse_gap_pA_{sw}"] = float(np.sqrt(np.mean(((q.I_pA.values - b0.I_pA.values) - tdiff)[gap] ** 2)))
                    g = gp[(gp.curve == name) & (gp.sweep == sw)].set_index(gp[(gp.curve == name) & (gp.sweep == sw)].bias_V.round(3))
                    lo, hi = g.I_lo.reindex(np.round(vs, 3)).values, g.I_hi.reindex(np.round(vs, 3)).values
                    row[f"band_cover_{sw}"] = float(np.mean((tI >= lo) & (tI <= hi)))
                    # a "point" mean over the core is what the band describes; truth = full defect current
        drows.append(row)
    n_fp = (len(regs) - len(used)) if len(regs) else 0
    n_fp_def = int(sum(1 for ii in range(len(regs)) if ii not in used and regs.iloc[ii]["class"] == "defect")) if len(regs) else 0
    crow = dict(case=seed, method=method, n_true=len(truth["defs"]), n_true_inside=sum(r["inside"] for r in drows),
                n_reported=len(regs), n_fp=n_fp, n_fp_defect=n_fp_def,
                drift_rmse_meas_px=float(np.sqrt(np.mean(err[meas] ** 2))) if meas.any() else np.nan,
                drift_rmse_gp_px=float(np.sqrt(np.mean(err[~meas] ** 2))) if (~meas).any() else np.nan,
                drift_rmse_all_px=float(np.sqrt(np.mean(err ** 2))), drift_max_px=float(np.abs(err).max()),
                n_measured=int(meas.sum()), grad=truth["grad"])
    return crow, drows


def evans_case(seed, scans, sweep, truth, refs):
    """Data owners' analysis: per scan a 2D Gaussian + plane at the true defect position, poly-5 I-V."""
    from scripts.baseline_evans import fit_defect
    bg, *_ = refs
    rows = []
    off = truth["off"]
    ims = [0.5 * (s.data["CurrentTrace"] + s.data["CurrentRetrace"]) * 1e12 for s in scans]
    ims = [im - np.median(im, axis=1, keepdims=True) for im in ims]
    for j, d in enumerate(truth["defs"]):
        s0 = max(2.0, d["r"] / PX / 1.5); half = int(min(60, 3 * s0 + 10))
        amp = {0: {}, 1: {}}
        for i, s in enumerate(scans):
            cy, cx = d["c"] + off[i]
            if not (half / 2 < cy < 256 - half / 2 and half / 2 < cx < 256 - half / 2):
                continue
            p, rs = fit_defect(ims[i], cy, cx, half, s0)
            if (p is not None and np.hypot(p[1] - cx, p[2] - cy) * PX < 2.0 and abs(p[0]) > 3 * rs and 0.5 < abs(p[3]) < 3 * half):
                amp[sweep[i]].setdefault(round(s.bias, 2), []).append(p[0])
        row = dict(case=seed, method="evans", defect=j, r_nm=d["r"], delta_V=d["delta"], A_pA=d["A"], Vc=d["Vc"])
        for k, sw in enumerate(("down", "up")):
            bgv, bgI = bg[k].bias_V.values, bg[k].I_pA.values
            row[f"n_bias_{sw}"] = len(amp[k])
            if len(amp[k]) >= 6:
                v = np.array(sorted(amp[k])); a = np.array([np.mean(amp[k][x]) for x in v])
                # scored only where their fit gave a value (no extrapolation), |V| <= 1 V
                gap = np.abs(v) <= 1.0
                tdiff = defect_curve(v, bgv, bgI, d, k) - np.interp(v, bgv, bgI)
                row[f"n_gap_{sw}"] = int(gap.sum())
                if gap.any():
                    row[f"diff_rmse_gap_pA_{sw}"] = float(np.sqrt(np.mean((np.polyval(np.polyfit(v, a, 5), v) - tdiff)[gap] ** 2)))
        rows.append(row)
    return rows


def one(seed, refs, outroot):
    warnings.filterwarnings("ignore")
    try:
        return _one(seed, refs, outroot)
    except Exception as e:                       # a crash is a result too: record it
        import traceback
        return [dict(case=seed, method="ours", error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-800:])], [], []


def _one(seed, refs, outroot):
    scans, sweep, truth = make_case(seed, refs)
    cr, dr = [], []
    for method, plain in (("ours", False), ("plain_corr", True)):
        rd = run_pipeline(scans, sweep, os.path.join(outroot, f"c{seed}_{method}"), plain=plain)
        c, d = score_case(seed, truth, rd, refs, method)
        cr.append(c); dr += d
        if method == "ours":
            pd.to_pickle(dict(truth=truth), os.path.join(outroot, f"c{seed}_truth.pkl"))
    ev = evans_case(seed, scans, sweep, truth, refs)
    return cr, dr, ev


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=24); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed0", type=int, default=5000); ap.add_argument("--keep", default=None,
                    help="folder for per-case pipeline outputs (default: temporary)")
    a = ap.parse_args(argv)
    refs = load_refs()
    outroot = a.keep or tempfile.mkdtemp(prefix="cafm_bench_")
    seeds = list(range(a.seed0, a.seed0 + a.cases))
    with Pool(a.workers) as pool:
        res = pool.map(partial(one, refs=refs, outroot=outroot), seeds)
    C = pd.DataFrame([c for r in res for c in r[0]]); D = pd.DataFrame([d for r in res for d in r[1]])
    E = pd.DataFrame([e for r in res for e in r[2]])
    os.makedirs(f"{RES}/benchmark", exist_ok=True)
    C.to_csv(f"{RES}/benchmark/cases.csv", index=False); D.to_csv(f"{RES}/benchmark/defects.csv", index=False)
    E.to_csv(f"{RES}/benchmark/evans.csv", index=False)
    print("outputs in", outroot)


if __name__ == "__main__":
    main()
