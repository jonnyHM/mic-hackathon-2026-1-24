"""Does denoising the images before cross-correlation improve drift registration?

Denoisers (registration only; the analysed cube is unchanged): none (the difference-of-Gaussians band alone),
non-local means (skimage, h = 0.8 x estimated noise sd, 5 px patches) and total-variation (Chambolle, weight
= 1 x noise sd). Scored on (1) the real 86 nm series: number of scans whose drift is measured; (2) synthetic series
with known drift (scripts/benchmark.make_case), including the 6 faint-defect seeds where registration failed:
RMS error vs truth over all scans; (3) Height of the real 86 nm series: pair correlation peaks and agreement of a
topography-only registration with the current drift.

python -m scripts.denoise_test --data data/raw  ->  results/benchmark/denoise_test.csv, results/86nm/denoise_topo.json
"""
from __future__ import annotations

import argparse
import json
import warnings

import numpy as np
import pandas as pd
from skimage.restoration import denoise_nl_means, denoise_tv_chambolle


def estimate_sigma(im):
    d = np.diff(im, axis=1).ravel()
    return 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)

from cafm import pipeline as P, register as R

warnings.filterwarnings("ignore")


def nlm(im):
    s = float(estimate_sigma(im)); sc = np.abs(im).max() + 1e-30
    return denoise_nl_means(im / sc, h=0.8 * s / sc, sigma=s / sc, patch_size=5, patch_distance=6, fast_mode=True) * sc


def tv(im):
    s = float(estimate_sigma(im)); sc = np.abs(im).max() + 1e-30
    return denoise_tv_chambolle(im / sc, weight=s / sc) * sc


DEN = {"none": None, "nlm": nlm, "tv": tv}


def drift_err(off, truth):
    e = off - truth; e = e - e.mean(0)
    return float(np.sqrt((e ** 2).mean()))


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data/raw")
    a = ap.parse_args(argv)
    from scripts import benchmark as B
    refs = B.load_refs()
    rows = []
    real, sw = P.load_series(a.data, "86nm")
    cur = pd.read_csv("results/86nm/drift.csv")[["dy_px", "dx_px"]].values
    seeds = [5003, 5010, 5013, 5016, 5017, 5021, 5001, 5006]      # first 6: registration failed in the benchmark
    cases = {s: B.make_case(s, refs) for s in seeds}
    for name, f in DEN.items():
        P.DENOISE = f
        reg = P.register_series(real, "86nm")
        rows.append(dict(denoiser=name, data="real_86nm", n_measured=int(reg["connected"].sum()),
                         diff_to_current_reg_px=drift_err(reg["offset"], cur)))
        for s, (sc, swp, t) in cases.items():
            reg = P.register_series(sc, "86nm")
            rows.append(dict(denoiser=name, data=f"synthetic_{s}", faint=s in seeds[:6], n_measured=int(reg["connected"].sum()),
                             drift_rmse_px=drift_err(reg["offset"], t["off"])))
        print(pd.DataFrame(rows[-len(cases) - 1:]).round(2).to_string())
    P.DENOISE = None
    pd.DataFrame(rows).to_csv("results/benchmark/denoise_test.csv", index=False)
    # topography: Height, line-flattened, pair peaks on 40 scans spread over time
    from scripts.topo_drift import flatten_lines
    idx = np.linspace(0, len(real) - 1, 40).astype(int)
    out = {}
    for name, f in DEN.items():
        F = {}
        for i in idx:
            im = flatten_lines(0.5 * (real[i].data["HeightTrace"] + real[i].data["HeightRetrace"]))
            F[i] = R.dog(f(im) if f else im, *P.DOG["86nm"])
        pk, d_topo, d_cur = [], [], []
        for u in range(len(idx)):
            for v in range(u + 1, len(idx)):
                i, j = idx[u], idx[v]
                dy, dx, p, _ = R.xcorr(F[i], F[j], 60, signed=True)
                pk.append(p); d_topo.append((dy, dx)); d_cur.append(cur[j] - cur[i])
        d_topo, d_cur = np.array(d_topo), np.array(d_cur)
        out[name] = dict(peak_median=float(np.median(pk)), peak_max=float(np.max(pk)),
                         corr_pair_shift_y=float(np.corrcoef(d_topo[:, 0], d_cur[:, 0])[0, 1]),
                         corr_pair_shift_x=float(np.corrcoef(d_topo[:, 1], d_cur[:, 1])[0, 1]))
        print("Height", name, out[name])
    json.dump(out, open("results/86nm/denoise_topo.json", "w"), indent=1)


if __name__ == "__main__":
    main()
