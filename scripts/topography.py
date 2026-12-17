"""Topography at the detected defects: drift-aligned mean of line-flattened Height, ZSensor and Deflection,
core minus surrounding ring, with a standard error from the spread over scans.

python -m scripts.topography --area 86nm
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from cafm import pipeline as P, register as R


def flatten(im):
    x = np.arange(im.shape[1]); out = np.empty_like(im)
    for i, r in enumerate(im):
        p = np.polyfit(x, r, 1); out[i] = r - np.polyval(p, x)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/raw"); ap.add_argument("--area", default="86nm"); ap.add_argument("--res", default="results")
    a = ap.parse_args(argv)
    d = np.load(f"{a.res}/{a.area}/arrays.npz")
    scans, sweep = P.load_series(a.data, a.area)
    lab, off = d["labels"], d["offset"]
    rows = []
    for ch in ("Height", "ZSensor", "Deflection"):
        per_scan = {r: [] for r in range(1, lab.max() + 1)}
        for i, s in enumerate(scans):
            im = 0.5 * (flatten(s.data[ch + "Trace"]) + flatten(s.data[ch + "Retrace"])) * 1e12   # pm
            im = R.shift_image(im, -off[i, 0], -off[i, 1], order=1)
            for r in per_scan:
                core = lab == r
                ring = ndi.binary_dilation(core, iterations=12) & ~ndi.binary_dilation(core, iterations=4)
                per_scan[r].append(im[core].mean() - im[ring].mean())
        for r, v in per_scan.items():
            v = np.array(v)
            rows.append(dict(channel=ch, region=r, core_minus_ring_pm=v.mean(), se_pm=v.std(ddof=1) / np.sqrt(len(v)),
                             sd_over_scans_pm=v.std(ddof=1), n_scans=len(v)))
    df = pd.DataFrame(rows)
    df.to_csv(f"{a.res}/{a.area}/topography.csv", index=False)
    print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
