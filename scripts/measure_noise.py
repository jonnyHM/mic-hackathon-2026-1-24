"""Per-scan noise statistics of the real current images, used to make synthetic benchmark data match them.

For each scan: pixel noise sd (trace minus aligned retrace, line medians removed, robust sd / sqrt 2), line-offset sd
(row medians of the trace/retrace mean minus their 15-line running median) and the image median current.
python -m scripts.measure_noise --data data/raw --area 86nm   ->  results/benchmark/noise_<area>.csv
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from cafm import pipeline as P, register as R


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/raw"); ap.add_argument("--area", default="86nm")
    ap.add_argument("--out", default="results/benchmark")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    scans, sweep = P.load_series(a.data, a.area)
    tr = pd.read_csv(f"results/{a.area}/drift.csv")
    rows = []
    for i, s in enumerate(scans):
        T = s.data["CurrentTrace"] * 1e12
        Rr = R.shift_image(s.data["CurrentRetrace"] * 1e12, -tr.tr_dy[i] if tr.tr_reliable[i] else 0,
                           -tr.tr_dx[i] if tr.tr_reliable[i] else 0)
        d = (T - Rr)[4:-4, 4:-4]
        d = d - np.median(d, axis=1, keepdims=True)
        pix = 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)
        m = 0.5 * (T + Rr)[4:-4, 4:-4]
        rm = np.median(m, axis=1)
        line = 1.4826 * np.median(np.abs(rm - ndi.median_filter(rm, 15, mode="nearest")))
        rows.append(dict(i=i, sweep=int(sweep[i]), bias_V=round(s.bias, 2), t_s=s.seconds, median_pA=float(np.median(m)),
                         pix_sd_pA=float(pix), line_sd_pA=float(line)))
    df = pd.DataFrame(rows); df.to_csv(f"{a.out}/noise_{a.area}.csv", index=False)
    print(df.groupby(pd.cut(df.bias_V, [-2.1, -1, -0.5, 0, 0.5, 1, 2.1]))[["median_pA", "pix_sd_pA", "line_sd_pA"]].median())


if __name__ == "__main__":
    main()
