"""Recall for small planted defects (radius 0.4-1.5 nm) at different minimum region sizes.

python -m scripts.bench_small --cases 8   ->  results/benchmark/small_defects.csv
"""
from __future__ import annotations

import argparse
import os
import warnings
from functools import partial
from multiprocessing import Pool

import pandas as pd

from scripts import benchmark as B


def one(seed, refs, sizes):
    warnings.filterwarnings("ignore")
    from scripts import run_area
    scans, sweep, truth = B.make_case(seed, refs, n_def=4, r_range=(0.4, 1.5))
    rows = []
    for m in sizes:
        out = f"/tmp/small/c{seed}_m{m}"
        orig = run_area.main
        run_area.main = lambda argv, _o=orig, _m=m: _o(argv + ["--min-area-px", str(_m)])
        try:
            rd = B.run_pipeline(scans, sweep, out)
        finally:
            run_area.main = orig
        c, d = B.score_case(seed, truth, rd, refs, f"min{m}")
        rows += [dict(x, min_area_px=m, n_fp=c["n_fp"], n_fp_defect=c["n_fp_defect"]) for x in d]
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--cases", type=int, default=8); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    refs = B.load_refs()
    with Pool(a.workers) as p:
        res = p.map(partial(one, refs=refs, sizes=(30, 10)), range(7000, 7000 + a.cases))
    D = pd.DataFrame([r for x in res for r in x]); D.to_csv("results/benchmark/small_defects.csv", index=False)
    D = D[D.inside]
    print(D.groupby(["min_area_px", pd.cut(D.r_nm, [0.4, 0.8, 1.1, 1.5])], observed=False).found.agg(["mean", "count"]))
    print(D.groupby("min_area_px")[["found", "found_as_defect"]].mean())
    print(D.drop_duplicates(["case", "min_area_px"]).groupby("min_area_px")[["n_fp", "n_fp_defect"]].sum())


if __name__ == "__main__":
    main()
