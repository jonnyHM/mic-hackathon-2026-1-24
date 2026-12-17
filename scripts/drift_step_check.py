"""Null and recovery check of the bias-step drift test on synthetic series (smooth drift, injected c = 0 or 8 px/V in y).

python -m scripts.drift_step_check  ->  results/benchmark/drift_step_check.csv
"""
import sys, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from multiprocessing import Pool
from scripts import benchmark as B
from scripts.drift_separation import step_test
from cafm import pipeline as P
refs = B.load_refs()
def run(arg):
    seed, c = arg
    sc, sw, t = B.make_case(seed, refs, n_def=3, drift_mode="smooth", c_inj=(c, 0.0))
    reg = P.register_series(sc, "86nm")
    d = refs[2].copy()
    d["dy_px"], d["dx_px"] = reg["offset"][:, 0], reg["offset"][:, 1]; d["measured"] = reg["connected"]
    A, _ = step_test(d, n_boot=1000)
    dt = d.copy(); dt[["dy_px", "dx_px"]] = t["off"]; dt["measured"] = True; At, _ = step_test(dt, n_boot=200)
    if A.get("n", 0) < 10: return dict(seed=seed, c_inj=c, n=A.get("n", 0))
    return dict(seed=seed, c_inj=c, n=A["n"], cy=A["ddy"]["c_px_per_V"], cy_lo=A["ddy"]["c_ci"][0], cy_hi=A["ddy"]["c_ci"][1],
                cx=A["ddx"]["c_px_per_V"], cx_lo=A["ddx"]["c_ci"][0], cx_hi=A["ddx"]["c_ci"][1], cy_truth=At["ddy"]["c_px_per_V"])
if __name__ == "__main__":
    args = [(6000 + i, 0.0) for i in range(8)] + [(6100 + i, 8.0) for i in range(6)]
    with Pool(2) as p: r = pd.DataFrame(p.map(run, args))
    print(r.round(2).to_string()); r.to_csv("results/benchmark/drift_step_check.csv", index=False)
