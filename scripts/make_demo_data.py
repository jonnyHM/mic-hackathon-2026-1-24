"""Export results/<area>/ to demo/data_<area>.json for the interactive page (2x2 binned, integers)."""
from __future__ import annotations

import argparse
import base64
import json
import os

import numpy as np
import pandas as pd


def bin2(a):
    H, W = a.shape[-2:]
    return a[..., : H // 2 * 2, : W // 2 * 2].reshape(*a.shape[:-2], H // 2, 2, W // 2, 2).mean(axis=(-1, -3))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--area", default="86nm")
    ap.add_argument("--res", default="results")
    ap.add_argument("--out", default="demo")
    a = ap.parse_args(argv)
    d = np.load(f"{a.res}/{a.area}/arrays.npz")
    S = json.load(open(f"{a.res}/{a.area}/summary.json"))
    reg = pd.read_csv(f"{a.res}/{a.area}/regions.csv")
    cls_path = f"{a.res}/classifier/real_predictions.csv"
    if os.path.exists(cls_path):  # trained classifier output (scripts/train_classifier.py)
        cp = pd.read_csv(cls_path)
        cp = cp[cp.area == a.area]
        pcols = [c for c in cp.columns if c.startswith("p_")]
        for _, row in cp.iterrows():
            top = max(pcols, key=lambda c: row[c])
            m = reg.region == row.region
            reg.loc[m, "predicted"] = row.predicted
            reg.loc[m, "p_top"] = round(float(row[top]), 2)
            reg.loc[m, "top_class"] = top[2:]
            reg.loc[m, "out_of_distribution"] = bool(row.out_of_distribution)
    ivp = pd.read_csv(f"{a.res}/{a.area}/iv_points.csv")
    ivg = pd.read_csv(f"{a.res}/{a.area}/iv_gp.csv")
    valid = d["valid"]
    mean = np.where(valid, d["mean"], np.nan)
    mb = bin2(mean)                                      # (2, V, h, w) pA
    C = bin2(np.where(valid, d["C"], 0))
    lab = d["labels"][::2, ::2]
    vb = bin2(valid.astype(float)) > 0.99
    F = bin2(np.moveaxis(d["F"], -1, 0))
    ent = bin2(d["entropy"])
    A = bin2(d["anomaly"])
    h, w = vb.shape
    def q(x, s=1):  # int16, little-endian, base64; -32768 = missing
        a = np.nan_to_num(np.round(np.clip(np.asarray(x, float) * s, -32767, 32767)), nan=-32768).astype("<i2")
        return base64.b64encode(a.tobytes()).decode()
    curves = {}
    for c in ivg.curve.unique():
        curves[c] = {}
        for sw in ("down", "up"):
            g = ivg[(ivg.curve == c) & (ivg.sweep == sw)]
            p = ivp[(ivp.curve == c) & (ivp.sweep == sw)]
            curves[c][sw] = dict(V=g.bias_V.round(3).tolist(), I=g.I_med.round(2).tolist(), lo=g.I_lo.round(2).tolist(),
                                 hi=g.I_hi.round(2).tolist(), dI=g.dIdV_med.round(1).tolist(), dlo=g.dIdV_lo.round(1).tolist(),
                                 dhi=g.dIdV_hi.round(1).tolist(), pV=p.bias_V.tolist(), pI=p.I_pA.round(2).tolist(),
                                 pse=p.se_pA.round(2).tolist())
    out = dict(area=a.area, px_nm=S["px_nm"] * 2, size=[h, w], vs=d["vs"].round(2).tolist(), summary=S,
               regions=json.loads(reg.to_json(orient="records")),
               I=q(mb), labels=q(lab), valid=q(vb),
               F=q(np.clip(F, -30, 30), 100), entropy=q(ent, 1000), anomaly=q(A, 100), curves=curves,
               drift=dict(t=(d["t"] / 60).round(3).tolist(), y=d["offset"][:, 0].round(3).tolist(), x=d["offset"][:, 1].round(3).tolist(),
                          sy=d["offset_sd"][:, 0].round(3).tolist(), sx=d["offset_sd"][:, 1].round(3).tolist(),
                          gy=d["gp_mean"][:, 0].round(3).tolist(), gx=d["gp_mean"][:, 1].round(3).tolist(),
                          gsy=d["gp_sd"][:, 0].round(3).tolist(), gsx=d["gp_sd"][:, 1].round(3).tolist(),
                          measured=d["connected"].astype(int).tolist(), bias=d["bias"].round(2).tolist(), sweep=d["sweep"].astype(int).tolist()))
    json.dump(out, open(f"{a.out}/data_{a.area}.json", "w"), separators=(",", ":"))
    print("wrote", f"{a.out}/data_{a.area}.json")


if __name__ == "__main__":
    main()
