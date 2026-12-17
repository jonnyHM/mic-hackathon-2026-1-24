"""Adaptive voltage sampling: summary, example and figure (planning tool, simulation only).

Same set-up as scripts/bench_improve.next_bias: for every planted defect of the synthetic benchmark and each sweep,
measure only B of the 41 biases (one scan each, noise = measured standard error of a real defect core x sqrt 2).
Strategies: evenly spaced, random, and "adaptive" (start with 5 evenly spaced biases, then repeatedly add the bias
where the Gaussian process posterior standard deviation is largest). Score: root-mean-square error of the Gaussian
process reconstruction against the true defect current over all 41 biases, in arcsinh(I / 10 pA) units.

python -m scripts.adaptive_sampling --keep DIR      (DIR from: python -m scripts.benchmark --keep DIR)
Writes results/benchmark/adaptive_summary.json, demo/adaptive.json and figures/adaptive_bias.png.
"""
from __future__ import annotations

import argparse
import glob
import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.bench_improve import fit_gp
from scripts.benchmark import defect_curve, load_refs

warnings.filterwarnings("ignore")
BUDGETS = (8, 12, 16, 20, 21)


def t(x):
    return np.arcsinh(x / 10.0)


def adaptive(v, obs, nse, B):
    sel = list(np.unique(np.round(np.linspace(0, len(v) - 1, 5)).astype(int)))
    while len(sel) < B:
        g = fit_gp(v[sel], t(obs[sel]), nse[sel])
        _, sd = g.predict(v[:, None], return_std=True)
        sd[sel] = -1
        sel.append(int(np.argmax(sd)))
    return sorted(sel)


def run(keep, seed=0):
    refs = load_refs(); bg = refs[0]
    pts = pd.read_csv("results/86nm/iv_points.csv")
    rng = np.random.default_rng(seed)
    rows, picks20, example = [], np.zeros(41), None
    for f in sorted(glob.glob(f"{keep}/c*_truth.pkl")):
        for d in pd.read_pickle(f)["truth"]["defs"]:
            for k, sw in enumerate(("down", "up")):
                v = bg[k].bias_V.values; I = defect_curve(v, v, bg[k].I_pA.values, d, k)
                se = pts[(pts.curve == "region2") & (pts.sweep == sw)].sort_values("bias_V").se_pA.values * np.sqrt(2)
                obs = I + rng.normal(0, se); nse = se / np.sqrt(100 + I ** 2)
                cid = len(rows) // (3 * len(BUDGETS))
                for B in BUDGETS:
                    P = {"even": list(np.unique(np.round(np.linspace(0, len(v) - 1, B)).astype(int))),
                         "random": sorted(rng.choice(len(v), B, replace=False)),
                         "adaptive": adaptive(v, obs, nse, B)}
                    for name, s in P.items():
                        g = fit_gp(v[s], t(obs[s]), nse[s])
                        rows.append(dict(curve=cid, budget=B, strategy=name,
                                         rmse=float(np.sqrt(np.mean((g.predict(v[:, None]) - t(I)) ** 2)))))
                    if B == 20:
                        picks20[P["adaptive"]] += 1
                        if example is None and sw == "up" and d["A"] > 5:
                            fits = {}
                            for name in ("even", "adaptive"):
                                g = fit_gp(v[P[name]], t(obs[P[name]]), nse[P[name]])
                                m, s_ = g.predict(v[:, None], return_std=True)
                                fits[name] = dict(idx=[int(i) for i in P[name]], mean=np.sinh(m).__mul__(10).round(2).tolist(),
                                                  lo=(10 * np.sinh(m - 1.96 * s_)).round(2).tolist(),
                                                  hi=(10 * np.sinh(m + 1.96 * s_)).round(2).tolist())
                            example = dict(V=v.round(2).tolist(), truth=I.round(2).tolist(), obs=obs.round(2).tolist(), fits=fits)
    return pd.DataFrame(rows), picks20, example, bg[0].bias_V.values


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--keep", required=True); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    df, picks20, ex, v = run(a.keep, a.seed)
    p = df.pivot_table(index=["budget", "curve"], columns="strategy", values="rmse")
    summ = dict(n_curves=int(p.loc[20].shape[0]), budgets=list(BUDGETS), per_budget={})
    for B in BUDGETS:
        g = p.loc[B]; r = g.adaptive / g.even
        summ["per_budget"][str(B)] = dict(
            median_even=float(g.even.median()), median_adaptive=float(g.adaptive.median()), median_random=float(g.random.median()),
            q25_even=float(g.even.quantile(.25)), q75_even=float(g.even.quantile(.75)),
            q25_adaptive=float(g.adaptive.quantile(.25)), q75_adaptive=float(g.adaptive.quantile(.75)),
            paired_median_ratio=float(r.median()), adaptive_better=int((r < 1).sum()))
    summ["pick_fraction_at_20"] = dict(V=v.round(2).tolist(), frac=(picks20 / summ["n_curves"]).round(3).tolist())
    summ["example_at_20"] = ex
    json.dump(summ, open("results/benchmark/adaptive_summary.json", "w"), indent=1)
    json.dump(summ, open("demo/adaptive.json", "w"), separators=(",", ":"))
    for B in BUDGETS:
        s = summ["per_budget"][str(B)]
        print(B, f"even {s['median_even']:.3f} adaptive {s['median_adaptive']:.3f} ratio {s['paired_median_ratio']:.2f} "
                 f"better {s['adaptive_better']}/{summ['n_curves']}")

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    Bs = list(BUDGETS[:-1])
    for name, c in (("even", "#888"), ("random", "#c9a227"), ("adaptive", "#1f3a68")):
        ax[0].plot(Bs, [summ["per_budget"][str(B)]["median_" + name] for B in Bs], "o-", color=c, label=name)
    ax[0].set(xlabel="voltages measured (of 41)", ylabel="median reconstruction error\n(arcsinh units)", xticks=Bs)
    ax[0].legend(frameon=False)
    ax[1].bar(v, picks20 / summ["n_curves"], width=0.08, color="#1f3a68")
    ax[1].set(xlabel="sample bias (V)", ylabel="share of curves choosing it", title="adaptive choice, 20 of 41")
    V = np.array(ex["V"])
    ax[2].plot(V, ex["truth"], "k-", lw=1, label="true defect current")
    for name, c in (("even", "#888"), ("adaptive", "#1f3a68")):
        f = ex["fits"][name]
        ax[2].plot(V, f["mean"], color=c, lw=1.5, label=f"{name} (20 voltages)")
        ax[2].plot(V[f["idx"]], np.array(ex["obs"])[f["idx"]], "o", ms=3, color=c)
    ax[2].set_yscale("symlog", linthresh=50); ax[2].set_yticks([-100, 0, 100, 1000]); ax[2].set_yticklabels(["-100", "0", "100", "1000"]); ax[2].set(xlabel="sample bias (V)", ylabel="I (pA)"); ax[2].legend(frameon=False, fontsize=8)
    for x in ax: x.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig("figures/adaptive_bias.png", dpi=160)


if __name__ == "__main__":
    main()
