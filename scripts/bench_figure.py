"""Figure and summary table of the synthetic benchmark (results/benchmark/*.csv) -> figures/benchmark.png,
results/benchmark/summary.json

python -m scripts.bench_figure
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NAVY, RED, GREY = "#1f3a68", "#e4002b", "#8c8c8c"


def main():
    C = pd.read_csv("results/benchmark/cases.csv"); D = pd.read_csv("results/benchmark/defects.csv")
    E = pd.read_csv("results/benchmark/evans.csv")
    if "error" in C:
        C = C[C.error.isna()]
    D = D[D.inside]
    D["contrast"] = 1 - np.minimum(D.true_ratio_down, D.true_ratio_up)      # strongest conduction suppression
    bins = [0, 0.1, 0.2, 0.3, 0.5, 1.0]
    D["bin"] = pd.cut(D.contrast, bins)
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
    for m, col, lab in (("ours", NAVY, "ours (|corr|)"), ("plain_corr", RED, "plain correlation drift")):
        g = D[D.method == m].groupby("bin", observed=False).found
        x = np.arange(len(bins) - 1)
        ax[0].errorbar(x + (0.08 if m != "ours" else -0.08), g.mean(), yerr=np.sqrt(g.mean() * (1 - g.mean()) / g.count().clip(1)),
                       fmt="o-", color=col, label=lab, capsize=3)
    ax[0].set_xticks(np.arange(len(bins) - 1), [f"{a:.1f}-{b:.1f}" for a, b in zip(bins[:-1], bins[1:])])
    ax[0].set_xlabel("true conduction suppression (1 - ratio)"); ax[0].set_ylabel("recall"); ax[0].set_ylim(-0.05, 1.05)
    ax[0].legend(frameon=False, fontsize=8); ax[0].set_title("defects found (inside common area)", fontsize=10)
    for j, (m, col) in enumerate((("ours", NAVY), ("plain_corr", RED))):
        c = C[C.method == m]
        ax[1].boxplot([c.drift_rmse_meas_px.dropna(), c.drift_rmse_all_px.dropna()], positions=[j * 3, j * 3 + 1], widths=0.7,
                      patch_artist=True, boxprops=dict(facecolor=col, alpha=0.35), medianprops=dict(color=col))
    ax[1].set_xticks([0, 1, 3, 4], ["ours\nmeasured", "ours\nall", "plain\nmeasured", "plain\nall"]); ax[1].set_yscale("log")
    ax[1].set_ylabel("drift error, RMS (px)"); ax[1].set_title("drift vs truth (0.336 nm/px)", fontsize=10)
    o = pd.concat([D[D.method == "ours"].diff_rmse_gap_pA_down, D[D.method == "ours"].diff_rmse_gap_pA_up]).dropna()
    e = pd.concat([E.diff_rmse_gap_pA_down, E.diff_rmse_gap_pA_up]).dropna() if "diff_rmse_gap_pA_down" in E else pd.Series(dtype=float)
    ax[2].boxplot([o, e], tick_labels=["ours\n(GP, tracked core)", "data owners'\n(Gaussian + poly-5)"], patch_artist=True,
                  boxprops=dict(facecolor=GREY, alpha=0.35))
    ax[2].set_yscale("log"); ax[2].set_ylabel("defect - background error, RMS (pA)"); ax[2].set_title("I-V error, |V| <= 1 V", fontsize=10)
    cov = pd.concat([D[D.method == "ours"].band_cover_down, D[D.method == "ours"].band_cover_up]).dropna()
    ax[3].hist(cov, bins=np.linspace(0, 1, 21), color=NAVY, alpha=0.7); ax[3].axvline(0.95, color=RED, ls="--")
    ax[3].set_xlabel("fraction of 41 biases inside the 95 % band"); ax[3].set_title("band coverage of the true defect current", fontsize=10)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig("figures/benchmark.png", dpi=150)
    ours, pl = C[C.method == "ours"], C[C.method == "plain_corr"]
    Do, Dp = D[D.method == "ours"], D[D.method == "plain_corr"]
    strong = Do.contrast >= 0.2
    S = dict(n_cases=int(len(ours)), n_defects_inside=int(len(Do)),
             recall_ours=float(Do.found.mean()), recall_plain=float(Dp.found.mean()),
             recall_ours_contrast_ge_0p2=float(Do[strong].found.mean()), n_contrast_ge_0p2=int(strong.sum()),
             recall_ours_contrast_lt_0p1=float(Do[Do.contrast < 0.1].found.mean()) if (Do.contrast < 0.1).any() else None,
             defect_class_rate_of_found=float(Do[Do.found].found_as_defect.mean()),
             false_regions_per_case_ours=float(ours.n_fp.mean()), false_defect_class_per_case_ours=float(ours.n_fp_defect.mean()),
             false_regions_per_case_plain=float(pl.n_fp.mean()),
             precision_ours=float(Do.found.sum() / max(ours.n_reported.sum(), 1)),
             cases_without_defects=int((ours.n_true == 0).sum()), fp_in_empty_cases=int(ours[ours.n_true == 0].n_fp.sum()),
             drift_rmse_measured_px_median_ours=float(ours.drift_rmse_meas_px.median()), drift_rmse_all_px_median_ours=float(ours.drift_rmse_all_px.median()),
             drift_rmse_all_px_median_plain=float(pl.drift_rmse_all_px.median()), n_measured_median_ours=float(ours.n_measured.median()),
             n_measured_median_plain=float(pl.n_measured.median()),
             iv_rmse_gap_pA_median_ours=float(o.median()), iv_rmse_gap_pA_median_evans=float(e.median()) if len(e) else None,
             evans_biases_with_value_mean=float(pd.concat([E.n_bias_down, E.n_bias_up]).mean()),
             band_coverage_median=float(cov.median()), band_coverage_mean=float(cov.mean()),
             ratio_abs_err_median=float(pd.concat([(Do.ratio_down - Do.true_ratio_down).abs(), (Do.ratio_up - Do.true_ratio_up).abs()]).median()),
             bright_found_rate_A_ge_5=float(pd.concat([Do[Do.A_pA >= 5].bright_found_down, Do[Do.A_pA >= 5].bright_found_up]).dropna().astype(bool).mean()),
             bright_found_rate_A_lt_2=float(pd.concat([Do[Do.A_pA < 2].bright_found_down, Do[Do.A_pA < 2].bright_found_up]).dropna().astype(bool).mean()) if (Do.A_pA < 2).any() else None,
             bright_centre_err_median_V=float(pd.concat([Do.bright_centre_err_down, Do.bright_centre_err_up]).median()))
    json.dump(S, open("results/benchmark/summary.json", "w"), indent=1)
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
