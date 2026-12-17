"""Figures for the README, summary and video from results/<area>/ (run scripts.run_area first)."""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NAVY, GREY, RED = "#1f3a68", "#888888", "#e4002b"
AREAS = ["86nm", "10nm"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def load(area, res="results"):
    return (np.load(f"{res}/{area}/arrays.npz"), json.load(open(f"{res}/{area}/summary.json")),
            pd.read_csv(f"{res}/{area}/regions.csv"), pd.read_csv(f"{res}/{area}/iv_points.csv"),
            pd.read_csv(f"{res}/{area}/iv_gp.csv"))


def fig_maps(out):
    fig, ax = plt.subplots(2, 3, figsize=(11, 7.4))
    for r, area in enumerate(AREAS):
        d, S, reg, _, _ = load(area)
        vs, M, lab, valid = d["vs"], d["mean"], d["labels"], d["valid"]
        ext = [0, S["scan_size_nm"], S["scan_size_nm"], 0]
        for c, (k, v, t) in enumerate([(0, 1.0, "+1.0 V"),
                                       (1, -0.4, "-0.4 V (in gap)"),
                                       (1, -2.0, "-2.0 V")]):
            i = int(np.argmin(np.abs(vs - v)))
            im = np.where(valid, M[k, i], np.nan)
            if area == "86nm":
                im = im - np.nanmedian(im, axis=1, keepdims=True)
            lo, hi = np.nanpercentile(im, [1, 99])
            ax[r, c].imshow(im, cmap="inferno", vmin=lo, vmax=hi, extent=ext)
            xs, ys = np.linspace(0, S["scan_size_nm"], lab.shape[1]), np.linspace(0, S["scan_size_nm"], lab.shape[0])
            for _, x in reg.iterrows():
                weak = x.get("class", "defect") == "weak feature"  # amber dashed: conduction within 10 % of background
                col = "#ffc440" if weak else "w"
                ax[r, c].contour(xs, ys, (lab == int(x.region)).astype(float), levels=[0.5], colors=col, linewidths=1,
                                 linestyles="--" if weak else "-")
                ax[r, c].text(x.centre_x_nm, x.centre_y_nm - S["scan_size_nm"] * 0.08, str(int(x.region)), color=col, ha="center", fontsize=11, weight="bold")
            ax[r, c].set_title(f"{S['scan_size_nm']:.0f} nm field, {['down', 'up'][k]} sweep, {t}", fontsize=9)
            ax[r, c].set_xlabel("nm")
    fig.suptitle("Drift-corrected current maps (mean of 2 scans x trace/retrace), regions outlined (white: defect, amber dashed: weak feature)")
    fig.tight_layout(); fig.savefig(f"{out}/maps.png", dpi=150); plt.close(fig)


def fig_iv(out):
    fig, ax = plt.subplots(2, 3, figsize=(13, 7.4))
    for r, area in enumerate(AREAS):
        d, S, reg, p, g = load(area)
        off = S["offset_pA_at_0V"]
        names = ["background"] + [f"region{int(x)}" for x in reg.region]
        cols = [GREY, NAVY, RED, "#2a9d8f", "#e9c46a"]
        for name, col in zip(names, cols):
            for sw, ls in [("down", "-"), ("up", "--")]:
                q = g[(g.curve == name) & (g.sweep == sw)]; pp = p[(p.curve == name) & (p.sweep == sw)]
                lab = (name.replace("region", "region ") if sw == "down" else None)
                ax[r, 0].plot(q.bias_V, q.I_med, ls, color=col, label=lab)
                if sw == "down":
                    ax[r, 0].fill_between(q.bias_V, q.I_lo, q.I_hi, color=col, alpha=0.2)
                ax[r, 0].errorbar(pp.bias_V, pp.I_pA, pp.se_pA, fmt="o", ms=2, color=col, alpha=0.6)
                ax[r, 1].plot(q.bias_V, q.dIdV_med, ls, color=col)
                if sw == "down":
                    ax[r, 1].fill_between(q.bias_V, q.dIdV_lo, q.dIdV_hi, color=col, alpha=0.2)
        ax[r, 0].set_yscale("symlog", linthresh=20); ax[r, 0].set_ylabel("I (pA)"); ax[r, 0].legend(fontsize=8)
        ax[r, 1].set_yscale("symlog", linthresh=50); ax[r, 1].set_ylabel("dI/dV (pA/V)")
        ax[r, 0].set_title(f"{S['scan_size_nm']:.0f} nm field: I-V (line: GP, band 95 %; solid down, dashed up sweep)", fontsize=9)
        ax[r, 1].set_title("dI/dV from GP posterior samples", fontsize=9)
        # fingerprint strip
        fp = d["fingerprint"]   # (2, V, R)
        R = fp.shape[2]
        strip = np.concatenate([fp[0].T, fp[1].T], axis=0)
        ax[r, 2].imshow(strip, cmap=matplotlib.colors.ListedColormap([NAVY, "#f2f2f2", RED]), vmin=-1, vmax=1, aspect="auto",
                        extent=[d["vs"][0] - 0.05, d["vs"][-1] + 0.05, 2 * R, 0])
        ax[r, 2].set_yticks(np.arange(2 * R) + 0.5, [f"region {i + 1} {sw}" for sw in ("down", "up") for i in range(R)], fontsize=8)
        g0, g1 = S["gap_down_V"]
        ax[r, 2].axvspan(g0 - 0.05, g1 + 0.05, color="k", alpha=0.08)
        ax[r, 2].set_title("red bright, navy dark vs background; grey = gap", fontsize=9)
        for a in ax[r]:
            a.set_xlabel("sample bias (V)")
    fig.tight_layout(); fig.savefig(f"{out}/iv.png", dpi=150); plt.close(fig)


def fig_drift(out):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for c, area in enumerate(AREAS):
        d, S, *_ = load(area)
        t = d["t"] / 60; px = S["px_nm"]
        for k, (col, nm) in enumerate([(NAVY, "y"), (GREY, "x")]):
            m, s = d["gp_mean"][:, k] * px, d["gp_sd"][:, k] * px
            ax[c].plot(t, m, color=col, label=f"{nm} (GP)"); ax[c].fill_between(t, m - 2 * s, m + 2 * s, color=col, alpha=0.2)
            ok = d["connected"]
            for sw, mk in [(0, "o"), (1, "s")]:
                sel = ok & (d["sweep"] == sw)
                ax[c].plot(t[sel], d["pos"][sel, k] * px, mk, ms=2.5, color=col, alpha=0.8)
        ax[c].set_title(f"{S['scan_size_nm']:.0f} nm field: {S['measured_offsets']} of {S['n_scans']} scans measured (dots), rest from GP", fontsize=9)
        ax[c].set_xlabel("time (min); down sweep then up sweep"); ax[c].set_ylabel("offset (nm)"); ax[c].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{out}/drift.png", dpi=150); plt.close(fig)


def fig_features(out):
    d, S, reg, *_ = load("86nm")
    F, lab, valid, ent = d["F"], d["labels"], d["valid"], d["entropy"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.4))
    x, y = F[..., 0][valid], F[..., 1][valid]
    ax[0].hist2d(x, y, bins=120, range=[[-10, 6], [-4, 8]], cmap="Greys", norm=matplotlib.colors.LogNorm())
    hard = (ent > 0.5)[valid]
    ax[0].scatter(x[hard], y[hard], s=1, color=RED, alpha=0.3, label="hard to assign (entropy > 0.5)")
    for r_, col in zip(range(1, lab.max() + 1), [NAVY, "#2a9d8f", "#e9c46a"]):
        m = (lab == r_)[valid]
        ax[0].scatter(x[m][::5], y[m][::5], s=2, color=col, label=f"region {r_}")
    ax[0].set_xlabel("contrast at +1 to +2 V (robust z)"); ax[0].set_ylabel("contrast in gap, negative half (robust z)")
    ax[0].legend(fontsize=7, markerscale=4); ax[0].set_title("86 nm field: every pixel in a 2D feature map", fontsize=9)
    ax[1].imshow(np.where(valid, ent, np.nan), cmap="magma", vmin=0, vmax=1, extent=[0, 86, 86, 0])
    ax[1].contour(np.linspace(0, 86, lab.shape[1]), np.linspace(0, 86, lab.shape[0]), lab, levels=[0.5], colors="c", linewidths=1)
    ax[1].set_title("where the mixture model is unsure (normalised entropy)", fontsize=9); ax[1].set_xlabel("nm")
    fig.tight_layout(); fig.savefig(f"{out}/feature_map.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True)
    fig_maps("figures"); fig_iv("figures"); fig_drift("figures"); fig_features("figures")
    print("figures/maps.png iv.png drift.png feature_map.png")
