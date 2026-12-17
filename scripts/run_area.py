"""Full pipeline for one scan area: registration -> cube -> detection -> I-V/dI/dV -> features -> demo data.

python -m scripts.run_area --data data/raw --area 86nm
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from cafm import detect as Dt, iv as IV, pipeline as P, register as R


def S_bg(area):
    return area == "86nm"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/raw", help="folder with Dataset1..Dataset4 subfolders of .ibw files")
    ap.add_argument("--area", default="86nm", choices=list(P.SERIES))
    ap.add_argument("--out", default="results")
    ap.add_argument("--min-area-px", type=int, default=None, help="smallest region (px); default max(30 px, 0.3 nm2)")
    ap.add_argument("--gap-pA", type=float, default=25.0, help="background gap: |I_bg - I(0 V)| below this (pA)")
    a = ap.parse_args(argv)
    out = os.path.join(a.out, a.area); os.makedirs(out, exist_ok=True)
    t0 = time.time()
    scans, sweep = P.load_series(a.data, a.area)
    px_nm = scans[0].px_nm
    reg = P.register_series(scans, a.area)
    bias = np.round(np.array([s.bias for s in scans]), 2)
    pd.DataFrame(dict(file=[os.path.basename(s.path) for s in scans], sweep=np.where(sweep == 0, "down", "up"),
                      bias_V=bias, t_min=reg["t"] / 60, scan_down=[s.scan_down for s in scans],
                      tr_dy=reg["tr"][:, 0], tr_dx=reg["tr"][:, 1], tr_peak=reg["tr"][:, 2], tr_reliable=reg["tr_ok"],
                      measured=reg["connected"], dy_px=reg["offset"][:, 0], dx_px=reg["offset"][:, 1],
                      sd_y_px=reg["offset_sd"][:, 0], sd_x_px=reg["offset_sd"][:, 1])
                 ).to_csv(f"{out}/drift.csv", index=False)
    bt = {deg: P.drift_vs_bias_test(reg["t"], bias, reg["pos"], reg["connected"], deg).tolist() for deg in (3, 5, 7)}
    vs, cube, valid, box = P.build_cube(scans, sweep, reg)
    # registration sd per (sweep, bias)
    sd = np.zeros((2, len(vs)))
    for i in range(len(scans)):
        v = np.searchsorted(vs, bias[i]); sd[sweep[i], v] = max(sd[sweep[i], v], reg["offset_sd"][i].max())
    # detection
    smooth_px = max(1.0, 0.3 / px_nm)          # 0.3 nm: 1 px at 86 nm, ~8 px at 10 nm (averages out the lattice)
    # broad-gradient removal (8 nm) only where defects are much smaller than the field (86 nm); in the 10 nm
    # field one defect is ~4 nm across and a smooth background model would absorb it
    bg_sigma = 8.0 / px_nm if S_bg(a.area) else None
    C = Dt.contrast_cube(cube, valid, smooth=smooth_px, level="rows" if a.area == "86nm" else "plane", bg_sigma=bg_sigma)
    inf = Dt.informative_biases(C, valid)
    A = Dt.anomaly_map(C, valid, inf)
    min_area = a.min_area_px or max(30, int(0.3 / px_nm ** 2))
    split = 1.0 / px_nm if a.area == "86nm" else None   # split touching regions with separate peaks (1 nm smoothing)
    lab_cube, z = Dt.segment(A, valid, min_area=min_area, open_r=max(1, int(smooth_px / 2)), split_sigma=split)
    lab_img, best_img, best_img_score, zbest = Dt.segment_best_image(cube, valid, smooth=2 * smooth_px, min_area=min_area)
    iou = lambda p, q: float((p & q).sum() / max((p | q).sum(), 1))
    detector_iou = iou(lab_cube > 0, lab_img > 0)
    # 86 nm: the cube detector (uses all biases); 10 nm: one defect fills a third of the field, where the
    # best-image detector gives a cleaner outline. Both are run and their overlap is reported.
    lab = lab_cube if a.area == "86nm" else lab_img
    # held-out check: detect on one sweep only, test on the other sweep (permutation of the mask position)
    lab_by_sweep = []
    for k in range(2):
        if a.area == "86nm":
            u = np.zeros_like(inf); u[k] = inf[k] if inf[k].any() else True
            lk, _ = Dt.segment(Dt.anomaly_map(C, valid, u), valid, min_area=min_area, open_r=max(1, int(smooth_px / 2)), split_sigma=split)
        else:
            lk, *_ = Dt.segment_best_image(cube[k:k + 1], valid, smooth=2 * smooth_px, min_area=min_area)
        lab_by_sweep.append(lk)
    held = Dt.heldout_confirm(C, valid, lab_by_sweep, n_perm=2000)
    n_tests = sum(len(h) for h in held)
    held_rows = []
    for k, res in enumerate(held):
        for r_, T, p, n in res:
            mk = lab_by_sweep[k] == r_
            cy_, cx_ = ndi.center_of_mass(mk)
            held_rows.append(dict(detected_on=["down", "up"][k], tested_on=["up", "down"][k], region=r_,
                                  centre_x_nm=cx_ * px_nm, centre_y_nm=cy_ * px_nm, area_px=int(mk.sum()),
                                  T_max_mean_z=T, p_perm=p, n_null=n, n_tests=n_tests,
                                  confirmed=bool(p < 0.05 / max(n_tests, 1))))   # Bonferroni over all tested regions
    held_df = pd.DataFrame(held_rows, columns=["detected_on", "tested_on", "region", "centre_x_nm", "centre_y_nm", "area_px",
                                               "T_max_mean_z", "p_perm", "n_null", "n_tests", "confirmed"])
    held_df.to_csv(f"{out}/heldout_sweep_check.csv", index=False)
    conf_mask = np.zeros_like(valid)
    for k in range(2):
        for _, h in held_df[(held_df.detected_on == ["down", "up"][k]) & held_df.confirmed].iterrows():
            conf_mask |= lab_by_sweep[k] == h.region
    # keep combined-data regions that overlap a region confirmed on the held-out sweep; the rest are candidates
    # the 10 nm defect covers about a third of the field, so a mask moved elsewhere cannot avoid it: the
    # permutation test does not apply there and only the I-V check below is used
    if a.area == "86nm":
        keep = [r_ for r_ in range(1, lab.max() + 1) if (conf_mask & (lab == r_)).any()]
    else:
        keep = list(range(1, lab.max() + 1))
    # I-V check in each sweep separately: defect core minus background beyond 3 standard errors at >= 3 biases
    def iv_ok(r_):
        core_ = IV.core_mask(A, lab == r_)
        dm_, dse_, _ = IV.region_iv(cube, core_)
        return all((np.abs(dm_[k] - bg0[k]) > 3 * np.sqrt(dse_[k] ** 2 + bg0se[k] ** 2)).sum() >= 3 for k in range(2))
    bgm0 = valid & ~ndi.binary_dilation(lab > 0, iterations=10)
    bg0, bg0se, _ = IV.region_iv(cube, bgm0)
    keep = [r_ for r_ in keep if iv_ok(r_)]
    rejected = [r_ for r_ in range(1, lab.max() + 1) if r_ not in keep]
    rej_rows = []
    for r_ in rejected:
        mk = lab == r_; cy_, cx_ = ndi.center_of_mass(mk)
        rej_rows.append(dict(centre_x_nm=cx_ * px_nm, centre_y_nm=cy_ * px_nm, area_px=int(mk.sum()), peak_anomaly_z=float(z[mk].max())))
    pd.DataFrame(rej_rows).to_csv(f"{out}/rejected_candidates.csv", index=False)
    new = np.zeros_like(lab)
    for i_, r_ in enumerate(keep, 1):
        new[lab == r_] = i_
    lab = new
    best, best_score = Dt.best_contrast_image(cube, valid)
    # background and offset
    bgmask = valid & ~ndi.binary_dilation(lab > 0, iterations=10)
    bg, bgse, _ = IV.region_iv(cube, bgmask)
    offset = float(np.nanmean(bg[:, np.abs(vs) < 0.05]))
    curves, regions = {}, []
    cal_path = os.path.join(a.out, "band_calibration.json")  # written by scripts.calibrate_bands (fits the GP with band_scale 1)
    band_scale = json.load(open(cal_path))["band_scale"] if os.path.exists(cal_path) else 1.0
    bg_gp = [IV.gp_iv(vs, bg[k], bgse[k], band_scale=band_scale) for k in range(2)]
    gap = IV.gap_from_current(vs, bg[0], bg[1], offset, a.gap_pA)
    gaps = [gap, gap]
    gaps_sens = {thr: IV.gap_from_current(vs, bg[0], bg[1], offset, thr) for thr in (a.gap_pA / 2, a.gap_pA, a.gap_pA * 2)}
    fp, fp_hi, fp_lo = IV.contrast_fingerprint(C, lab, valid)
    curves["background"] = dict(mean=bg, se=bgse, gp=bg_gp, mask=bgmask)
    for r in range(1, lab.max() + 1):
        m = lab == r
        core = IV.core_mask(A, m)
        dm, dse, dreg = IV.region_iv(cube, core, sd)
        gps = [IV.gp_iv(vs, dm[k], dse[k], band_scale=band_scale) for k in range(2)]
        cy, cx = ndi.center_of_mass(core)
        row = dict(region=r, centre_y_px=cy, centre_x_px=cx, centre_y_nm=cy * px_nm, centre_x_nm=cx * px_nm,
                   area_px=int(m.sum()), core_area_px=int(core.sum()), core_area_nm2=core.sum() * px_nm ** 2,
                   peak_anomaly_z=float(z[m].max()))
        for k, nm in enumerate(["down", "up"]):
            diff = dm[k] - bg[k]; dse_ = np.sqrt(dse[k] ** 2 + bgse[k] ** 2)
            runs = [ru for ru in IV.runs_in(vs, fp[k, :, r - 1], (vs.min(), vs.max()))
                    if ru[1] >= gaps[k][0] and ru[0] <= gaps[k][1]]   # runs that overlap the background gap
            row[f"midgap_{nm}"] = "; ".join(f"{a_:+.1f}..{b_:+.1f} V ({'bright' if s > 0 else 'dark'})" for a_, b_, s in runs)
            row[f"fingerprint_{nm}"] = "".join({1: "+", -1: "-", 0: "."}[x] for x in fp[k, :, r - 1])
            cond = vs >= 1.0
            row[f"cond_ratio_{nm}"] = float(np.nanmean(dm[k][cond] / bg[k][cond]))
            row[f"I_minus2V_diff_pA_{nm}"] = float(diff[0])
            row[f"I_minus2V_diff_z_{nm}"] = float(diff[0] / dse_[0])
        regions.append(row)
        curves[f"region{r}"] = dict(mean=dm, se=dse, se_reg=dreg, gp=gps, mask=m, core=core)
    rdf = pd.DataFrame(regions)
    if len(rdf):
        # "defect": conduction-band current differs from background by >= 10 % in both sweeps; else a weak feature
        dev = np.minimum(np.abs(1 - rdf.cond_ratio_down), np.abs(1 - rdf.cond_ratio_up))
        rdf["class"] = np.where(dev >= 0.10, "defect", "weak feature")
    rdf.to_csv(f"{out}/regions.csv", index=False)
    # per-pixel physical features + GMM classes + difficulty
    F = IV.pixel_features(C, vs, cond_win=(1.0, 2.0), gap_win=(gaps[0][0], 0.0),
                          neg_win=(-2.0, -1.7))
    feats = F[valid]
    from sklearn.mixture import GaussianMixture
    rng = np.random.default_rng(0)
    sub = feats[rng.choice(len(feats), min(20000, len(feats)), replace=False)]
    gmm = GaussianMixture(4, covariance_type="full", random_state=0).fit(sub)
    post = gmm.predict_proba(feats)
    cls = np.full(valid.shape, -1); cls[valid] = post.argmax(1)
    ent = np.zeros(valid.shape); ent[valid] = -(post * np.log(post + 1e-12)).sum(1) / np.log(post.shape[1])
    # rows
    iv_rows = []
    for name, c in curves.items():
        for k, nm in enumerate(["down", "up"]):
            g, Iq, dq, _ = c["gp"][k]
            for i, v in enumerate(vs):
                iv_rows.append(dict(curve=name, sweep=nm, bias_V=v, I_pA=c["mean"][k, i], se_pA=c["se"][k, i]))
    pd.DataFrame(iv_rows).to_csv(f"{out}/iv_points.csv", index=False)
    gp_rows = []
    for name, c in curves.items():
        for k, nm in enumerate(["down", "up"]):
            g, Iq, dq, _ = c["gp"][k]
            for i in range(len(g)):
                gp_rows.append(dict(curve=name, sweep=nm, bias_V=g[i], I_med=Iq[0, i], I_lo=Iq[1, i], I_hi=Iq[2, i],
                                    dIdV_med=dq[0, i], dIdV_lo=dq[1, i], dIdV_hi=dq[2, i]))
    pd.DataFrame(gp_rows).to_csv(f"{out}/iv_gp.csv", index=False)
    summary = dict(area=a.area, n_scans=len(scans), px_nm=px_nm, scan_size_nm=scans[0].scan_size * 1e9,
                   tr_reliable=int(reg["tr_ok"].sum()), tr_median_px=np.median(reg["tr"][reg["tr_ok"], :2], 0).tolist() if reg["tr_ok"].any() else None,
                   measured_offsets=int(reg["connected"].sum()), drift_total_px=(reg["offset"][-1] - reg["offset"][0]).tolist(),
                   drift_total_nm=((reg["offset"][-1] - reg["offset"][0]) * px_nm).tolist(), duration_min=float(reg["t"][-1] / 60),
                   gp_sd_max_px=reg["gp_sd"][~reg["connected"]].max(0).tolist() if (~reg["connected"]).any() else [0, 0],
                   bias_shift_px_per_V_by_poly_degree=bt, valid_box=list(map(int, box)), offset_pA_at_0V=offset,
                   informative_down=vs[inf[0]].tolist(), informative_up=vs[inf[1]].tolist(),
                   best_contrast_image=dict(sweep=["down", "up"][best[0]], bias_V=float(vs[best[1]]), score=float(best_score)),
                   gap_down_V=list(gaps[0]), gap_up_V=list(gaps[1]), gap_pA=a.gap_pA,
                   gap_sensitivity={str(k): v for k, v in gaps_sens.items()}, band_scale=band_scale, n_regions=int(lab.max()), n_rejected_candidates=len(rejected),
                   detector_iou=detector_iou, best_image_detector=dict(sweep=["down", "up"][best_img[0]], bias_V=float(vs[best_img[1]])),
                   difficult_frac=float((ent[valid] > 0.5).mean()), runtime_s=time.time() - t0)
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1, default=float)
    np.savez_compressed(f"{out}/arrays.npz", fingerprint=fp, fp_hi=fp_hi, fp_lo=fp_lo, vs=vs, valid=valid, labels=lab, anomaly=A, anomaly_z=z,
                        mean=np.nanmean(cube, axis=2).astype(np.float32), C=C.astype(np.float32), F=F.astype(np.float32),
                        cls=cls, entropy=ent.astype(np.float32), offset=reg["offset"], offset_sd=reg["offset_sd"],
                        pos=reg["pos"], connected=reg["connected"], t=reg["t"], bias=bias, sweep=sweep,
                        gp_mean=reg["gp_mean"], gp_sd=reg["gp_sd"])
    print(json.dumps(summary, indent=1, default=float))
    print(rdf.to_string())
    return summary


if __name__ == "__main__":
    main()
