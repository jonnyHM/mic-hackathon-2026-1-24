"""Trained defect classifier: simulated training data, held-out simulated test, applied to the real regions.

Three real defects are too few to train on. So the classes are defined by physics in the simulator
(scripts/benchmark.CLASSES) and the classifier learns them from full synthetic bias series that went through the
same pipeline as the real data (registration, detection, masks, I-V):
  - wider gap + low conduction : current 3-10 pA closer to zero at -0.6..-0.2 V (wider low-current window) and lower current at +V
  - low conduction only        : lower current at +V (conduction onset shifted up 0.05-0.3 V), nothing in the gap
  - high conduction            : onset shifted down 0.05-0.3 V
  - wider gap only             : wider low-current window at negative bias, conduction at +V unchanged
  - no defect                  : regions the detector reported where nothing was planted
Simulated defects also differ between the two sweeps (onset and bump position, as in the real data).\nFeatures per region (both sweeps, 8 numbers, all from the region and background I-V and their standard errors):
  log conduction ratio (+1..+2 V); arcsinh of the largest and smallest z of (region - background) at -0.8..0 V; smallest and largest
  z at +0.1..+0.6 V (onset).
Model: logistic regression on standardised features (interpretable, calibrated probabilities), compared with
gradient boosting. Split by series: 70 % train, 30 % test. "unknown" if the top probability is below 0.6 or the
region lies outside the training data (Mahalanobis distance to the nearest class above that class's 99th percentile\nof leave-one-out distances).

python -m scripts.train_classifier --series 48 --workers 4   ->  results/classifier/*, models/defect_classifier.pkl
"""
from __future__ import annotations

import argparse
import json
import os
import warnings
from functools import partial
from multiprocessing import Pool

import numpy as np
import pandas as pd

from scripts import benchmark as B

FEATS = [f"{n}_{sw}" for sw in ("down", "up") for n in ("log_cond", "gap_zmax", "gap_zmin", "onset_zmin", "onset_zmax")]


def region_features(rd, region):
    pts = pd.read_csv(f"{rd}/iv_points.csv")
    f = {}
    for sw in ("down", "up"):
        q = pts[(pts.curve == f"region{region}") & (pts.sweep == sw)].sort_values("bias_V")
        b = pts[(pts.curve == "background") & (pts.sweep == sw)].sort_values("bias_V")
        v = q.bias_V.values
        z = (q.I_pA.values - b.I_pA.values) / np.sqrt(q.se_pA.values ** 2 + b.se_pA.values ** 2 + 1e-6)
        cond = v >= 1.0
        f[f"log_cond_{sw}"] = float(np.log(np.clip(np.mean(q.I_pA.values[cond] / b.I_pA.values[cond]), 0.05, 20)))
        g = (v >= -0.8) & (v <= 0.0); o = (v >= 0.1) & (v <= 0.6)
        f[f"gap_zmax_{sw}"] = float(np.arcsinh(z[g].max())); f[f"gap_zmin_{sw}"] = float(np.arcsinh(z[g].min()))
        f[f"onset_zmin_{sw}"] = float(np.arcsinh(z[o].min())); f[f"onset_zmax_{sw}"] = float(np.arcsinh(z[o].max()))
    return f


def one(seed, refs, outroot):
    warnings.filterwarnings("ignore")
    try:
        scans, sweep, truth = B.make_case(seed, refs, n_def=4, typed=True)
        rd = B.run_pipeline(scans, sweep, os.path.join(outroot, f"s{seed}"))
    except Exception as e:
        return [dict(series=seed, error=str(e))]
    regs = pd.read_csv(f"{rd}/regions.csv") if os.path.getsize(f"{rd}/regions.csv") > 1 else pd.DataFrame()
    dr = pd.read_csv(f"{rd}/drift.csv")
    c = (dr[["dy_px", "dx_px"]].values - truth["off"]).mean(0)
    rows, used = [], set()
    for d in truth["defs"]:
        if not len(regs):
            break
        p = d["c"] - c
        dist = np.hypot(regs.centre_y_px - p[0], regs.centre_x_px - p[1]) * B.PX
        cand = [(dd, ii) for ii, dd in enumerate(dist) if dd <= max(d["r"], 2.0) and ii not in used]
        if cand:
            _, ii = min(cand); used.add(ii)
            rows.append(dict(series=seed, region=int(regs.iloc[ii].region), label=d["type"], r_nm=d["r"], A=d["A"], delta=d["delta"],
                             **region_features(rd, int(regs.iloc[ii].region))))
    for ii in range(len(regs)):
        if ii not in used:
            rows.append(dict(series=seed, region=int(regs.iloc[ii].region), label="no defect", **region_features(rd, int(regs.iloc[ii].region))))
    return rows


class Classifier:
    def __init__(self, p_min=0.6, q_ood=99.0):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        self.m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
        self.p_min, self.q_ood = p_min, q_ood

    def fit(self, X, y):
        self.m.fit(X, y)
        Z = self.m[0].transform(X)
        self.stats = {}
        for k in np.unique(y):
            Zk = Z[y == k]; mu = Zk.mean(0); cov = np.cov(Zk.T) + 0.05 * np.eye(Z.shape[1])
            ic = np.linalg.inv(cov)
            # threshold from leave-one-out distances (in-sample distances are too small and would over-flag)
            d = []
            for i in range(len(Zk)):
                o = np.delete(Zk, i, 0); m_ = o.mean(0); ic_ = np.linalg.inv(np.cov(o.T) + 0.05 * np.eye(Z.shape[1]))
                d.append(np.sqrt((Zk[i] - m_) @ ic_ @ (Zk[i] - m_)))
            self.stats[k] = (mu, ic, np.percentile(d, self.q_ood))
        return self

    def predict(self, X):
        P = self.m.predict_proba(X); cls = self.m.classes_
        Z = self.m[0].transform(X)
        out, ood = [], []
        for i in range(len(X)):
            ratios = [np.sqrt((Z[i] - mu) @ ic @ (Z[i] - mu)) / thr for mu, ic, thr in self.stats.values()]
            o = min(ratios) > 1.0; ood.append(o)
            out.append("unknown" if (P[i].max() < self.p_min or o) else cls[P[i].argmax()])
        return np.array(out), P, np.array(ood)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", type=int, default=48); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed0", type=int, default=8000); ap.add_argument("--keep", default="/tmp/cls_series")
    ap.add_argument("--reuse", action="store_true", help="reuse results/classifier/features.csv")
    a = ap.parse_args(argv)
    os.makedirs("results/classifier", exist_ok=True); os.makedirs("models", exist_ok=True)
    if a.reuse:
        F = pd.read_csv("results/classifier/features.csv")
    else:
        refs = B.load_refs()
        with Pool(a.workers) as pool:
            res = pool.map(partial(one, refs=refs, outroot=a.keep), range(a.seed0, a.seed0 + a.series))
        F = pd.DataFrame([r for x in res for r in x]); F.to_csv("results/classifier/features.csv", index=False)
    F = F.dropna(subset=FEATS)
    series = np.sort(F.series.unique()); rng = np.random.default_rng(0)
    test_s = set(rng.choice(series, int(round(0.3 * len(series))), replace=False))
    te = F.series.isin(test_s).values
    X, y = F[FEATS].values, F.label.values
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    clf = Classifier().fit(X[~te], y[~te])
    pred, P, ood = clf.predict(X[te])
    raw = clf.m.predict(X[te])
    gb = HistGradientBoostingClassifier(max_depth=3, random_state=0).fit(X[~te], y[~te])
    labels = list(clf.m.classes_)
    known = pred != "unknown"
    summ = dict(n_series=int(len(series)), n_regions=int(len(F)), n_train=int((~te).sum()), n_test=int(te.sum()),
                class_counts=F.label.value_counts().to_dict(),
                test_accuracy_logreg=float(accuracy_score(y[te], raw)), test_macro_f1_logreg=float(f1_score(y[te], raw, average="macro")),
                test_accuracy_gboost=float(accuracy_score(y[te], gb.predict(X[te]))),
                test_macro_f1_gboost=float(f1_score(y[te], gb.predict(X[te]), average="macro")),
                test_unknown_rate=float((~known).mean()),
                test_accuracy_when_answered=float((pred[known] == y[te][known]).mean()) if known.any() else None,
                chance_accuracy=float(pd.Series(y[te]).value_counts(normalize=True).max()))
    cm = pd.DataFrame(confusion_matrix(y[te], raw, labels=labels), index=labels, columns=labels)
    cm.to_csv("results/classifier/confusion_test.csv")
    coef = pd.DataFrame(clf.m[1].coef_, index=labels, columns=FEATS); coef.to_csv("results/classifier/logreg_coefficients.csv")
    # final model on all simulated data, applied to the real regions
    final = Classifier().fit(X, y)
    pd.to_pickle(final, "models/defect_classifier.pkl")
    real = []
    for area in ("86nm", "10nm"):
        regs = pd.read_csv(f"results/{area}/regions.csv")
        for _, r in regs.iterrows():
            f = region_features(f"results/{area}", int(r.region))
            lab, Pr, o = final.predict(np.array([[f[k] for k in FEATS]]))
            real.append(dict(area=area, region=int(r.region), pipeline_class=r["class"], predicted=lab[0], out_of_distribution=bool(o[0]),
                             **{f"p_{k}": float(p) for k, p in zip(final.m.classes_, Pr[0])}, **f))
    R = pd.DataFrame(real); R.to_csv("results/classifier/real_predictions.csv", index=False)
    json.dump(summ, open("results/classifier/summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1)); print(cm); print(R[["area", "region", "pipeline_class", "predicted", "out_of_distribution"] + [c for c in R if c.startswith("p_")]].round(2).to_string())


if __name__ == "__main__":
    main()
