"""Metrics for the attack-forensics run (CPU).  Writes results/metrics.json and prints tables."""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
METHODS = [("N", "N 7s random"), ("Nk", "N 7s nearest"), ("O", "O 1s random"), ("Ok", "O 1s nearest"), ("C", "C mean, r = eps"),
           ("grad", "Gradient"), ("sg", "SmoothGrad"), ("gxi", "Grad x Input"), ("ig0", "IG black"),
           ("igmu", "IG mean-1"), ("eg", "Expected Grad."), ("ig2", "IG2")]


def cos(a, b):
    a, b = a.reshape(len(a), -1), b.reshape(len(b), -1)
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)


def auroc(pos, neg):
    """P(score_pos > score_neg)."""
    s = np.concatenate([pos, neg]); r = s.argsort().argsort() + 1
    return (r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def maps(D, tag, key):
    if key == "C":
        return D[f"adv_C{float(D['EPS'])}_mean"] if tag == "adv" else None
    if key in ("N", "Nk", "O", "Ok"):
        return D[f"{tag}_{key}_mean"]
    return D[f"{tag}_{key}"]


def analyse(atk):
    D = np.load(os.path.join(HERE, "results", f"attack_{atk}.npz"))
    n = len(D["x_adv"])
    orc = D["oracle"]
    out = {"n": n, "success": float(D["success"]), "f_adv_median": float(np.median(D["f_adv"])),
           "f_cln_median": float(np.median(D["f_cln"])), "compl_err_max": float(D["compl_err"].max()),
           "methods": {}}
    pm = np.zeros((28, 28), bool)
    if atk == "patch":
        r0, c0, k = D["PATCH"]; pm[r0:r0 + k, c0:c0 + k] = True
    print(f"\n===== {atk}: n={n}, success {out['success']:.2f}, f(x_adv) median {out['f_adv_median']:.2f}, "
          f"f(x_clean) median {out['f_cln_median']:.2f}, max completeness err {out['compl_err_max']:.2f}")
    print(f"{'method':16s} {'loc cos':>8s} {'stab cos':>9s} {'patch share':>12s} {'total(adv)':>11s}")
    for key, name in METHODS:
        a = maps(D, "adv", key)
        c = maps(D, "cln", key)
        loc = cos(a, orc)
        stab = cos(a, c) if c is not None else np.full(n, np.nan)
        share = np.abs(a)[:, pm].sum(1) / np.abs(a).reshape(n, -1).sum(1) if atk == "patch" else np.full(n, np.nan)
        tot = a.reshape(n, -1).sum(1)
        out["methods"][key] = dict(name=name, loc=float(loc.mean()), loc_sd=float(loc.std()),
                                   stab=float(np.nanmean(stab)), share=float(np.nanmean(share)), total=float(tot.mean()))
        print(f"{name:16s} {loc.mean():8.2f} {np.nanmean(stab):9.2f} {np.nanmean(share):12.2f} {tot.mean():11.2f}")
    if atk == "patch":
        print(f"oracle patch share {np.abs(orc)[:, pm].sum(1).mean() / np.abs(orc).reshape(n, -1).sum(1).mean():.2f}")
    # ---- fragility / detection: adversarial 7s vs genuine 7s
    R = list(D["R_C"])
    ba, bg = D["box_adv"], D["box_gen7"]          # cols: f, mean f at each r, |grad|, |SG|
    det = {"margin f(x) (low = adv)": auroc(-ba[:, 0], -bg[:, 0]),
           "|gradient|": auroc(ba[:, -2], bg[:, -2]), "|SmoothGrad|": auroc(ba[:, -1], bg[:, -1])}
    for j, r in enumerate(R):
        det[f"C drop, r={r:g}"] = auroc(ba[:, 0] - ba[:, 1 + j], bg[:, 0] - bg[:, 1 + j])
        det[f"C rel. drop, r={r:g}"] = auroc((ba[:, 0] - ba[:, 1 + j]) / np.abs(ba[:, 0]),
                                             (bg[:, 0] - bg[:, 1 + j]) / np.abs(bg[:, 0]))
    G = np.load(os.path.join(HERE, "results", "genuine7_N.npz"))
    for fam in ("N", "Nk"):
        nrm_a = np.linalg.norm(D[f"adv_{fam}_mean"].reshape(n, -1), axis=1)
        nrm_g = np.linalg.norm(G[f"{fam}_mean"].reshape(len(G["x"]), -1), axis=1)
        det[f"{fam}: |mean attribution|"] = auroc(nrm_a, nrm_g)
        det[f"{fam}: total (f(x)-E f(b)), low=adv"] = auroc(-D[f"adv_{fam}_tot"].mean(1), -G[f"{fam}_tot"].mean(1))
    out["detect"] = det
    out["box_curve_adv"] = [float(np.median(ba[:, 1 + j])) for j in range(len(R))]
    out["box_curve_gen"] = [float(np.median(bg[:, 1 + j])) for j in range(len(R))]
    out["flip_back_adv"] = [float(np.mean(ba[:, 1 + j] < 0)) for j in range(len(R))]
    print("detection AUROC (adversarial 7 vs genuine 7):")
    for k, v in det.items():
        print(f"   {k:24s} {v:.3f}")
    print("median box-mean f vs r  adv:", np.round(out["box_curve_adv"], 2), " genuine:", np.round(out["box_curve_gen"], 2))
    # C leverage: std per unit move, total over pixels
    out["C_std_unit"] = [float(np.sqrt((D[f"adv_C{r}_std"] ** 2).sum((1, 2))).mean() / (r / np.sqrt(3))) for r in R]
    out["C_mean_tot"] = [float(D[f"adv_C{r}_tot"].mean()) for r in R]
    print("C: mean total attribution (= f(x) - E f(b)) per r:", np.round(out["C_mean_tot"], 2))
    # N / O totals and spread
    for fam in ("N", "Nk", "O", "Ok"):
        t = D[f"adv_{fam}_tot"]
        out[f"tot_{fam}"] = [float(t.mean()), float(t.std(1).mean())]
    print("totals (mean, within-image sd):", {k: np.round(out[f"tot_{k}"], 2).tolist() for k in ("N", "Nk", "O", "Ok")})
    return out


res = {atk: analyse(atk) for atk in ("pgd", "patch")}
json.dump(res, open(os.path.join(HERE, "results", "metrics.json"), "w"), indent=1)
