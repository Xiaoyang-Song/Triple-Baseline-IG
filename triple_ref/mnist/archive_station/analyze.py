"""Summaries of the MNIST triple-reference run (CPU)."""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D = np.load(os.path.join(HERE, "results", "triref_results.npz"))
REG = ["F smear", "M mark", "X ink", "B backgr."]
R_C, R_SG = list(D["R_C"]), float(D["R_SG"])
n = len(D["pop"])
masks = D["masks"].astype(float)                       # [n,4,28,28]
rs = lambda maps: np.einsum("nhw,nkhw->nk", maps, masks)
rl2 = lambda maps: np.sqrt(np.einsum("nhw,nkhw->nk", maps ** 2, masks))
fmt = lambda v: "  ".join(f"{a:+.3f}" for a in v)

fv = D["f_vals"]                                         # f(clean), f(+M), f(+F), f(+MF)
phiF = 0.5 * ((fv[:, 2] - fv[:, 0]) + (fv[:, 3] - fv[:, 1]))
phiM = 0.5 * ((fv[:, 1] - fv[:, 0]) + (fv[:, 3] - fv[:, 2]))
print(f"population n={n} (eligible {int(D['eligible'])}); f(x) mean {fv[:,3].mean():.3f}")
print(f"f(clean) {fv[:,0].mean():.4f}  f(+mark) {fv[:,1].mean():.4f}  f(+smear only) {fv[:,2].mean():.3f}"
      f"  [smear alone >=0.5 in {np.mean(fv[:,2]>=0.5):.2f}]")
print(f"Shapley (ground truth, x vs clean 1): smear {phiF.mean():.3f}  mark {phiM.mean():.3f}"
      f"   median {np.median(phiF):.3f} / {np.median(phiM):.3f}")
print(f"region sizes (px): " + "  ".join(f"{r} {masks[:,k].sum((1,2)).mean():.1f}" for k, r in enumerate(REG)))

print("\n=== references: mean over images of per-image mean (and of per-image std)", "  [" + ", ".join(REG) + "]")
for name, key in [("N history", "Z_N"), ("O upright A", "Z_OA"), ("O slanted B", "Z_OB")]:
    Z = D[key]
    print(f"{name:12s} mean {fmt(Z.mean(1).mean(0))} | std {fmt(Z.std(1).mean(0))} | sum {Z.mean(1).sum(1).mean():.3f}")
ZO = np.concatenate([D["Z_OA"], D["Z_OB"]], 1)
print(f"{'O pooled':12s} mean {fmt(ZO.mean(1).mean(0))} | std {fmt(ZO.std(1).mean(0))}")

for q in ("pix", "ink"):
    print(f"\n=== C[{q}] per unit move (attribution / (r/sqrt3)); mean | std")
    for r in R_C + [R_SG]:
        Z = D[f"Z_C{q}_{r}"] / (r / np.sqrt(3))
        print(f"r={r:<6g} mean {fmt(Z.mean(1).mean(0))} | std {fmt(Z.std(1).mean(0))}   f-drop {D[f'Z_C{q}_{r}'].mean(1).sum(1).mean():+.3f}")

print("\n=== baseline methods: signed region sums (and L2 for gradient-type)")
for k in ["grad", "sg", "gxi", "ig0", "igmu", "eg", "ig2"]:
    mp = D[f"map_{k}"]
    print(f"{k:5s} sum {fmt(rs(mp).mean(0))}  | L2 {fmt(rl2(mp).mean(0))} | total {rs(mp).sum(1).mean():+.3f}")
print(f"IG2 end f: mean {D['f_ig2_end'].mean():.3f}, max {D['f_ig2_end'].max():.3f}")

DIM = D["DIM"]
def onset(curves):
    t = np.array([DIM[np.argmax(c < 0.5)] if (c < 0.5).any() else np.nan for c in curves])
    return t
tF, tM = onset(D["dim_F"]), onset(D["dim_M"])
print(f"\nfade smear: fraction reaching f<0.5 {np.mean(~np.isnan(tF)):.2f}; t* quantiles {np.nanquantile(tF,[.1,.5,.9])}")
print(f"fade mark : fraction reaching f<0.5 {np.mean(~np.isnan(tM)):.2f}; f at full fade {D['dim_M'][:,-1].mean():.3f}")
print("mean fade curves F:", np.round(D["dim_F"].mean(0)[::2], 3))
print("mean fade curves M:", np.round(D["dim_M"].mean(0)[::2], 3))
print(f"completeness err max {D['compl_err'].max():.3f}")

# ---- subgroups and per-image agreement with ground truth
need = fv[:, 2] < 0.5
print(f"\nsubgroups: smear suffices {np.sum(~need)}, mark needed {np.sum(need)}")
for name, g in [("smear suffices", ~need), ("mark needed", need)]:
    print(f"  {name:15s} Shapley F {phiF[g].mean():.3f} M {phiM[g].mean():.3f} | "
          f"N(F,M) {D['Z_N'][g].mean(1)[:, :2].mean(0).round(3)}  O_A(F,M) {D['Z_OA'][g].mean(1)[:, :2].mean(0).round(3)}"
          f"  O_B(F,M) {D['Z_OB'][g].mean(1)[:, :2].mean(0).round(3)}  ig0(F,M) {rs(D['map_ig0'])[g][:, :2].mean(0).round(3)}")
oM = np.concatenate([D["Z_OA"], D["Z_OB"]], 1).mean(1)[:, 1]
print(f"corr over images with Shapley M: O {np.corrcoef(oM, phiM)[0,1]:.2f}  N {np.corrcoef(D['Z_N'].mean(1)[:,1], phiM)[0,1]:.2f}"
      f"  ig0 {np.corrcoef(rs(D['map_ig0'])[:,1], phiM)[0,1]:.2f}  eg {np.corrcoef(rs(D['map_eg'])[:,1], phiM)[0,1]:.2f}")
