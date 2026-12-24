"""Grasp study step 4 (scripts/run_study2.sh):
  (1) capacity with the ramp raised to 5 Nm (both directions) -> archetypes without the 3 Nm ceiling
  (2) finger ablation: from motor onset one finger at 10% grip; paired capacity drop per finger (both directions)
  (3) physical bound: tau_cap (LP with the measured full-effort normal forces as limits, friction 1) vs measured capacity

usage: python tools/study_step4.py
"""
import numpy as np
from scipy.stats import spearmanr
from scipy.cluster.vq import kmeans2

R = __file__.rsplit("/tools/", 1)[0]; S = f"{R}/res_study"
T = dict(np.load(f"{S}/study_table.npz", allow_pickle=True)); N = len(T["src"])
rng = np.random.default_rng(0)


def per_trial(f):
    d = np.load(f, allow_pickle=True)
    tp, tr, tau, gi = d["ts_pos_err"], d["ts_rot_err"], d["ts_tau"], d["grasp_idx"]
    k_on = tp.shape[1] - tau.shape[1]
    bad = (tp >= 0.02) | (tr >= 10); first = np.where(bad.any(1), bad.argmax(1), 10 ** 6)
    b = (np.nan_to_num(d["take_t"], nan=99.0) < 2.0) & (first >= k_on)
    top = float(tau.max())
    cp = np.full(len(tp), top); mid = b & (first < 10 ** 6)
    cp[mid] = tau[mid, np.minimum(first[mid] - k_on, tau.shape[1] - 1)]
    return gi, b, cp, top


def per_grasp(files):
    bal, cap = [], []
    for f in files:
        gi, b, cp, top = per_trial(f)
        for g in range(gi.max() + 1):
            m = gi == g; bal.append(b[m].mean()); cap.append(np.median(cp[m & b]) if (m & b).any() else np.nan)
    return np.array(bal), np.array(cap)


med = lambda x: f"{np.nanmedian(x):4.2f}" if np.isfinite(x).any() else "  - "
_, c5p = per_grasp([f"{S}/wl5_pos_c{c}.npz" for c in range(4)])
_, c5n = per_grasp([f"{S}/wl5_neg_c{c}.npz" for c in range(4)])
cmin = np.fmin(c5p, c5n); cmin[np.isnan(c5p) | np.isnan(c5n)] = np.nan

# ---- (1) archetypes with the 5 Nm ramp (same clustering as study_analysis.py)
CF = ["n_fingers", "has_palm", "th_share", "sectors", "height_y", "lever", "flex_mean", "thumb_opp", "n_links"]
bm = T["y_balance"] >= 0.5
Z = np.column_stack([T[f"x_{k}"][bm] for k in CF]); ok = ~np.isnan(Z).any(1)
Zs = (Z[ok] - Z[ok].mean(0)) / (Z[ok].std(0) + 1e-9)
np.random.seed(0); _, lab = kmeans2(Zs, 5, minit="++", seed=0)
idx = np.where(bm)[0][ok]
names = {}
for c in range(5):
    ii = idx[lab == c]; x = lambda k: np.nanmedian(T[f"x_{k}"][ii])
    names[c] = ("palm wrap" if x("has_palm") >= 0.5 else "2-finger pinch" if x("n_fingers") <= 2 else
                "thumb-dominant" if x("th_share") > 0.3 else "4-finger wrap (low)" if x("height_y") > 0.02 else "4-finger wrap")
print("=== 1. archetypes, ramp to 5 Nm (balanced grasps; capacity medians in Nm, >= 5 = held the whole ramp)")
print(f"{'archetype':22s} {'n':>4s} {'cap+':>6s} {'cap-':>6s} {'weaker':>7s} {'held 5 both':>12s}")
for c in np.argsort([-np.nanmedian(cmin[idx[lab == c]]) for c in range(5)]):
    ii = idx[lab == c]
    both5 = np.nanmean((c5p[ii] >= 5) & (c5n[ii] >= 5))
    print(f"{names[c]:22s} {len(ii):4d} {med(c5p[ii]):>6s} {med(c5n[ii]):>6s} {med(cmin[ii]):>7s} {100 * both5:11.0f}%")
for k in ["tau_cap", "tau_cap_unit", "tau_cap_unit_neg", "n_links", "sectors", "n_fingers"]:
    out = []
    for y in (c5p, c5n, cmin):
        m = ~np.isnan(y) & ~np.isnan(T[f"x_{k}"]); out.append(spearmanr(T[f"x_{k}"][m], y[m])[0])
    print(f"   spearman {k:17s} cap+ {out[0]:+.2f}  cap- {out[1]:+.2f}  weaker {out[2]:+.2f}")

# ---- (2) finger ablation
print("\n=== 2. finger ablation (from motor onset, one finger at 10% grip), 5 Nm ramp; paired over grasps balanced in both runs")
A = np.load(f"{R}/grasps/study/ablate_set.npz", allow_pickle=True)["study_idx"]
FN = ["FF (index)", "MF (middle)", "RF (ring)", "LF (little)", "TH (thumb)"]
for t, lab_t in [("pos", "+x"), ("neg", "-x")]:
    gi0, b0, c0, _ = per_trial(f"{S}/abl_f-1_{t}.npz")
    base = np.array([np.median(c0[(gi0 == g) & b0]) if ((gi0 == g) & b0).any() else np.nan for g in range(gi0.max() + 1)])
    print(f"  torque {lab_t}: intact median {med(base)} Nm")
    for f in range(5):
        gi, b, c, _ = per_trial(f"{S}/abl_f{f}_{t}.npz")
        abl = np.array([np.median(c[(gi == g) & b]) if ((gi == g) & b).any() else np.nan for g in range(gi.max() + 1)])
        m = ~np.isnan(base) & ~np.isnan(abl); d = abl[m] - base[m]
        bs = [np.mean(d[rng.integers(0, len(d), len(d))]) for _ in range(3000)]
        has = T[f"x_has_{['ff', 'mf', 'rf', 'lf', 'th'][f]}"][A][m] > 0.5
        print(f"    {FN[f]:12s} mean change {np.mean(d):+5.2f} Nm [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}] | "
              f"median {np.median(d):+5.2f} | grasps losing > 30%: {100 * np.mean(d < -0.3 * base[m]):3.0f}% | "
              f"when this finger touched (n={has.sum()}) {np.mean(d[has]) if has.any() else np.nan:+.2f}, not (n={(~has).sum()}) {np.mean(d[~has]) if (~has).any() else np.nan:+.2f}")

# ---- (3) physical bound vs measured
print("\n=== 3. analytic bound (LP, measured full-effort normal forces, friction 1) vs measured +x capacity (5 Nm ramp)")
tc = T["x_tau_cap"]; m = ~np.isnan(c5p) & ~np.isnan(tc) & (c5p < 5)
r = spearmanr(tc[m], c5p[m])[0]
ratio = c5p[m] / np.maximum(tc[m], 1e-3)
print(f"  grasps (balanced, failed within the ramp): {m.sum()} | spearman {r:+.2f} | measured / bound: median {np.median(ratio):.2f}, "
      f"q25 {np.percentile(ratio, 25):.2f}, q75 {np.percentile(ratio, 75):.2f}")
print(f"  measured below half the bound: {100 * np.mean(ratio < 0.5):.0f}%  (geometry/dynamics give way before the force limit) | "
      f"within 0.5-1.5x: {100 * np.mean((ratio >= 0.5) & (ratio <= 1.5)):.0f}% | above 1.5x: {100 * np.mean(ratio > 1.5):.0f}%")
print(f"  bound median {np.median(tc[m]):.2f} Nm, measured median {np.median(c5p[m]):.2f} Nm; grasps holding the full 5 Nm: "
      f"{np.sum((c5p >= 5) & ~np.isnan(tc))} (bound median among them {np.nanmedian(tc[c5p >= 5]):.2f} Nm)")
