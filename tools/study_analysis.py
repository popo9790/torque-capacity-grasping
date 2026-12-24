"""Grasp study (scripts/run_study.sh): what makes a grasp resist the drill's reaction torque (static grip, no learning).

Per grasp (median / rate over 4 copies):
  balance   share of copies that settle with no weight and no torque (takeover flag before the motor, drill within
            2 cm / 10 deg of its release pose until motor onset)
  cap_pos   torque capacity about +x (Nm), median over balanced copies, pose re-referenced at motor onset (3 = held the ramp)
  cap_neg   same for the reversed torque (-x);   cap_min = min(cap_pos, cap_neg)
  bal_w, cap_w   balance and +x capacity WITH the drill's weight
Features: tools/grasp_metrics.py on the weightless contact probe.
Outputs: per-source summary, feature correlations, grasp archetypes (k-means on contact features), finger patterns.

usage: python tools/study_analysis.py  [writes res_study/study_table.npz]
"""
import os
import subprocess
import numpy as np
from scipy.stats import spearmanr
from scipy.cluster.vq import kmeans2

R = __file__.rsplit("/tools/", 1)[0]
S = f"{R}/res_study"
grasps = np.load(f"{R}/grasps/study/s_all.npz", allow_pickle=True)
src = grasps["set"]; N = len(src)
base68 = np.zeros(N, bool); v2 = np.where(src == "v2")[0]; base68[v2[np.load(f"{R}/grasps/study/baseline68_in_v2.npy")]] = True


def measure(tag):
    bal, cap = [], []
    for c in range(4):
        d = np.load(f"{S}/{tag}_c{c}.npz", allow_pickle=True)
        tp, tr, tau, gi = d["ts_pos_err"], d["ts_rot_err"], d["ts_tau"], d["grasp_idx"]
        k_on = tp.shape[1] - tau.shape[1]
        bad = (tp >= 0.02) | (tr >= 10); first = np.where(bad.any(1), bad.argmax(1), 10 ** 6)
        b = (np.nan_to_num(d["take_t"], nan=99.0) < 2.0) & (first >= k_on)
        cp = np.full(len(tp), 3.0); mid = b & (first < 10 ** 6)
        cp[mid] = tau[mid, np.minimum(first[mid] - k_on, tau.shape[1] - 1)]
        for g in range(gi.max() + 1):
            m = gi == g; bal.append(b[m].mean()); cap.append(np.median(cp[m & b]) if (m & b).any() else np.nan)
    return np.array(bal), np.array(cap)


Y = {}
Y["balance"], Y["cap_pos"] = measure("wl_pos")
_, Y["cap_neg"] = measure("wl_neg")
Y["bal_w"], Y["cap_w"] = measure("w_pos")
Y["cap_min"] = np.fmin(Y["cap_pos"], Y["cap_neg"]); Y["cap_min"][np.isnan(Y["cap_pos"]) | np.isnan(Y["cap_neg"])] = np.nan

# features from the probes
feats = []
for c in range(4):
    out = f"{S}/metrics_c{c}.npz"
    if not os.path.exists(out):
        subprocess.run(["python", f"{R}/tools/grasp_metrics.py", f"{S}/probe_c{c}.npz", out, "--no_outcomes"], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    feats.append(dict(np.load(out)))
FK = [k for k in feats[0] if k not in ("grasp", "held_all_copies")]
X = {k: np.concatenate([f[k] for f in feats]).astype(float) for k in FK}
assert len(X[FK[0]]) == N
np.savez(f"{S}/study_table.npz", src=src, base68=base68, **{f"y_{k}": v for k, v in Y.items()}, **{f"x_{k}": v for k, v in X.items()})

pct = lambda x: f"{100 * np.nanmean(x):4.0f}%"
med = lambda x: f"{np.nanmedian(x):4.2f}" if np.isfinite(x).any() else "  - "
print(f"=== 1. per source ({N} grasps; capacities among balanced grasps)")
print(f"{'source':10s} {'n':>4s} {'balance':>8s} {'cap+':>6s} {'cap-':>6s} {'capmin':>7s} {'>=1.5+':>7s} {'bal_w':>6s} {'cap_w':>6s}")
groups = [(n, src == n) for n in dict.fromkeys(src)] + [("base68", base68), ("ALL", np.ones(N, bool))]
for n, m in groups:
    c = Y["cap_pos"][m]
    print(f"{n:10s} {m.sum():4d} {pct(Y['balance'][m]):>8s} {med(Y['cap_pos'][m]):>6s} {med(Y['cap_neg'][m]):>6s} {med(Y['cap_min'][m]):>7s} "
          f"{pct(c[~np.isnan(c)] >= 1.5):>7s} {pct(Y['bal_w'][m]):>6s} {med(Y['cap_w'][m]):>6s}")

print("\n=== 2. Spearman correlation of features with outcomes (all grasps; capacities over balanced grasps); ** p<0.01 * p<0.05")
outs = ["balance", "cap_pos", "cap_neg", "cap_min", "bal_w", "cap_w"]
print(f"{'feature':17s}" + "".join(f"{o:>11s}" for o in outs))
rows = []
for k in FK:
    line = f"{k:17s}"; rs = []
    for o in outs:
        m = ~np.isnan(X[k]) & ~np.isnan(Y[o])
        if m.sum() < 20 or np.nanstd(X[k][m]) == 0:
            line += f"{'-':>11s}"; rs.append(0); continue
        r, p = spearmanr(X[k][m], Y[o][m]); rs.append(r)
        line += f"{r:+8.2f}{'**' if p < 0.01 else '* ' if p < 0.05 else '  '} "
    rows.append((max(abs(rs[1]), abs(rs[3])), line))
for _, line in sorted(rows, key=lambda t: -t[0]):
    print(line)

print("\n=== 3. grasp archetypes (k-means, k=5, on contact features; balanced grasps only)")
CF = ["n_fingers", "has_palm", "th_share", "sectors", "height_y", "lever", "flex_mean", "thumb_opp", "n_links"]
bm = Y["balance"] >= 0.5
Z = np.column_stack([X[k][bm] for k in CF]); ok = ~np.isnan(Z).any(1); Zs = (Z[ok] - Z[ok].mean(0)) / (Z[ok].std(0) + 1e-9)
np.random.seed(0); cent, lab = kmeans2(Zs, 5, minit="++", seed=0)
idx = np.where(bm)[0][ok]
print(f"{'cl':>3s} {'n':>4s} " + " ".join(f"{k[:9]:>9s}" for k in CF) + f" {'cap+':>6s} {'cap-':>6s} {'capmin':>7s} {'cap_w':>6s}  sources")
for c in np.argsort([-np.nanmedian(Y["cap_min"][idx[lab == c]]) for c in range(5)]):
    ii = idx[lab == c]
    if len(ii) == 0:
        continue
    srcs = ", ".join(f"{s} {np.sum(src[ii] == s)}" for s in dict.fromkeys(src[ii]))
    print(f"{c:3d} {len(ii):4d} " + " ".join(f"{np.nanmedian(X[k][ii]):9.3f}" for k in CF) +
          f" {med(Y['cap_pos'][ii]):>6s} {med(Y['cap_neg'][ii]):>6s} {med(Y['cap_min'][ii]):>7s} {med(Y['cap_w'][ii]):>6s}  {srcs}")

print("\n=== 4. finger patterns (balanced grasps): capacity by which fingers carry force")
for k in ["has_th", "has_palm", "has_ff", "has_mf", "has_rf", "has_lf"]:
    a, b = bm & (X[k] > 0.5), bm & (X[k] <= 0.5)
    print(f"  {k:9s} yes n={a.sum():3d} cap+ {med(Y['cap_pos'][a])} capmin {med(Y['cap_min'][a])} | no n={b.sum():3d} cap+ {med(Y['cap_pos'][b])} capmin {med(Y['cap_min'][b])}")
for nf in range(0, 6):
    m = bm & (X["n_fingers"] == nf)
    if m.sum():
        print(f"  n_fingers={nf}: n={m.sum():3d} cap+ {med(Y['cap_pos'][m])} capmin {med(Y['cap_min'][m])} balance-all {pct(Y['balance'][X['n_fingers'] == nf])}")
