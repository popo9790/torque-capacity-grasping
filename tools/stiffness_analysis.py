"""Does the rotational grasp stiffness about the torque axis (tools/grasp_stiffness.py) predict Q and explain the
structure rules? Datasets of tools/handfree_analysis.py; stiffness cached in res_*/stiff_<arm>.npz."""
import os, sys
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{R}/tools"); sys.path.insert(0, f"{R}/rl")
import handfree_analysis as H
from grasp_stiffness import stiffness
from official_fk import OfficialFK
fk = None


def stiff(name):
    global fk
    D, sfx, arms, ax = H.SETS[name]; S = []
    for a in arms:
        cache = f"{R}/res_{D}/stiff_{a}.npz"
        if not os.path.exists(cache):
            fk = fk or OfficialFK("cuda", max_pts_per_body=300)
            np.savez(cache, S=stiffness(f"{R}/grasps/{D}/{a}_held.npz", (1, 0, 0), fk=fk))
        S.append(np.load(cache)["S"])
    return np.concatenate(S)


def ols(y, X):
    b = np.linalg.lstsq(X, y, rcond=None)[0]; e = y - X @ b; cov = e @ e / (len(y) - X.shape[1]) * np.linalg.pinv(X.T @ X)
    return b, np.sqrt(np.diag(cov))


if __name__ == "__main__":
    from scipy.stats import spearmanr
    I = {n: i for i, n in enumerate(H.NAMES)}
    for name in (sys.argv[1:] or list(H.SETS)):
        q, sm, F, cond, arm = H.dataset(name); S = stiff(name); FE = np.eye(arm.max() + 1)[arm]
        line = f"{name:18s} n {len(q):4d}"
        for j, lab in [(0, "S_n"), (1, "S_f")]:
            x = np.log(np.clip(S[:, j], 1e-3, None)); x = np.nan_to_num((x - np.nanmean(x)) / np.nanstd(x))
            b, se = ols(q, np.c_[x, sm, FE]); line += f" | {lab}: rho {spearmanr(S[:, j], q, nan_policy='omit')[0]:+.2f}, {b[0]:+.2f}[t {b[0]/se[0]:+5.1f}]"
        x = np.log(np.clip(S[:, 1], 1e-3, None)); x = np.nan_to_num((x - np.nanmean(x)) / np.nanstd(x))
        r4 = (cond.sum(1) >= 4).astype(float)
        b0, s0 = ols(q, np.c_[r4, sm, FE]); b1, s1 = ols(q, np.c_[r4, x, sm, FE])
        line += f" | rule4 {b0[0]:+.2f} -> {b1[0]:+.2f} given S_f"
        line += f" | rho(S_f, S_min) {spearmanr(S[:, 1], sm, nan_policy='omit')[0]:+.2f}"
        print(line, flush=True)
