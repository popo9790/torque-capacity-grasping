"""Does the squeeze mechanics (tools/squeeze_mechanics.py) predict torque capacity Q and explain the structure rules?
Per dataset of tools/handfree_analysis.py: Q ~ z(T) + S_min + arm, and Q ~ rule + z(T) + S_min + arm (mediation).
Mechanics cached in res_*/mech_<arm>.npz."""
import os, sys
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{R}/tools"); sys.path.insert(0, f"{R}/rl")
import handfree_analysis as H
from squeeze_mechanics import mechanics
from official_fk import OfficialFK
fk = None


def mech(name):
    global fk
    D, sfx, arms, ax = H.SETS[name]; M = []
    for a in arms:
        cache = f"{R}/res_{D}/mech_{a}.npz"
        if not os.path.exists(cache):
            fk = fk or OfficialFK("cuda", max_pts_per_body=300)
            np.savez(cache, M=mechanics(f"{R}/grasps/{D}/{a}_held.npz", ax["axis"], ax["center"], fk=fk))
        M.append(np.load(cache)["M"])
    return np.concatenate(M)


def ols(y, X):
    b = np.linalg.lstsq(X, y, rcond=None)[0]; e = y - X @ b; cov = e @ e / (len(y) - X.shape[1]) * np.linalg.pinv(X.T @ X)
    return b, np.sqrt(np.diag(cov))


if __name__ == "__main__":
    I = {n: i for i, n in enumerate(H.NAMES)}
    for name in (sys.argv[1:] or list(H.SETS)):
        q, sm, F, cond, arm = H.dataset(name); M = mech(name)
        ok = np.isfinite(M).all(1); z = lambda x: (x - np.nanmean(x[ok])) / np.nanstd(x[ok])
        with np.errstate(invalid="ignore"):
            hf2 = ((F[:, I["opp"]] >= 120) & (F[:, I["prox_opp"]] <= 0.45)).astype(float)
        r4 = (cond.sum(1) >= 4).astype(float); FE = np.eye(arm.max() + 1)[arm]
        T, Nn = np.nan_to_num(z(M[:, 1])), np.nan_to_num(z(M[:, 0]))
        rho = np.corrcoef(M[ok, 1], q[ok])[0, 1]
        b, se = ols(q, np.c_[T, sm, FE]); line = f"{name:18s} n {len(q):4d} | T: {b[0]:+.2f}[t {b[0]/se[0]:+5.1f}] rho(T,Q) {rho:+.2f}"
        b, se = ols(q, np.c_[Nn, sm, FE]); line += f" | N: {b[0]:+.2f}[{b[0]/se[0]:+5.1f}]"
        for lab, rr in [("rule4", r4), ("HF2", hf2)]:
            b0, s0 = ols(q, np.c_[rr, sm, FE]); b1, s1 = ols(q, np.c_[rr, T, sm, FE])
            line += f" | {lab} {b0[0]:+.2f} -> {b1[0]:+.2f} with T (T {b1[1]:+.2f}[{b1[1]/s1[1]:+.1f}])"
        print(line, flush=True)
