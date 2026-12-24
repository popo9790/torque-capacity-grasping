"""Mixed torque direction on the grip (A8.57, scripts/run_grip_mix.sh): Q by direction and paired dQ between arms.
phi = angle between the grasp's torque direction u and the object x axis (0-90 deg; y = grip axis). Bins: near x (< 30),
diagonal (30-60), near y (> 60). Q = min of +u / -u if held, else 0 (protocol B). Arms share source rows (same theta per row).
Also per hand: regression dQ ~ a + b cos^2(phi) (b > 0: the gain is larger near x). Pooled over hands by inverse variance.
usage: python tools/mix_analysis.py [TAG=_gmix (A8.57) | _grot (A8.60, turning direction: phi = start direction)] [GDIR=grasps/gmix]
"""
import os, sys
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(R, "tools"))
from two_stage import two_stage
TAG = sys.argv[1] if len(sys.argv) > 1 else "_gmix"; G = sys.argv[2] if len(sys.argv) > 2 else "grasps/gmix"
RS = f"{R}/res_sqb_mix{TAG}"; HANDS = ["shadow", "allegro", "leap", "dex3", "mano"]; ARMS = ["base", "r16x", "r16y", "r16xy"]
BINS = [("near x", 0, 30), ("diagonal", 30, 60), ("near y", 60, 90.01), ("all", 0, 90.01)]   # "all": every direction (A8.60: the direction turns, only "all" is meaningful)
PAIRS = [("base", "r16x"), ("base", "r16y"), ("r16x", "r16y"), ("base", "r16xy"), ("r16x", "r16xy"), ("r16y", "r16xy")]


def q(a, h):
    S = f"{RS}/{a}_{h}"
    if not os.path.exists(f"{S}_unisq_torque_neg.npz"):
        return None
    r = two_stage([f"{S}_unisq_torque_pos.npz"], [f"{S}_unisq_torque_neg.npz"]); return np.where(r["held"], r["both"], 0.0)


def mse(x):
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan


def pool(est):  # [(mean, se)] -> inverse-variance mean, t
    est = [(m, s) for m, s in est if np.isfinite(s) and s > 0]
    if not est: return np.nan, np.nan
    w = np.array([1 / s ** 2 for _, s in est]); m = np.sum(w * np.array([m for m, _ in est])) / w.sum(); return m, m * np.sqrt(w.sum())


if __name__ == "__main__":
    PB = {(p, b[0]): [] for p in PAIRS for b in BINS}; PS = {p: [] for p in PAIRS}
    for h in HANDS:
        Q = {a: q(a, h) for a in ARMS}; Q = {a: v for a, v in Q.items() if v is not None}
        if not {"base", "r16x", "r16y"} <= set(Q): print(f"{h}: incomplete"); continue
        ARM_H = list(Q); PAIRS_H = [p for p in PAIRS if p[0] in Q and p[1] in Q]
        th = np.load(f"{R}/{G}/base_{h}_test.npz")["tq_theta"]; phi = np.degrees(np.minimum(th, np.pi - th)); c2 = np.cos(np.radians(phi)) ** 2
        print(f"== {h} (n {len(th)})")
        for lab, lo, hi in BINS:
            m = (phi >= lo) & (phi < hi)
            print(f"   {lab:8s} n {m.sum():3d} | Q " + "  ".join(f"{a} {Q[a][m].mean():.2f}" for a in ARM_H) + " | "
                  + "  ".join(f"{b}-{a} {mse(Q[b][m] - Q[a][m])[0]:+.2f} (t {mse(Q[b][m] - Q[a][m])[0] / mse(Q[b][m] - Q[a][m])[1]:+.1f})" for a, b in PAIRS_H))
            for a, b in PAIRS_H: PB[((a, b), lab)].append(mse(Q[b][m] - Q[a][m]))
        for a, b in PAIRS_H:
            d = Q[b] - Q[a]; X = np.stack([np.ones_like(c2), c2], 1); beta, *_ = np.linalg.lstsq(X, d, rcond=None)
            res = d - X @ beta; s2 = res @ res / (len(d) - 2); se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])
            PS[(a, b)].append((beta[1], se)); print(f"   slope of {b}-{a} on cos^2(phi): {beta[1]:+.2f} (t {beta[1] / se:+.1f})")
    print("== pooled over hands (inverse variance)")
    for a, b in PAIRS:
        if not PS[(a, b)]: continue
        print(f"   {b}-{a}: " + "  ".join(f"{lab} {pool(PB[((a, b), lab)])[0]:+.2f} (t {pool(PB[((a, b), lab)])[1]:+.1f})" for lab, _, _ in BINS)
              + f" | slope on cos^2(phi) {pool(PS[(a, b)])[0]:+.2f} (t {pool(PS[(a, b)])[1]:+.1f})")
