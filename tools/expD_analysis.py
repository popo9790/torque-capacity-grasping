"""Exp D (structure rule as a Dexonomy sampling filter, 2x2 with load-aware tqb, grip seeds 81/82): yields per
initialisation, stage-2 Q = min(+x, -x) uniform-squeeze tolerance of held grasps, static stability S_min (weakest of the
6 push directions), the group effects controlled for S_min, and the agreement of the Dexonomy-contact rule with the rule on
official geometry (tools/select_torque_grasps.py scores). Exp E = the same with Dexonomy on the official hand's collision
geometry (hand=shadow_off). usage: python tools/expD_analysis.py [D|E]"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from two_stage import load, two_stage

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GROUPS = ["fc", "tqb", "fcst", "tqbst"]; SEEDS = [81, 82]; DIRS = ["px", "nx", "py", "ny", "pz", "nz"]


EXP = sys.argv[1] if len(sys.argv) > 1 else "D"
GD, SFX = {"D": ("dtq", "d"), "E": ("dtqo", "e")}[EXP]


def arm_data(a):
    G, S = f"{R}/grasps/{GD}/{a}", f"{R}/res_{GD}/{a}_{SFX}"
    if not os.path.exists(f"{S}_force_nz.npz"):
        return None
    h = np.load(f"{G}_held.npz", allow_pickle=True); idx = h["held_src_idx"]; ninit = int(h["n_init"] if "n_init" in h else np.load(f"{G}_offref.npz")["n_init"])
    N = len(np.load(f"{G}_offref.npz")["qpos"]); sc = np.load(f"{G}_offscores.npz")
    r = two_stage([f"{S}_unisq_torque_pos.npz"], [f"{S}_unisq_torque_neg.npz"])
    smin = np.min(np.stack([load([f"{S}_force_{d}.npz"])[0] for d in DIRS]), 0)
    q = np.where(r["held"], r["both"], 0.0)          # dropped before the torque started -> 0
    return dict(ninit=ninit, N=N, nheld=len(idx), q=q, smin=smin, off_rule=sc["score"][idx] >= 4, off_rule_all=sc["score"] >= 4,
                cond=sc["cond"][idx])


def ols(y, X):
    b = np.linalg.lstsq(X, y, rcond=None)[0]; e = y - X @ b; n, k = X.shape
    cov = (e @ e / (n - k)) * np.linalg.inv(X.T @ X); return b, np.sqrt(np.diag(cov))


if __name__ == "__main__":
    D = {f"{g}_s{s}": arm_data(f"{g}_s{s}") for g in GROUPS for s in SEEDS}
    print(f"{'arm':10s} {'init':>6s} {'gen':>5s} {'held':>5s} {'usable(Q>=1)':>12s} {'per 1k init':>11s} | {'Q mean':>6s} {'Q>=1':>5s} "
          f"{'Smin':>5s} | official rule: all gen / held")
    for a, d in D.items():
        if d is None:
            print(f"{a:10s} (not finished)"); continue
        u = (d["q"] >= 1).sum()
        print(f"{a:10s} {d['ninit']:6d} {d['N']:5d} {d['nheld']:5d} {u:12d} {1000 * u / d['ninit']:11.2f} | {d['q'].mean():6.2f} "
              f"{(d['q'] >= 1).mean():5.0%} {np.median(d['smin']):5.1f} | {d['off_rule_all'].mean():5.0%} / {d['off_rule'].mean():5.0%}")
    rows = [(g, s, d) for g in GROUPS for s in SEEDS if (d := D[f"{g}_s{s}"]) is not None and d["nheld"] > 0]
    print("\npooled over seeds:")
    for g in GROUPS:
        ds = [d for gg, s, d in rows if gg == g]
        if ds:
            q = np.concatenate([d["q"] for d in ds]); u = sum((d["q"] >= 1).sum() for d in ds); ni = sum(d["ninit"] for d in ds)
            orl = np.concatenate([d["off_rule"] for d in ds])
            print(f"  {g:6s} held {len(q):4d}  Q {q.mean():.2f} +- {q.std() / np.sqrt(len(q)):.2f}  Q>=1 {(q >= 1).mean():4.0%}  "
                  f"usable per 1k init {1000 * u / ni:6.2f}  official rule among held {orl.mean():4.0%}"
                  + (f"  (Q rule {q[orl].mean():.2f} vs not {q[~orl].mean():.2f})" if orl.any() and (~orl).any() else ""))
    # 2x2 regression with seed fixed effect, with and without S_min
    y = np.concatenate([d["q"] for _, _, d in rows]); n = len(y)
    st = np.concatenate([np.full(d["nheld"], g.endswith("st"), float) for g, _, d in rows])
    tq = np.concatenate([np.full(d["nheld"], g.startswith("tqb"), float) for g, _, d in rows])
    sd = np.concatenate([np.full(d["nheld"], s == 82, float) for _, s, d in rows])
    sm = np.concatenate([d["smin"] for _, _, d in rows]); orl = np.concatenate([d["off_rule"] for _, _, d in rows]).astype(float)
    for lab, X, names in [("Q ~ st + tqb + st:tqb + seed", np.c_[np.ones(n), st, tq, st * tq, sd], ["1", "st", "tqb", "st:tqb", "seed"]),
                          ("  + S_min", np.c_[np.ones(n), st, tq, st * tq, sd, sm], ["1", "st", "tqb", "st:tqb", "seed", "Smin"]),
                          ("  + official rule", np.c_[np.ones(n), st, tq, st * tq, sd, sm, orl], ["1", "st", "tqb", "st:tqb", "seed", "Smin", "offrule"])]:
        b, se = ols(y, X); print(f"\n{lab}:  " + ", ".join(f"{k} {v:+.3f}+-{e:.3f}" for k, v, e in zip(names, b, se) if k != "1"))
