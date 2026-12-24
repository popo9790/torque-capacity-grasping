"""Predictive power of hand-agnostic structure descriptors (tools/handfree_features.py) vs the four-condition rule, on
exploration data (grip 31-32, drill 41-42) and the validation sets (Exp C grip 51-52 / drill 61-62, Exp D, Exp E).
Per dataset: Q ~ z(feature) + S_min + arm/seed fixed effects (t value of the feature). Features cached in res_*/hf_<arm>.npz."""
import os, sys
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{R}/tools"); sys.path.insert(0, f"{R}/rl")
from two_stage import load, two_stage
from handfree_features import features, NAMES
from select_torque_grasps import structure
from official_fk import OfficialFK
DRILL = dict(axis=(0.075, -0.996, 0.041), center=(-0.007, 0.002, 0.023)); GRIP = dict(axis=(0, 1, 0), center=(0, 0, 0))
SETS = {"explore grip": ("dtq", "v2", ["fc_s31", "fc_s32", "tqb_s31", "tqb_s32"], GRIP),
        "explore drill": ("dtqd", "v2", ["fc_s41", "fc_s42", "tqb_s41", "tqb_s42"], DRILL),
        "C grip": ("dtq", "c", ["fc_s51", "fc_s52", "tqb_s51", "tqb_s52"], GRIP),
        "C drill": ("dtqd", "c", ["fc_s61", "fc_s62", "tqb_s61", "tqb_s62"], DRILL),
        "D grip": ("dtq", "d", [f"{g}_s{s}" for g in ("fc", "tqb", "fcst", "tqbst") for s in (81, 82)], GRIP),
        "E grip(same hand)": ("dtqo", "e", [f"{g}_s{s}" for g in ("fc", "tqb", "fcst", "tqbst") for s in (81, 82)], GRIP),
        "F grip": ("dtq", "f", [f"{g}_s{s}" for g in ("fc", "fcst", "tw", "twst") for s in (91, 92)], GRIP)}
DIRS = ["px", "nx", "py", "ny", "pz", "nz"]; fk = None


def dataset(name):
    global fk
    D, sfx, arms, ax = SETS[name]; rows = []
    for k, a in enumerate(arms):
        S = f"{R}/res_{D}/{a}_{sfx}"; H = f"{R}/grasps/{D}/{a}_held.npz"
        r = two_stage([f"{S}_unisq_torque_pos.npz"], [f"{S}_unisq_torque_neg.npz"]); q = np.where(r["held"], r["both"], 0.0)
        Sf = S[:-2] if S.endswith("v2") else S        # v2 squeeze re-runs: torque only; pushes (no squeeze) are reused
        sm = np.min(np.stack([load([f"{Sf}_force_{d}.npz"])[0] for d in DIRS]), 0)
        cache = f"{R}/res_{D}/hf3_{a}.npz"
        if not os.path.exists(cache):
            hand = str(np.load(H, allow_pickle=True).get("hand", "official"))
            if hand in ("allegro", "leap", "dex3", "mano"):      # other embodiments: own kinematics; the named four-condition rule is Shadow-only
                F = features(H, ax["axis"], ax["center"]); cond = np.zeros((len(F), 4), bool)
            else:
                fk = fk or OfficialFK("cuda", max_pts_per_body=300)
                F = features(H, ax["axis"], ax["center"], fk=fk); cond = structure(H, ax["axis"], ax["center"])[0]
            np.savez(cache, F=F, cond=cond)
        z = np.load(cache); F, cond = z["F"], z["cond"]
        assert len(F) == len(q) == len(sm), (name, a, len(F), len(q), len(sm))
        rows.append((q, sm, F, cond, np.full(len(q), k)))
    return [np.concatenate(x) for x in zip(*rows)]


def tval(y, x, sm, arm):
    ok = np.isfinite(x); y, x, sm, arm = y[ok], x[ok], sm[ok], arm[ok]
    X = np.c_[(x - x.mean()) / (x.std() + 1e-9), sm, np.eye(arm.max() + 1)[arm]]
    b = np.linalg.lstsq(X, y, rcond=None)[0]; e = y - X @ b; cov = e @ e / (len(y) - X.shape[1]) * np.linalg.pinv(X.T @ X)
    return b[0], b[0] / np.sqrt(cov[0, 0])


if __name__ == "__main__":
    print(f"{'dataset':18s} {'n':>4s} | " + " | ".join(f"{n:>13s}" for n in NAMES + ("rule4",)) + "   (coef per SD [t], Q ~ feature + S_min + arm)")
    for name in SETS:
        q, sm, F, cond, arm = dataset(name)
        cells = [tval(q, F[:, i], sm, arm) for i in range(len(NAMES))] + [tval(q, (cond.sum(1) >= 4).astype(float), sm, arm)]
        print(f"{name:18s} {len(q):4d} | " + " | ".join(f"{b:+.2f} [{t:+5.1f}]" for b, t in cells))
