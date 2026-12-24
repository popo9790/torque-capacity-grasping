"""Experiments S (MANO) and T (re-validation) at the converged solver protocol "C" (scripts/run_expT.sh): side by side with
the original 16-iteration numbers.
  rule   Shadow Exp D / E: structure arms (fcst, tqbst) vs plain (fc, tqb): raw ratio and equal-S_min matching (|dS| <= 1 N)
  pairs  v2 objective vs base refinement of the SAME generated grasps (Exp N / Q / S): Q over all generated grasps (0 if
         dropped by the static screen or before the torque), paired by source index; good share (Q >= 1); equal S_min
  desc   hand-agnostic descriptors: t of Q ~ z(x) + S_min + arm x template fixed effects (as tools/expR_analysis.py)
S_min: pushes at C if present (res_*/<arm>_C_force_*.npz), else the original pushes. MANO has no static screen.
usage (dga env, repo root): python tools/expT_analysis.py
"""
import os, sys
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{R}/tools")
from two_stage import load, two_stage
from v2_compare import matched
from handfree_analysis import tval
from handfree_features import NAMES, features
DIRS = ["px", "nx", "py", "ny", "pz", "nz"]; I = {n: i for i, n in enumerate(NAMES)}
HFW = {"R": 0.008, "opp": 0.182, "prox": -0.030, "prox_opp": -0.105, "nchain": 0.073}
DESC = ("opp", "prox", "prox_rest", "span", "R", "leaf_rest")


def qheld(S):
    r = two_stage([f"{S}_unisq_torque_pos.npz"], [f"{S}_unisq_torque_neg.npz"]); return np.where(r["held"], r["both"], 0.0), r["held"]


def smin(S, Sfb):
    base = S if os.path.exists(f"{S}_force_nz.npz") else Sfb
    if not os.path.exists(f"{base}_force_nz.npz"):
        return None, "none"
    return np.min(np.stack([load([f"{base}_force_{d}.npz"])[0] for d in DIRS]), 0), ("C" if base.endswith("_C") else "orig")


def arm(D, a, sfx, psfx, held_file=True):
    """Q / held / S_min on the tested set, plus source indices into the generated (offref) set"""
    S = f"{R}/res_{D}/{a}_{sfx}"
    if not os.path.exists(f"{S}_unisq_torque_neg.npz"):
        return None
    q, h = qheld(S); sm, src_sm = smin(f"{R}/res_{D}/{a}_{sfx}", f"{R}/res_{D}/{a}_{psfx}")
    g = f"{R}/grasps/{D}/{a}_held.npz" if held_file else f"{R}/grasps/{D}/{a}_offref.npz"
    z = np.load(g, allow_pickle=True); src = z["held_src_idx"] if held_file else np.arange(len(z["qpos"]))
    N = len(np.load(f"{R}/grasps/{D}/{a}_offref.npz", allow_pickle=True)["qpos"])
    return dict(q=q, held=h, sm=sm, sm_src=src_sm, src=src, N=N, tmpl=np.array([str(t) for t in z["tmpl"]]), file=g)


def full(x):
    """Q over all generated grasps (0 = not tested / dropped)"""
    Q = np.zeros(x["N"]); Q[x["src"]] = x["q"]; return Q


def pair_report(name, D, pairs, sfxs, held_file=True, good=1.0):
    for lab, (bs, vs, bp, vp) in sfxs.items():
        B = [arm(D, b, bs, bp, held_file) for b, _ in pairs]; V = [arm(D, v, vs, vp, held_file) for _, v in pairs]
        if any(x is None for x in B + V):
            print(f"   {name:8s} {lab:9s} missing"); continue
        qb = np.concatenate([full(x) for x in B]); qv = np.concatenate([full(x) for x in V]); d = qv - qb
        t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
        line = (f"   {name:8s} {lab:9s} N {len(qb)} | base Q {qb.mean():.2f} good {np.mean(qb >= good):5.1%} | v2 Q {qv.mean():.2f} good {np.mean(qv >= good):5.1%}"
                f" ({np.mean(qv >= good) / max(np.mean(qb >= good), 1e-9):.2f}x) | paired {d.mean():+.3f} (t {t:+.1f}) seeds " +
                " / ".join(f"{(full(v) - full(b)).mean():+.3f}" for b, v in zip(B, V)))
        if all(x["sm"] is not None for x in B + V):
            qa = np.concatenate([x["q"] for x in V]); sa = np.concatenate([x["sm"] for x in V]); qb2 = np.concatenate([x["q"] for x in B]); sb = np.concatenate([x["sm"] for x in B])
            m, se, ratio = matched(qa, sa, qb2, sb); line += f" | equal S_min {m:+.2f} +- {se:.2f} ({ratio:.2f}x; S_min {B[0]['sm_src']})"
        print(line)


def hf(F):
    X = F[:, [I[n] for n in HFW]]; return np.nan_to_num((X - np.nanmean(X, 0)) / np.nanstd(X, 0)) @ np.array(list(HFW.values()))


def feats(D, a, gfile):
    c = f"{R}/res_{D}/hf3_{a}.npz"
    if not os.path.exists(c):
        np.savez(c, F=features(gfile, (0, 1, 0), (0, 0, 0)))
    return np.load(c)["F"]


def desc_report(name, D, arms, sfx, psfx, held_file=True):
    X = [arm(D, a, sfx, psfx, held_file) for a in arms]
    if any(x is None or x["sm"] is None for x in X):
        print(f"   {name:22s} {sfx:4s} missing"); return
    q = np.concatenate([x["q"] for x in X]); sm = np.concatenate([x["sm"] for x in X])
    F = np.concatenate([feats(D, a, x["file"] if held_file else f"{R}/grasps/{D}/{a}_offref.npz") for a, x in zip(arms, X)])
    tm = np.concatenate([[f"{k}:{t}" for t in x["tmpl"]] for k, x in enumerate(X)]); T = sorted(set(tm)); tid = np.array([T.index(t) for t in tm])
    s = hf(F); cell = lambda v: f"{tval(q, v, sm, tid)[1]:+5.1f}"
    print(f"   {name:22s} {sfx:4s} n {len(q)} Q {q.mean():.2f} | tmpl FE: HF {cell(s)} " + " ".join(f"{n} {cell(F[:, I[n]])}" for n in DESC))


if __name__ == "__main__":
    SH = [f"{g}_s{s}" for g in ("fc", "tqb", "fcst", "tqbst") for s in (81, 82)]
    print("== rule (Shadow Exp D / E): structure arms vs plain")
    for name, D, sd in (("Exp D", "dtq", ("dv2", "d")), ("Exp E", "dtqo", ("e", "e"))):
        for lab, (s, p) in (("16 its", sd), ("C", ("C", sd[1]))):
            X = [arm(D, a, s, p) for a in SH]
            if any(x is None for x in X):
                print(f"   {name} {lab}: missing"); continue
            q = [x["q"] for x in X]; sm = [x["sm"] for x in X]; st = np.concatenate(q[4:]); pl = np.concatenate(q[:4])
            m, se, ratio = matched(st, np.concatenate(sm[4:]), pl, np.concatenate(sm[:4]))
            print(f"   {name} {lab:6s}: plain Q {pl.mean():.2f}, rule Q {st.mean():.2f} (raw {st.mean() / pl.mean():.2f}x), equal S_min {m:+.2f} +- {se:.2f} ({ratio:.2f}x; S_min {X[0]['sm_src']})")
    print("== v2 objective vs base (paired by source grasp)")
    pair_report("Shadow", "dtq", [("fcbase_s121", "fcv2_s121"), ("fcbase_s122", "fcv2_s122")], {"16 its": ("iv2", "n", "i", "n"), "C": ("C", "C", "i", "n")})
    pair_report("Allegro", "al", [("base_s141", "v2_s141"), ("base_s142", "v2_s142")], {"16 its": ("kv2", "n", "k", "n"), "C": ("C", "C", "k", "n")})
    pair_report("LEAP", "lp", [("base_s151", "v2_s151"), ("base_s152", "v2_s152")], {"16 its": ("l", "n", "l", "n"), "C": ("C", "C", "l", "n")})
    pair_report("Dex3-1", "d3", [("base_s191", "v2_s191"), ("base_s192", "v2_s192")], {"16 its": ("q", "q", "q", "q"), "C": ("C", "C", "q", "q")})
    pair_report("MANO", "mn", [("base_s201", "v2_s201"), ("base_s202", "v2_s202")], {"C": ("C", "C", "C", "C")}, held_file=False)
    print("== descriptors (t, Q ~ x + S_min + arm x template FE; prox < 0 = proximal better)")
    for name, D, arms, sd in (("Shadow D", "dtq", SH, ("dv2", "d")), ("Shadow E (same hand)", "dtqo", SH, ("e", "e")),
                              ("Allegro K base", "al", ["base_s141", "base_s142"], ("kv2", "k")), ("LEAP L base", "lp", ["base_s151", "base_s152"], ("l", "l")),
                              ("Dex3-1 Q base", "d3", ["base_s191", "base_s192"], ("q", "q"))):
        desc_report(name, D, arms, sd[0], sd[1]); desc_report(name, D, arms, "C", sd[1])
    desc_report("MANO base", "mn", ["base_s201", "base_s202"], "C", "C", held_file=False)
    desc_report("MANO base+v2", "mn", ["base_s201", "v2_s201", "base_s202", "v2_s202"], "C", "C", held_file=False)
    print("== MANO arms")
    for a in ("base_s201", "v2_s201", "base_s202", "v2_s202"):
        x = arm("mn", a, "C", "C", False)
        if x is not None:
            print(f"   {a}: generated {x['N']}, held to torque {x['held'].mean():.0%}, Q {x['q'].mean():.2f}, Q >= 1 {np.mean(x['q'] >= 1):.0%}, capped {np.mean(x['q'] >= 6):.0%}")
