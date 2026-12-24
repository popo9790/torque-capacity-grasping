"""Experiment R analysis (scripts/run_expR.sh): do the hand-agnostic structure descriptors predict torque capacity on every
hand once the squeeze is at full strength (delta 0.3: each flexion joint at its own torque limit)?
Per data set and squeeze (default vs R): Q, share held until the torque starts, share Q >= 0.5, share capped (Q = 3), frozen share (no motion at all), then
t values of Q ~ z(x) + S_min + fixed effects, with arm FE and with arm x template FE, for the pre-registered HF score
(weights of A8.15) and the descriptors. Repeated on stage 2 (grasps held until the torque; the hard squeeze can eject the object). Shadow sets also: structure-arm vs plain-arm contrast at equal S_min.
usage (dga env, repo root): python tools/expR_analysis.py
"""
import os, sys
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{R}/tools")
from two_stage import load, two_stage
from handfree_features import NAMES
from handfree_analysis import tval
from v2_compare import matched
DIRS = ["px", "nx", "py", "ny", "pz", "nz"]; I = {n: i for i, n in enumerate(NAMES)}
SH = [f"{g}_s{s}" for g in ("fc", "tqb", "fcst", "tqbst") for s in (81, 82)]
# name: (dir, default torque suffix, push suffix, arms); R suffix = push suffix + "R"
SETS = {"Shadow D": ("dtq", "dv2", "d", SH), "Shadow E (same hand)": ("dtqo", "e", "e", SH),
        "Allegro K": ("al", "kv2", "k", ["base_s141", "base_s142"]), "LEAP L": ("lp", "l", "l", ["base_s151", "base_s152"]),
        "Dex3-1 Q": ("d3", "q", "q", ["base_s191", "base_s192"])}
HFW = {"R": 0.008, "opp": 0.182, "prox": -0.030, "prox_opp": -0.105, "nchain": 0.073}
DESC = ("opp", "prox", "prox_rest", "span", "R", "leaf_rest")


def data(D, tsfx, psfx, arms):
    q, sm, F, arm, tm, frz, hd = [], [], [], [], [], [], []
    for k, a in enumerate(arms):
        S = f"{R}/res_{D}/{a}"
        r = two_stage([f"{S}_{tsfx}_unisq_torque_pos.npz"], [f"{S}_{tsfx}_unisq_torque_neg.npz"]); q.append(np.where(r["held"], r["both"], 0.0)); hd.append(r["held"])
        fz = [];
        for t in ("pos", "neg"):
            z = np.load(f"{S}_{tsfx}_unisq_torque_{t}.npz"); fz.append(np.mean((z["max_rot"] == 0) & (z["max_pos"] == 0)))
        frz.append(np.mean(fz))
        sm.append(np.min(np.stack([load([f"{S}_{psfx}_force_{d}.npz"])[0] for d in DIRS]), 0))
        F.append(np.load(f"{R}/res_{D}/hf3_{a}.npz")["F"]); arm.append(np.full(len(q[-1]), k))
        tm.append([f"{k}:{t}" for t in np.load(f"{R}/grasps/{D}/{a}_held.npz", allow_pickle=True)["tmpl"]])
        assert len(F[-1]) == len(q[-1]) == len(sm[-1]), (D, a)
    tm = np.concatenate(tm); T = sorted(set(tm))
    return np.concatenate(q), np.concatenate(sm), np.concatenate(F), np.concatenate(arm), np.array([T.index(t) for t in tm]), np.mean(frz), np.concatenate(hd)


def hf_score(F):
    X = F[:, [I[n] for n in HFW]]; w = np.array(list(HFW.values()))
    return np.nan_to_num((X - np.nanmean(X, 0)) / np.nanstd(X, 0)) @ w


if __name__ == "__main__":
    for name, (D, tsfx, psfx, arms) in SETS.items():
        print(f"== {name} (res_{D}, {len(arms)} arms)")
        for lab, sfx in (("default", tsfx), ("R full", psfx + "R")):
            if not all(os.path.exists(f"{R}/res_{D}/{a}_{sfx}_unisq_torque_neg.npz") for a in arms):
                print(f"   {lab:8s} missing"); continue
            q, sm, F, arm, tid, frz, hd = data(D, sfx, psfx, arms); s = hf_score(F)
            cell = lambda x, g: f"{tval(q, x, sm, g)[1]:+5.1f}"
            print(f"   {lab:8s} n {len(q)} Q {q.mean():.2f} >=0.5 {(q >= 0.5).mean():3.0%} capped {(q >= 3).mean():3.0%} frozen {frz:.1%}"
                  f" | arm FE: HF {cell(s, arm)} " + " ".join(f"{n} {cell(F[:, I[n]], arm)}" for n in DESC)
                  + f" | tmpl FE: HF {cell(s, tid)} " + " ".join(f"{n} {cell(F[:, I[n]], tid)}" for n in DESC))
            h1 = lambda x, g: f"{tval(hd.astype(float), x, sm, g)[1]:+5.1f}"     # stage 1: survives the squeeze until the torque
            print(f"            stage 1 held-to-torque ~ x | tmpl FE: HF {h1(s, tid)} " + " ".join(f"{n} {h1(F[:, I[n]], tid)}" for n in DESC))
            q, sm, F, arm, tid, s = q[hd], sm[hd], F[hd], arm[hd], tid[hd], s[hd]       # stage 2: held until the torque
            print(f"            stage 2 (held to torque {hd.mean():3.0%}, n {hd.sum()}) Q {q.mean():.2f} | arm FE: HF {cell(s, arm)} "
                  + " ".join(f"{n} {cell(F[:, I[n]], arm)}" for n in DESC) + f" | tmpl FE: HF {cell(s, tid)} " + " ".join(f"{n} {cell(F[:, I[n]], tid)}" for n in DESC))
            q, sm, F, arm, tid, frz, hd = data(D, sfx, psfx, arms)
            if len(arms) == 8:      # structure arms (fcst, tqbst) vs plain (fc, tqb), equal S_min matching
                st = arm >= 4; m, se, ratio = matched(q[st], sm[st], q[~st], sm[~st])
                print(f"            rule arms vs plain: raw {q[st].mean() / q[~st].mean():.2f}x, equal S_min {m:+.2f} +- {se:.2f} ({ratio:.2f}x)")
