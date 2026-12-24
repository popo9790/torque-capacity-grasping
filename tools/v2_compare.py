"""Compare conclusions under the v1 and v2 squeeze directions (torque re-runs; pushes reused). usage: python tools/v2_compare.py D|I|G|H|K"""
import os, sys
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{R}/tools")
from two_stage import two_stage, load
import handfree_analysis as H
DIRS = ["px", "nx", "py", "ny", "pz", "nz"]
EXPS = {"D": ("dtq", "d", [("fc", "fcst"), ("tqb", "tqbst")], [81, 82], H.GRIP),
        "I": ("dtq", "i", [("fcbase", "fcstruct")], [121, 122], H.GRIP),
        "G": ("dtq", "g", [("fc", "tws")], [101, 102], H.GRIP),
        "H": ("dtqd", "h", [("fc", "fcst"), ("fc", "tws")], [111, 112], H.DRILL),
        "K": ("al", "k", [("base", "struct")], [141, 142], H.GRIP)}


def get(D, a, sfx, sfx_push):
    r = two_stage([f"{R}/res_{D}/{a}_{sfx}_unisq_torque_pos.npz"], [f"{R}/res_{D}/{a}_{sfx}_unisq_torque_neg.npz"])
    q = np.where(r["held"], r["both"], 0.0); sm = np.min(np.stack([load([f"{R}/res_{D}/{a}_{sfx_push}_force_{d}.npz"])[0] for d in DIRS]), 0)
    return q, sm


def matched_first(qa, sa, qb, sb):
    """the ORIGINAL matching (error 19): every a-grasp is paired with the FIRST b-grasp of minimal |dS|, so all a-grasps at a
    tied S_min (0, 40 N) share one b partner. Kept to reproduce the pre-registered verdicts (MATCH_LEGACY=1)."""
    j = np.abs(sb[None] - sa[:, None]).argmin(1); ok = np.abs(sb[j] - sa) <= 1; md = qa[ok] - qb[j][ok]
    return md.mean(), md.std() / np.sqrt(ok.sum()), qa[ok].mean() / max(qb[j][ok].mean(), 1e-6)


def matched(qa, sa, qb, sb, tol=1.0):
    """1-to-1 matching at equal S_min (error 19 fixed): each a-grasp vs the MEAN Q of all b-grasps within tol N.
    Returns (mean difference, its standard error, ratio of means). MATCH_LEGACY=1 gives the original matched_first."""
    if os.environ.get("MATCH_LEGACY") == "1":
        return matched_first(qa, sa, qb, sb)
    d = [(q, qb[np.abs(sb - s) <= tol].mean()) for q, s in zip(qa, sa) if (np.abs(sb - s) <= tol).any()]
    d = np.array(d); md = d[:, 0] - d[:, 1]
    return md.mean(), md.std() / np.sqrt(len(md)), d[:, 0].mean() / max(d[:, 1].mean(), 1e-6)


if __name__ == "__main__":
    E = sys.argv[1]; D, sfx, pairs, seeds, ax = EXPS[E]
    for ver, s_t in [("v1", sfx), ("v2", sfx + "v2")]:
        print(f"== Exp {E}, squeeze {ver}")
        groups = sorted({g for p in pairs for g in p})
        dat = {g: [get(D, f"{g}_s{s}", s_t, sfx) for s in seeds] for g in groups}
        for g in groups:
            q = np.concatenate([x[0] for x in dat[g]]); sm = np.concatenate([x[1] for x in dat[g]])
            print(f"   {g:9s} held {len(q):4d} Q {q.mean():.2f} Q>=1 {(q>=1).mean():.0%}  (seeds {' / '.join(f'{x[0].mean():.2f}' for x in dat[g])})")
        for a, b in pairs:
            qa = np.concatenate([x[0] for x in dat[b]]); sa = np.concatenate([x[1] for x in dat[b]]); qb = np.concatenate([x[0] for x in dat[a]]); sb = np.concatenate([x[1] for x in dat[a]])
            m, se, ratio = matched(qa, sa, qb, sb); print(f"   {b} vs {a}: raw {qa.mean() / qb.mean():.2f}x; at equal S_min {m:+.2f} +- {se:.2f} ({ratio:.2f}x)")
        arms = [f"{g}_s{s}" for g in groups for s in seeds]; H.SETS[f"{E}{ver}"] = (D, s_t, arms, ax)
        q, sm, F, cond, arm = H.dataset(f"{E}{ver}"); I = {n: i for i, n in enumerate(H.NAMES)}
        with np.errstate(invalid="ignore"):
            hf2 = (F[:, I["opp"]] >= 120) & (F[:, I["prox_opp"]] <= 0.45); hf2p = hf2 & (F[:, I["leaf_rest"]] <= 0.4) & (F[:, I["n_rest"]] >= 3)
        rules = [("HF2", hf2), ("HF2+", hf2p)] + ([("rule4", cond.sum(1) >= 4)] if cond.any() else [])
        print("   rules (control S_min + arm): " + "; ".join(f"{nm} {H.tval(q, x.astype(float), sm, arm)[0]:+.2f} [t {H.tval(q, x.astype(float), sm, arm)[1]:+.1f}] Q {q[x].mean():.2f} vs {q[~x].mean():.2f}" for nm, x in rules))
