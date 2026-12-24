"""Why does the capacity objective rarely raise Q (A8.39 / A8.40)? Capacity variants (scripts/run_capdiag.sh):
  A tol 1.5 mm, 1 point per link (original)   B tol 0.5 mm   C tol 0.2 mm   D tol 0.5 mm, up to 3 one-sided points per link
Per variant:
  validity   t of capacity in Q ~ z(cap) + S_min + S_min^2 + template FE on the original-Dexonomy sets (Exp X grip base set,
             Exp Z drill base arm) -- a better variant predicts at least as well
  gaming     base -> cap change of the variant's capacity (median ratio) next to the actual Q change at equal S_min (H3
             regression of Exp Y / Z); a variant the objective cannot game should rise where Q rose (MANO) and much less elsewhere
  forces     (variant A) force-weighted mean gap of the LP's contacts and the force share on contacts with a gap > 0.5 mm,
             base vs cap: does the optimised capacity lean on contacts that do not touch?
usage (dga env, repo root): python tools/capdiag_analysis.py
"""
import os, sys
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{R}/tools")
from two_stage import load, two_stage
DIRS = ["px", "nx", "py", "ny", "pz", "nz"]; HANDS = ["shadow", "allegro", "leap", "dex3", "mano"]; VARS = "ABCD"


def qs(D, a, grasps):
    S = f"{R}/res_{D}/{a}_C"; r = two_stage([f"{S}_unisq_torque_pos.npz"], [f"{S}_unisq_torque_neg.npz"])
    tm = [str(t) for t in np.load(grasps, allow_pickle=True)["tmpl"]]; T = sorted(set(tm))
    return np.where(r["held"], r["both"], 0.0), np.min(np.stack([load([f"{S}_force_{d}.npz"])[0] for d in DIRS]), 0), np.array([T.index(t) for t in tm])


def tfit(y, x, sm, fe):
    z = (sm - sm.mean()) / (sm.std() + 1e-9); A = np.c_[(x - x.mean()) / (x.std() + 1e-9), z, z ** 2, np.eye(fe.max() + 1)[fe]]
    b = np.linalg.lstsq(A, y, rcond=None)[0]; e = y - A @ b; cov = e @ e / (len(y) - A.shape[1]) * np.linalg.pinv(A.T @ A)
    return b[0] / np.sqrt(cov[0, 0])


def h3(D, h):
    (qa, sa, _), (qb, sb, _) = qs(D, f"base_{h}", f"{R}/grasps/{D[-1]}/base_{h}_test.npz"), qs(D, f"cap_{h}", f"{R}/grasps/{D[-1]}/cap_{h}_test.npz")
    y = np.r_[qa, qb]; s = np.r_[sa, sb]; z = (s - s.mean()) / s.std(); a = np.r_[np.zeros(len(qa)), np.ones(len(qb))]
    A = np.c_[a, np.ones_like(z), z, z ** 2]; b = np.linalg.lstsq(A, y, rcond=None)[0]; return b[0]


def cv(D, v, a, h):
    f = f"{R}/res_{D}/cap{v}_{a}_{h}.npz"; return np.load(f) if os.path.exists(f) else None


if __name__ == "__main__":
    print("== validity: t of capacity (Q ~ cap + S_min + S_min^2 + template FE), original Dexonomy grasps")
    for lab, D, a, gfile in (("grip  (Exp X)", "x", "gen_{h}", "grasps/x/gen_{h}_test.npz"), ("drill (Exp Z)", "z", "base_{h}", "grasps/z/base_{h}_test.npz")):
        for h in HANDS:
            q, sm, fe = qs(D, a.format(h=h), f"{R}/{gfile.format(h=h)}")
            cells = []
            for v in VARS:
                f = f"{R}/res_{D}/cap{v}_{a.format(h=h)}.npz"
                cells.append(f"{v} {tfit(q, np.load(f)['cap'], sm, fe):+5.1f}" if os.path.exists(f) else f"{v}   -  ")
            print(f"   {lab} {h:8s} " + "  ".join(cells))
    print("== gaming: capacity median ratio cap / base per variant, vs actual Q gain at equal S_min (H3 regression, N m)")
    for lab, D in (("grip  (Exp Y)", "y"), ("drill (Exp Z)", "z")):
        for h in HANDS:
            cells = []
            for v in VARS:
                b, c = cv(D, v, "base", h), cv(D, v, "cap", h)
                cells.append(f"{v} {np.median(c['cap']) / max(np.median(b['cap']), 1e-6):4.2f}x" if b is not None and c is not None else f"{v}   -  ")
            print(f"   {lab} {h:8s} " + "  ".join(cells) + f" | H3 {h3(D, h):+.2f}")
    print("== forces (variant A): force-weighted mean gap of the LP contacts [mm] and force share on contacts with gap > 0.5 mm")
    for lab, D in (("grip  (Exp Y)", "y"), ("drill (Exp Z)", "z")):
        for h in HANDS:
            b, c = cv(D, "A", "base", h), cv(D, "A", "cap", h)
            if b is None or c is None:
                continue
            print(f"   {lab} {h:8s} gap base {np.nanmedian(b['gap_w']) * 1000:.2f} -> cap {np.nanmedian(c['gap_w']) * 1000:.2f} mm | "
                  f"far share base {np.nanmean(b['far_share']):.0%} -> cap {np.nanmean(c['far_share']):.0%} | active contacts {np.median(b['n_active']):.0f} -> {np.median(c['n_active']):.0f}")
    print("== matched on capacity (variant A, |d cap| <= 10%, 1-to-1): Q and LP force pattern of cap-arm grasps vs base-arm grasps with the same capacity")
    for lab, D in (("grip  (Exp Y)", "y"), ("drill (Exp Z)", "z")):
        for h in HANDS:
            b, c = cv(D, "A", "base", h), cv(D, "A", "cap", h)
            if b is None or c is None:
                continue
            qb, sb, _ = qs(D, f"base_{h}", f"{R}/grasps/{D}/base_{h}_test.npz"); qc, sc, _ = qs(D, f"cap_{h}", f"{R}/grasps/{D}/cap_{h}_test.npz")
            used = np.zeros(len(qb), bool); pairs = []
            for i in np.argsort(-c["cap"]):
                if c["cap"][i] <= 0.05:
                    continue
                d = np.abs(b["cap"] - c["cap"][i]) / c["cap"][i]; d[used] = np.inf; j = int(np.argmin(d))
                if d[j] <= 0.10:
                    used[j] = True; pairs.append((i, j))
            if len(pairs) < 10:
                print(f"   {lab} {h:8s} only {len(pairs)} pairs"); continue
            i, j = np.array(pairs).T; dq = qc[i] - qb[j]
            print(f"   {lab} {h:8s} {len(pairs):3d} pairs, capacity {np.median(c['cap'][i]):.2f} | Q cap {qc[i].mean():.2f} vs base {qb[j].mean():.2f} "
                  f"(d {dq.mean():+.2f}, t {dq.mean() / (dq.std(ddof=1) / np.sqrt(len(dq))):+.1f}) | S_min {sc[i].mean():.1f} vs {sb[j].mean():.1f} N | "
                  f"far share {np.nanmean(c['far_share'][i]):.0%} vs {np.nanmean(b['far_share'][j]):.0%} | gap {np.nanmedian(c['gap_w'][i]) * 1000:.2f} vs {np.nanmedian(b['gap_w'][j]) * 1000:.2f} mm | "
                  f"active {np.median(c['n_active'][i]):.0f} vs {np.median(b['n_active'][j]):.0f}")
