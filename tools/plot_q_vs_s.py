"""Protocol B (A8.47 / A8.50): torque tolerance Q vs grip stability S_min, one figure per hand, one panel per arm (small
multiples). Dots = grasps; thick line = median Q in S_min bins (arm colour); grey dashed = the base arm's binned median, so the
panels compare arms at equal grip stability. Q = min of the + / - tolerance (0 if dropped before the torque); S_min = the
weakest of the six pushes (100 N cap). The torque cap ("Q at max") is read from the result files.

usage (dga env, repo root):
    python tools/plot_q_vs_s.py x                               # chuck axis, res_sqb/ (scripts/run_sqb.sh), arms base cap rec
    python tools/plot_q_vs_s.py y                               # handle axis, res_sqb_y/ (scripts/run_sqb_axis.sh)
    python tools/plot_q_vs_s.py y --arms base rec r16y          # any arms with <res>/<arm>_<hand>_unisq_torque_{pos,neg}.npz
    python tools/plot_q_vs_s.py y --tag _bl --arms base r16y --object "stick blender"
options: --res <dir> (default res_sqb for x, res_sqb_<axis><tag> otherwise), --out <dir> (default figs/q_vs_s_<axis><tag>),
         --hands shadow allegro leap dex3 mano
"""
import argparse, ast, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{R}/tools")
from two_stage import load, two_stage

ap = argparse.ArgumentParser()
ap.add_argument("axis", choices=["x", "y", "z"]); ap.add_argument("--tag", default="")
ap.add_argument("--arms", nargs="+", default=["base", "cap", "rec"]); ap.add_argument("--hands", nargs="+", default=["shadow", "allegro", "leap", "dex3", "mano"])
ap.add_argument("--res", default=""); ap.add_argument("--out", default=""); ap.add_argument("--object", default="drill")
args = ap.parse_args()
RES = args.res or (f"{R}/res_sqb" if args.axis == "x" and not args.tag else f"{R}/res_sqb_{args.axis}{args.tag}")
OUT = args.out or f"{R}/figs/q_vs_s_{args.axis}{args.tag}"
DIRS = ["px", "nx", "py", "ny", "pz", "nz"]
HN = {"shadow": "Shadow", "allegro": "Allegro", "leap": "LEAP", "dex3": "Dex3-1", "mano": "MANO"}
LABEL = {"base": "base (no capacity term)", "cap": "cap (Exp Z term)", "rec": "rec (Exp AA term, 800 steps)",
         "r16": "r16 (Exp AB, 1600 steps)", "r16y": "r16y (1600 steps, objective about y)"}
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#8e5bd6"]    # fixed order per arm, never cycled
COL = {a: PAL[i] for i, a in enumerate(["base", "rec", "cap", "r16y", "r16"])}
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
BINS = np.array([0, 5, 10, 15, 20, 30, 40, 60, 80, 100.01])


def arm(a, h):
    S = f"{RES}/{a}_{h}"
    if not (os.path.exists(f"{S}_unisq_torque_neg.npz") and os.path.exists(f"{S}_force_nz.npz")):
        return None
    r = two_stage([f"{S}_unisq_torque_pos.npz"], [f"{S}_unisq_torque_neg.npz"])
    sm = np.min(np.stack([load([f"{S}_force_{d}.npz"])[0] for d in DIRS]), 0)
    tmax = float(ast.literal_eval(str(np.load(f"{S}_unisq_torque_pos.npz", allow_pickle=True)["args"]))["tau_max"])
    return np.minimum(sm, 100.0), np.where(r["held"], r["both"], 0.0), tmax


def binned(s, q):
    x, y = [], []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        m = (s >= lo) & (s < hi)
        if m.sum() >= 8:
            x.append(np.median(s[m])); y.append(np.median(q[m]))
    return np.array(x), np.array(y)


plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})
os.makedirs(OUT, exist_ok=True); done = 0
for h in args.hands:
    D = {a: arm(a, h) for a in args.arms}; D = {a: v for a, v in D.items() if v is not None}
    if not D:
        print(f"{h}: no results in {RES}"); continue
    ref = D.get("base"); ymax = max(v[1].max() for v in D.values()) * 1.05 + 0.1
    bx, by = binned(ref[0], ref[1]) if ref is not None else (None, None)
    arms = [a for a in args.arms if a in D]
    fig, axs = plt.subplots(1, len(arms), figsize=(4.2 * len(arms), 3.8), sharex=True, sharey=True, squeeze=False)
    for ax, a in zip(axs[0], arms):
        s, q, tmax = D[a]; c = COL.get(a, INK)
        ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.scatter(s, q, s=10, color=c, alpha=0.35, linewidths=0)
        if a != "base" and bx is not None:
            ax.plot(bx, by, color=INK2, lw=1.5, ls="--", label="base, median")
        x, y = binned(s, q); ax.plot(x, y, color=c, lw=2.2, label="this arm, median"); ax.plot(x, y, "o", color=c, ms=5, mec="white", mew=1.5)
        ax.set_title(LABEL.get(a, a), color=INK, fontsize=11, loc="left")
        ax.text(0.02, 0.97, f"n = {len(q)}\nmean Q {q.mean():.2f} N·m\nmedian S_min {np.median(s):.0f} N\nQ at the {tmax:g} N·m cap: {np.mean(q >= tmax - 1e-3):.0%}",
                transform=ax.transAxes, ha="left", va="top", fontsize=8.5, color=INK)
        ax.set_xlim(-2, 102); ax.set_ylim(-0.1, ymax); ax.set_xlabel("grip stability S_min [N]")
        ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.70), fontsize=8, frameon=False, labelcolor=INK)
    axs[0][0].set_ylabel(f"torque tolerance Q, {args.axis} axis [N·m]")
    fig.suptitle(f"{HN.get(h, h)}: torque tolerance about {args.axis} vs grip stability (protocol B, {args.object})", x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout(); f = f"{OUT}/q_vs_s_{args.axis}{args.tag}_{h}.png"; fig.savefig(f, dpi=130); plt.close(fig); print(f); done += 1
print(f"{done} figures -> {OUT}")
