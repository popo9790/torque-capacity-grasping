"""Protocol B: torque tolerance Q vs grip stability S_min with the equal-S_min regression lines, one panel per hand, all arms
overlaid. Model per hand (as tools/sqb_analysis.py / pushsq_analysis.versus, all arms at once): Q ~ arm + z + z^2,
z = standardised S_min; the drawn curves are therefore parallel and the vertical gap between two curves is the equal-S_min
effect. The legend gives each arm's pairwise effect vs base (regression t, the number used in REPORT). Last panel: pooled
over hands (hand-specific intercept and curve, common arm effect).

usage (dga env, repo root):
  python tools/plot_q_vs_s_reg.py --res res_sqb_mix_gmix --gdir grasps/gmix --phi 0 30 --arms base r16x r16y r16xy \
      --title "grip, torque within 30 deg of x (A8.57 mix test)" --out figs/reg_grip_x_mix.png
  python tools/plot_q_vs_s_reg.py --res res_sqb_y_g --arms base r16y --title "grip about y (A8.54)" --out figs/reg_grip_y.png
--phi lo hi keeps the grasps whose torque direction (key tq_theta of <gdir>/base_<hand>_test.npz) is lo-hi deg from x.
"""
import argparse, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{R}/tools")
from two_stage import load, two_stage
from pushsq_analysis import versus, pooled, ols

ap = argparse.ArgumentParser()
ap.add_argument("--res", required=True); ap.add_argument("--gdir", default="")
ap.add_argument("--phi", type=float, nargs=2, default=None); ap.add_argument("--arms", nargs="+", default=["base", "r16y"])
ap.add_argument("--hands", nargs="+", default=["shadow", "allegro", "leap", "dex3", "mano"])
ap.add_argument("--title", default=""); ap.add_argument("--out", required=True)
args = ap.parse_args()
DIRS = ["px", "nx", "py", "ny", "pz", "nz"]
HN = {"shadow": "Shadow", "allegro": "Allegro", "leap": "LEAP", "dex3": "Dex3-1", "mano": "MANO"}
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#8e5bd6"]   # fixed order per arm, never cycled
COL = {a: PAL[i] for i, a in enumerate(["base", "r16x", "r16y", "r16xy", "r16"])}
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def arm(a, h, keep):
    S = f"{R}/{args.res}/{a}_{h}"
    if not (os.path.exists(f"{S}_unisq_torque_neg.npz") and os.path.exists(f"{S}_force_nz.npz")):
        return None
    r = two_stage([f"{S}_unisq_torque_pos.npz"], [f"{S}_unisq_torque_neg.npz"])
    sm = np.minimum(np.min(np.stack([load([f"{S}_force_{d}.npz"])[0] for d in DIRS]), 0), 100.0)
    q = np.where(r["held"], r["both"], 0.0)
    return dict(q=q[keep], sm=sm[keep]) if keep is not None else dict(q=q, sm=sm)


def fit(D):   # Q ~ arm dummies + 1 + z + z^2 (z over all arms of this hand) -> curve per arm on a grid
    arms = list(D); y = np.concatenate([D[a]["q"] for a in arms]); s = np.concatenate([D[a]["sm"] for a in arms])
    mu, sd = s.mean(), s.std(); z = (s - mu) / sd; lab = np.concatenate([[i] * len(D[a]["q"]) for i, a in enumerate(arms)])
    X = np.c_[[(lab == i).astype(float) for i in range(1, len(arms))]].T if len(arms) > 1 else np.zeros((len(y), 0))
    b, _ = ols(y, np.c_[X, np.ones_like(z), z, z ** 2]); k = len(arms) - 1
    g = np.linspace(s.min(), s.max(), 100); zg = (g - mu) / sd; base = b[k] + b[k + 1] * zg + b[k + 2] * zg ** 2
    return g, {a: base + (b[i - 1] if i else 0.0) for i, a in enumerate(arms)}


plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})
n = len(args.hands) + 1; nc = 3; nr = (n + nc - 1) // nc
fig, axs = plt.subplots(nr, nc, figsize=(4.6 * nc, 3.9 * nr), squeeze=False); axs = axs.ravel()
P = {a: [] for a in args.arms[1:]}; ALL = {}
for ax, h in zip(axs, args.hands):
    keep = None
    if args.phi:
        th = np.load(f"{R}/{args.gdir}/base_{h}_test.npz")["tq_theta"]; phi = np.degrees(np.minimum(th, np.pi - th))
        keep = (phi >= args.phi[0]) & (phi < args.phi[1])
    D = {a: arm(a, h, keep) for a in args.arms}; D = {a: v for a, v in D.items() if v is not None}
    if "base" not in D:
        ax.set_axis_off(); continue
    ALL[h] = D; g, cur = fit(D)
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for a in D:
        ax.scatter(D[a]["sm"], D[a]["q"], s=9, color=COL.get(a, INK), alpha=0.28, linewidths=0)
    for a in D:
        if a == "base":
            lab = f"base (n {len(D[a]['q'])}, mean Q {D[a]['q'].mean():.2f})"
        else:
            b, t, *_r, p = versus(D["base"], D[a]); P[a].append(p)
            lab = f"{a}: {b:+.2f} N·m (t {t:+.1f})" + (" *" if t > 2 else "")
        ax.plot(g, cur[a], color=COL.get(a, INK), lw=2.2, label=lab)
    ax.set_title(HN.get(h, h), loc="left", color=INK, fontsize=11)
    ax.set_xlim(-2, 102); ax.set_xlabel("grip stability S_min [N]"); ax.set_ylabel("torque tolerance Q [N·m]")
    ax.legend(loc="upper left", fontsize=7.8, frameon=False, labelcolor=INK)
# pooled panel: effect vs base with 2 se bars, pooled over hands
ax = axs[len(args.hands)]; ax.grid(True, axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
rows = [(a, *pooled(P[a])) for a in args.arms[1:] if len(P[a]) > 1]
for i, (a, b, t) in enumerate(rows):
    se = abs(b / t); ax.errorbar(b, i, xerr=2 * se, fmt="o", color=COL.get(a, INK), ms=7, capsize=4, lw=2)
    ax.text(b, i + 0.22, f"{b:+.2f} (t {t:+.1f})", ha="center", va="bottom", fontsize=8.5, color=INK)
ax.axvline(0, color=INK2, lw=1, ls="--"); ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows])
ax.set_ylim(-0.6, len(rows) - 0.3); ax.set_xlabel("vs base at equal S_min [N·m] (± 2 se)")
ax.set_title(f"pooled over {len(ALL)} hands", loc="left", color=INK, fontsize=11)
for ax in axs[len(args.hands) + 1:]:
    ax.set_axis_off()
fig.suptitle(f"Q vs grip stability, regression Q ~ arm + S_min + S_min² (lines parallel; gap = equal-S_min effect): {args.title}",
             x=0.01, ha="left", color=INK, fontsize=11.5)
fig.tight_layout(); os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True); fig.savefig(args.out, dpi=130)
print(args.out); [print(f"   pooled {a}: {b:+.2f} (t {t:+.1f})") for a, b, t in rows]
