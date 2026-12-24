"""Per-grasp torque capacity from a ramp run of sim/drill_test.py (--schedule ramp), and how it explains the
gear-change results.

capacity of a trial = motor torque at the first logged step where the drill leaves 2 cm / 10 deg of its post-close
pose (0 if it already fails while only holding the weight; censored at the ramp maximum if it never fails).
capacity of a grasp = median over its --n_profiles identical ramp copies.

Then, for every gear-change result file given with --results, a trial is "feasible" if the grasp's capacity is at
least the highest torque level of the trial's profile, and success is split by feasibility.

usage: python tools/grasp_capacity.py --ramp res_handle/cap_b2.npz [--ramp res_handle/cap_b3.npz]
           --results res_handle/off_hi_b2.npz res_rl/off_oracle.npz ...
"""
import argparse
import os
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--ramp", nargs="+", required=True)
p.add_argument("--results", nargs="*", default=[])
p.add_argument("--out", default=None, help="save per-grasp capacities (npz)")
a = p.parse_args()


def capacity(f):
    d = np.load(f, allow_pickle=True)
    stride = int(d["ts_stride"])
    pos, rot, tau = d["ts_pos_err"], d["ts_rot_err"], d["ts_tau"]
    n_hold = pos.shape[1] - tau.shape[1]
    bad = (pos >= 0.02) | (rot >= 10.0)
    cap = np.full(len(pos), float(tau[:, -1].max()))       # never failed -> censored at ramp max
    censored = np.ones(len(pos), bool)
    first = np.where(bad.any(1), bad.argmax(1), -1)
    for i, k in enumerate(first):
        if k < 0:
            continue
        censored[i] = False
        cap[i] = 0.0 if k < n_hold else tau[i, k - n_hold]
    gi = d["grasp_idx"]
    G = gi.max() + 1
    cg = np.array([np.median(cap[gi == g]) for g in range(G)])
    spread = np.array([np.ptp(cap[gi == g]) for g in range(G)])
    cens = np.array([censored[gi == g].all() for g in range(G)])
    return cg, spread, cens, float(tau[:, -1].max()), stride


caps = {}
for f in a.ramp:
    cg, spread, cens, tmax, _ = capacity(f)
    name = os.path.basename(f).replace(".npz", "")
    caps[name] = cg
    print(f"\n=== {name}: {len(cg)} grasps, ramp 0 -> {tmax:g} Nm ===")
    print(f"  fail while holding weight only (cap 0): {np.sum(cg == 0)}")
    for t in [0.5, 1, 2, 3, 4]:
        print(f"  capacity >= {t:>3} Nm : {np.sum(cg >= t):3d} / {len(cg)}  ({100 * np.mean(cg >= t):5.1f}%)")
    print(f"  never failed up to {tmax:g} Nm: {cens.sum()}")
    print(f"  median capacity {np.median(cg):.2f} Nm | quartiles {np.percentile(cg, 25):.2f} / {np.percentile(cg, 75):.2f}")
    print(f"  repeat spread (max-min over copies) median {np.median(spread):.2f} Nm, max {spread.max():.2f}")

ref = list(caps)[0]
cg = caps[ref]
if a.out:
    np.savez(a.out, **caps)
if a.results:
    print(f"\n=== gear-change success split by feasibility (capacity from {ref}) ===")
    print(f"{'result':28s} {'all':>7s} {'feasible':>16s} {'infeasible':>16s}")
    union = None
    for f in a.results:
        d = np.load(f, allow_pickle=True)
        gi, pi, s = d["grasp_idx"], d["profile_idx"], d["success_strict"].astype(bool)
        if "tau_seq" in d.files:
            pmax = d["tau_seq"].max(1)
        else:
            pmax = np.array([np.max(d["ts_tau"][pi == j]) for j in range(pi.max() + 1)])
        feas = cg[gi] >= pmax[pi]
        union = s if union is None else union | s
        print(f"{os.path.basename(f):28s} {100 * s.mean():6.1f}% "
              f"{100 * s[feas].mean():6.1f}% (n={feas.sum():3d}) {100 * s[~feas].mean():6.1f}% (n={(~feas).sum():3d})")
    print(f"{'any method':28s} {100 * union.mean():6.1f}% "
          f"{100 * union[feas].mean():6.1f}% (n={feas.sum():3d}) {100 * union[~feas].mean():6.1f}% (n={(~feas).sum():3d})")
