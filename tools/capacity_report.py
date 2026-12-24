"""Static torque capacity of grasp sets (rl/eval.py --scripted zero --ramp 3 --profiles 4).

Capacity of a trial = motor torque at the first step the drill leaves 2 cm / 10 deg of its release pose;
0 if it already failed before the motor started (did not hold the weight); 3.0 (censored, ">= 3") if it never failed.
Capacity of a grasp = median over its copies. Sets are different grasps, so comparisons are unpaired: 95% CIs by
resampling grasps (5000, seed 0) independently in each set.

usage: python tools/capacity_report.py name=res_rl/cap_x.npz ... [--ref name]
"""
import sys
import numpy as np

args = [a for a in sys.argv[1:] if "=" in a]
ref = sys.argv[sys.argv.index("--ref") + 1] if "--ref" in sys.argv else args[0].split("=")[0]
rng = np.random.default_rng(0)
TH = [0.5, 1.0, 1.5, 2.5]


def caps(f):
    d = np.load(f, allow_pickle=True)
    tp, tr, tau, gi = d["ts_pos_err"], d["ts_rot_err"], d["ts_tau"], d["grasp_idx"]
    k_on = tp.shape[1] - tau.shape[1]  # rows before motor onset
    bad = (tp >= 0.02) | (tr >= 10); first = np.where(bad.any(1), bad.argmax(1), 10 ** 6)
    c = np.full(len(tp), 3.0); c[first < k_on] = 0.0
    mid = (first >= k_on) & (first < 10 ** 6); c[mid] = tau[mid, np.minimum(first[mid] - k_on, tau.shape[1] - 1)]
    return np.array([np.median(c[gi == g]) for g in range(gi.max() + 1)])


def stats(c):
    out = {"median": np.median(c), "held": np.mean(c > 0), "median|held": np.median(c[c > 0]) if (c > 0).any() else 0.0}
    out.update({f">={t}": np.mean(c >= t) for t in TH})
    return out


C = {a.split("=")[0]: caps(a.split("=")[1]) for a in args}
keys = list(stats(C[ref]).keys())
B = 5000
boots = {n: [stats(c[rng.integers(0, len(c), len(c))]) for _ in range(B)] for n, c in C.items()}
print(f"{'set':10s} {'n':>4s} " + " ".join(f"{k:>16s}" for k in keys))
for n, c in C.items():
    s = stats(c); row = f"{n:10s} {len(c):4d} "
    for k in keys:
        unit = "Nm" if "median" in k else "%"
        v = s[k] if unit == "Nm" else 100 * s[k]
        row += f"{v:13.2f}{unit:>3s}" if unit == "Nm" else f"{v:15.0f}%"
    print(row)
print(f"\ndifference vs {ref} (95% CI, unpaired grasp resampling)")
for n in C:
    if n == ref:
        continue
    row = f"{n:10s}      "
    for k in keys:
        d = np.array([b[k] for b in boots[n]]) - np.array([b[k] for b in boots[ref]])
        diff = stats(C[n])[k] - stats(C[ref])[k]; sc = 1 if "median" in k else 100
        row += f" {sc * diff:+5.2f}[{sc * np.percentile(d, 2.5):+.1f},{sc * np.percentile(d, 97.5):+.1f}]".rjust(17)
    print(row)
