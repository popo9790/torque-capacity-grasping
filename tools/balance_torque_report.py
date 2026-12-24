"""Split static grasp quality into (1) balance and (2) pure torque tolerance.

Input: rl/eval.py --scripted zero --ramp 3 --profiles K --weightless --reref_at_motor (no weight; pose error
re-referenced to the drill pose at motor onset).
  balanced trial  the static grip settled (takeover flag fired before the motor) and the drill stayed within 2 cm /
                  10 deg of its release pose until motor onset -- with no weight and no torque, a failure here means
                  the closing squeeze itself pushes the drill away (unbalanced contact forces)
  torque capacity on balanced trials: motor torque when the drill first leaves 2 cm / 10 deg of its pose AT MOTOR
                  ONSET (3.0 = held the full ramp, censored)
Per grasp: balance rate over copies; capacity = median over its balanced copies (grasps with >= 1 balanced copy).
CIs: grasps resampled (5000, seed 0); differences vs --ref unpaired.

usage: python tools/balance_torque_report.py name=res_rl/capt_x.npz ... [--ref name]
"""
import sys
import numpy as np

args = [a for a in sys.argv[1:] if "=" in a]
ref = sys.argv[sys.argv.index("--ref") + 1] if "--ref" in sys.argv else args[0].split("=")[0]
rng = np.random.default_rng(0)


def per_grasp(f):
    d = np.load(f, allow_pickle=True)
    tp, tr, tau, gi = d["ts_pos_err"], d["ts_rot_err"], d["ts_tau"], d["grasp_idx"]
    k_on = tp.shape[1] - tau.shape[1]
    bad = (tp >= 0.02) | (tr >= 10); first = np.where(bad.any(1), bad.argmax(1), 10 ** 6)
    take = np.nan_to_num(d["take_t"], nan=99.0)
    bal = (take < 2.0) & (first >= k_on)
    cap = np.full(len(tp), 3.0); mid = bal & (first < 10 ** 6)
    cap[mid] = tau[mid, np.minimum(first[mid] - k_on, tau.shape[1] - 1)]
    G = gi.max() + 1
    b = np.array([bal[gi == g].mean() for g in range(G)])
    c = np.array([np.median(cap[(gi == g) & bal]) if (bal[gi == g]).any() else np.nan for g in range(G)])
    return b, c


def stats(b, c):
    cc = c[~np.isnan(c)]
    return {"balanced": b.mean(), "grasps w/ balance": np.mean(~np.isnan(c)), "cap median": np.median(cc) if len(cc) else np.nan,
            "cap>=0.5": np.mean(cc >= 0.5), "cap>=1": np.mean(cc >= 1), "cap>=1.5": np.mean(cc >= 1.5), "cap>=2.5": np.mean(cc >= 2.5),
            "held 3": np.mean(cc >= 3)}


D = {a.split("=")[0]: per_grasp(a.split("=")[1]) for a in args}
keys = list(stats(*D[ref]).keys())


def boot(b, c, B=3000):
    out = []
    for _ in range(B):
        i = rng.integers(0, len(b), len(b)); out.append(stats(b[i], c[i]))
    return out


Bs = {n: boot(*v) for n, v in D.items()}
fmt = lambda k, v: f"{v:.2f} Nm" if "median" in k else f"{100 * v:.0f}%"
print(f"{'set':11s} {'n':>4s} " + " ".join(f"{k:>17s}" for k in keys))
for n, (b, c) in D.items():
    s = stats(b, c); print(f"{n:11s} {len(b):4d} " + " ".join(f"{fmt(k, s[k]):>17s}" for k in keys))
print(f"\ndifference vs {ref} (95% CI)")
for n in D:
    if n == ref:
        continue
    s, s0 = stats(*D[n]), stats(*D[ref]); row = f"{n:11s}      "
    for k in keys:
        sc = 1 if "median" in k else 100
        d = sc * (np.array([x[k] for x in Bs[n]]) - np.array([x[k] for x in Bs[ref]]))
        row += f" {sc * (s[k] - s0[k]):+.1f}[{np.nanpercentile(d, 2.5):+.1f},{np.nanpercentile(d, 97.5):+.1f}]".rjust(18)
    print(row)
