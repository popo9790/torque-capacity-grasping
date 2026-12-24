"""Grasp-selection test report: compare grasp sets (different grasps, so unpaired) under the same protocol.

For each set and method: valid rate (static grip held until the takeover flag), success among valid trials, and
end-to-end success over ALL trials (what a grasp selector ultimately delivers). 95% CIs by resampling grasps
(5000, seed 0); differences vs the reference set by independent grasp resampling of both sets.

usage: python tools/v3_report.py
"""
import numpy as np

R = __file__.rsplit("/tools/", 1)[0]
SETS = {"baseline (current 68)": "sw1", "new: random": "v3_random", "new: held": "v3_held",
        "new: top score": "v3_top", "new: top score among held": "v3_top_held"}
rng = np.random.default_rng(0)


def load(prefix, m):
    f = f"{R}/res_rl/{prefix}_{m}.npz"
    try:
        return np.load(f, allow_pickle=True)
    except FileNotFoundError:
        return None


def per_grasp(d):
    gi = d["grasp_idx"]; G = gi.max() + 1; v = d["valid"]; s = d["success_strict"].astype(bool)
    n_all = np.bincount(gi, minlength=G); n_v = np.bincount(gi, weights=v, minlength=G)
    s_v = np.bincount(gi, weights=s & v, minlength=G)
    return n_all, n_v, s_v


def boot(num, den, B=5000):
    idx = rng.integers(0, len(num), (B, len(num)))
    return num[idx].sum(1) / np.maximum(den[idx].sum(1), 1)


for m, label in [("zero", "B2 static grip"), ("mlp", "B6 MLP (trained on the baseline grasps)")]:
    print(f"\n=== {label}")
    print(f"{'set':28s} {'valid rate':>22s} {'success | valid':>22s} {'success over all trials':>26s}")
    ref = None
    for name, pre in SETS.items():
        d = load(pre, m)
        if d is None:
            print(f"{name:28s} (missing)"); continue
        n_all, n_v, s_v = per_grasp(d)
        bv, bs, be = boot(n_v, n_all), boot(s_v, n_v), boot(s_v, n_all)
        f = lambda x, b: f"{100 * x:5.1f}% [{100 * np.percentile(b, 2.5):4.1f}, {100 * np.percentile(b, 97.5):4.1f}]"
        line = (f"{name:28s} {f(n_v.sum() / n_all.sum(), bv):>22s} {f(s_v.sum() / n_v.sum(), bs):>22s} "
                f"{f(s_v.sum() / n_all.sum(), be):>26s}")
        if ref is None:
            ref = (s_v, n_all, n_v, s_v.sum() / n_all.sum(), s_v.sum() / n_v.sum())
        else:
            de = be - boot(ref[0], ref[1]); dv = bs - boot(ref[0], ref[2])
            line += (f" | vs baseline: all {100 * (s_v.sum() / n_all.sum() - ref[3]):+5.1f} "
                     f"[{100 * np.percentile(de, 2.5):+.1f}, {100 * np.percentile(de, 97.5):+.1f}]"
                     f", valid {100 * (s_v.sum() / n_v.sum() - ref[4]):+5.1f} "
                     f"[{100 * np.percentile(dv, 2.5):+.1f}, {100 * np.percentile(dv, 97.5):+.1f}]")
        print(line)
