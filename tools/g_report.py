"""Report for the DGA guidance-term experiment (scripts/run_guid.sh): control vs wrap vs torque vs both.

Per arm: grasp metrics from the probed contacts (medians over grasps), share of grasps that held in every probe
copy, and for B2 / MLP the valid rate, success among valid trials and end-to-end success over all trials, with
95% CIs by resampling grasps (5000, seed 0) and differences vs the control arm (independent resampling).

usage: python tools/g_report.py
"""
import numpy as np

R = __file__.rsplit("/tools/", 1)[0]
ARMS = ["control", "wrap", "torque", "both"]
rng = np.random.default_rng(0)


def boot(num, den, B=5000):
    idx = rng.integers(0, len(num), (B, len(num)))
    return num[idx].sum(1) / np.maximum(den[idx].sum(1), 1)


print("grasp metrics (median over grasps; held = share of grasps holding in all 4 probe copies)")
print(f"{'arm':8s} {'n':>4s} {'held':>6s} {'sectors':>8s} {'n_links':>8s} {'tau_cap_unit':>13s} {'tau_cap':>8s} {'rot_pre':>8s}")
for a in ARMS:
    try:
        M = np.load(f"{R}/res_handle/grasp_metrics_g_{a}.npz")
    except FileNotFoundError:
        print(f"{a:8s} (missing)"); continue
    print(f"{a:8s} {len(M['grasp']):4d} {M['held_all_copies'].mean():6.0%} {np.median(M['sectors']):8.1f} "
          f"{np.median(M['n_links']):8.1f} {np.median(M['tau_cap_unit']):13.4f} {np.median(M['tau_cap']):8.2f} {np.median(M['rot_pre']):8.2f}")

for m, label in [("zero", "B2 static grip"), ("mlp", "B6 MLP (zero-shot, trained on the baseline grasps)")]:
    print(f"\n=== {label}")
    print(f"{'arm':8s} {'valid rate':>22s} {'success | valid':>22s} {'success over all':>22s}")
    ref = None
    for a in ARMS:
        try:
            d = np.load(f"{R}/res_rl/g_{a}_{m}.npz", allow_pickle=True)
        except FileNotFoundError:
            print(f"{a:8s} (missing)"); continue
        gi = d["grasp_idx"]; G = gi.max() + 1; v = d["valid"]; s = d["success_strict"].astype(bool)
        n_all = np.bincount(gi, minlength=G).astype(float); n_v = np.bincount(gi, weights=v, minlength=G)
        s_v = np.bincount(gi, weights=s & v, minlength=G)
        bv, bs, be = boot(n_v, n_all), boot(s_v, n_v), boot(s_v, n_all)
        f = lambda x, b: f"{100 * x:5.1f}% [{100 * np.percentile(b, 2.5):4.1f}, {100 * np.percentile(b, 97.5):4.1f}]"
        line = f"{a:8s} {f(n_v.sum() / n_all.sum(), bv):>22s} {f(s_v.sum() / n_v.sum(), bs):>22s} {f(s_v.sum() / n_all.sum(), be):>22s}"
        if ref is None:
            ref = (s_v, n_v, n_all)
        else:
            dv = bs - boot(ref[0], ref[1]); de = be - boot(ref[0], ref[2])
            line += (f" | vs control: valid-success {100 * (s_v.sum() / n_v.sum() - ref[0].sum() / ref[1].sum()):+5.1f} "
                     f"[{100 * np.percentile(dv, 2.5):+.1f}, {100 * np.percentile(dv, 97.5):+.1f}], all "
                     f"{100 * (s_v.sum() / n_all.sum() - ref[0].sum() / ref[2].sum()):+5.1f} "
                     f"[{100 * np.percentile(de, 2.5):+.1f}, {100 * np.percentile(de, 97.5):+.1f}]")
        print(line)
