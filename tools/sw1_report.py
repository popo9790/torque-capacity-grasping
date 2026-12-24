"""Report for the single gear-change experiment (rl/eval.py --pairs).

Trials used: valid (static grip held until the takeover flag, flag before motor) in EVERY given file.
Metrics (rates with grasp-level bootstrap 95% CIs, 5000 resamples, seed 0):
  whole-run   strict success over the whole run
  after-switch  among trials still held at the switch (in EVERY file), success over the whole run
  up / down   after-switch success split by switch direction (B > A / B < A)
Also: per-pair whole-run success table and the median max rotation after the switch among successful trials.
Paired differences vs the first file (--base) and vs --ref if given.

usage: python tools/sw1_report.py B2=res_rl/sw1_zero.npz B6=res_rl/sw1_mlp.npz ... [--ref B6]
"""
import sys
import numpy as np

args = [a for a in sys.argv[1:] if not a.startswith("--")]
ref = None
if "--ref" in sys.argv:
    ref = sys.argv[sys.argv.index("--ref") + 1]
    args = [a for a in args if a != ref]
names, D = [], {}
for a in args:
    k, f = a.split("=", 1); names.append(k); D[k] = np.load(f, allow_pickle=True)
base = names[0]
d0 = D[base]
gi, pairs = d0["grasp_idx"], d0["pair_levels"]
valid = np.logical_and.reduce([D[k]["valid"] for k in names])
up = pairs[:, 1] > pairs[:, 0]
rng = np.random.default_rng(0)
gs = [g for g in range(gi.max() + 1) if valid[gi == g].any()]
idx = rng.integers(0, len(gs), (5000, len(gs)))


def rate(k, mask):
    s = D[k]["success_strict"].astype(bool) & mask
    S = np.array([s[gi == g].sum() for g in gs]); N = np.array([mask[gi == g].sum() for g in gs])
    return S, N


def fmt(k, mask):
    S, N = rate(k, mask)
    b = S[idx].sum(1) / np.maximum(N[idx].sum(1), 1)
    return f"{100 * S.sum() / max(N.sum(), 1):5.1f}% [{100 * np.percentile(b, 2.5):4.1f}, {100 * np.percentile(b, 97.5):4.1f}]"


def diff(a, b, mask):
    Sa, N = rate(a, mask); Sb, _ = rate(b, mask)
    d = (Sb[idx].sum(1) - Sa[idx].sum(1)) / np.maximum(N[idx].sum(1), 1)
    return f"{100 * (Sb.sum() - Sa.sum()) / max(N.sum(), 1):+5.1f} [{100 * np.percentile(d, 2.5):+5.1f}, {100 * np.percentile(d, 97.5):+5.1f}]"


print(f"trials {len(valid)} | valid in every file {valid.sum()} ({len(gs)} grasps)")
print("whole-run = P(held until the switch) x P(held after the switch | held at the switch); the last two are per method")
print(f"{'method':6s} {'whole-run':>20s} {'held to switch':>20s} {'after switch':>20s} {'  after, up-shift':>20s} {'after, down-shift':>20s}  rot_after(med, ok)")
for k in names:
    h = valid & D[k]["held_at_switch"].astype(bool)
    hs = D[k]["held_at_switch"].astype(bool)
    Sh = np.array([(hs & valid)[gi == g].sum() for g in gs]); Nv = np.array([valid[gi == g].sum() for g in gs])
    bh = Sh[idx].sum(1) / Nv[idx].sum(1)
    held_s = f"{100 * Sh.sum() / Nv.sum():5.1f}% [{100 * np.percentile(bh, 2.5):4.1f}, {100 * np.percentile(bh, 97.5):4.1f}]"
    ok = D[k]["success_strict"].astype(bool) & h
    med = np.median(D[k]["max_rot_after_switch"][ok]) if ok.any() else float("nan")
    print(f"{k:6s} {fmt(k, valid):>20s} {held_s:>20s} {fmt(k, h):>20s} {fmt(k, h & up):>20s} {fmt(k, h & ~up):>20s}  {med:5.2f} deg")
for other in ([base] + ([ref] if ref else [])):
    print(f"\npaired whole-run difference vs {other} (all valid / up-shift pairs / down-shift pairs):")
    for k in names:
        if k == other:
            continue
        print(f"  {k:6s} {diff(other, k, valid)} | {diff(other, k, valid & up)} | {diff(other, k, valid & ~up)}")
print("\nwhole-run success by pair (A -> B), valid trials:")
P = [tuple(p) for p in np.unique(pairs, axis=0)]
print("  pair      n  " + " ".join(f"{k:>6s}" for k in names))
for p in P:
    m = valid & (pairs[:, 0] == p[0]) & (pairs[:, 1] == p[1])
    print(f"  {p[0]:.1f}->{p[1]:.1f} {m.sum():4d}  " + " ".join(f"{100 * D[k]['success_strict'][m].mean():5.0f}%" for k in names))
