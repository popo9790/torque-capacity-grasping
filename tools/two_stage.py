"""Two-stage summary helpers for tools/torque_test.py outputs: per grasp (median over copies) tolerance and whether it
failed before the torque started.  stage 1 = held until the torque in both directions; stage 2 = min(+x, -x) tolerance
among stage-1 grasps; overall = min(+x, -x) with 0 for drops."""
import numpy as np


def load(files):
    T, P = [], []
    for f in files:
        z = np.load(f); t = z["tolerance"]; g = z["grasp_idx"]; ff = z["first_fail_row"]; k = int(z["rows_before_motor"])
        T += [np.median(t[g == i]) for i in range(g.max() + 1)]
        P += [np.median(((ff >= 0) & (ff < k))[g == i].astype(float)) > 0.5 for i in range(g.max() + 1)]
    return np.array(T), np.array(P)


def two_stage(fpos, fneg):
    p, pp = load(fpos); n, pn = load(fneg); held = ~(pp | pn); b = np.minimum(p, n)
    return dict(n=len(b), held=held, both=b, pos=p, neg=n)


def row(lab, r):
    h, b = r["held"], r["both"]
    s2 = f"{b[h].mean():5.2f} Nm, >=1 {100 * np.mean(b[h] >= 1):3.0f}%, >=2 {100 * np.mean(b[h] >= 2):3.0f}%" if h.any() else "  -"
    return (f"{lab:30s} n={r['n']:3d} | stage1 held {100 * h.mean():3.0f}% | stage2 {s2} | overall mean {b.mean():.2f} "
            f"(+x {r['pos'].mean():.2f}, -x {r['neg'].mean():.2f})")
