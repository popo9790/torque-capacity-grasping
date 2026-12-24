"""Summarize drill_test.py runs that use --schedule steps (gear changes).

Per run:
  hold      : grasp survived the gravity phase (before the motor)
  success   : still within 2 cm / 10 deg at the end of the motor phase (endpoint check)
  strict    : within 2 cm / 10 deg of the post-close pose at EVERY step from gravity release to motor end
              (the project's success criterion: held well the whole time)
  survival  : time until |rotation about the chuck axis| first exceeds --fail_deg (censored at the motor duration),
              among grasps that passed the hold phase
  recovery  : after each gear change, time until |chuck-axis angular speed| stays below --w_still for --still_s,
              among grasps that had not failed yet at that change (censored at the next change)
  effort    : mean finger torque sum during the motor phase [Nm]
  CI        : 95% grasp-level cluster bootstrap interval of the strict success rate (resampling grasps, since the
              profiles run on one grasp are not independent trials)
  --pair A B: paired difference of strict success (B - A) with a paired grasp bootstrap 95% interval
Usage: python tools/eval_schedule.py res_handle/steps_static.npz res_handle/steps_slip.npz ...
       python tools/eval_schedule.py --pair res_handle/off_hi_b2.npz res_handle/off_hi_b4.npz
"""
import argparse, ast, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--fail_deg", type=float, default=10.0)
ap.add_argument("--w_still", type=float, default=0.2)
ap.add_argument("--still_s", type=float, default=0.1)
ap.add_argument("--boot", type=int, default=5000, help="bootstrap resamples")
ap.add_argument("--pair", action="store_true", help="treat the two files as a paired comparison (B - A)")
a = ap.parse_args()

def strict_of(d):
    return (d["success_strict"].astype(bool) & d["success_motor"].astype(bool)) if "success_strict" in d.files else d["success_motor"].astype(bool)


def per_grasp(d, x):
    g = d["grasp_idx"]
    return np.array([x[g == i].mean() for i in np.unique(g)])


rng = np.random.default_rng(0)


def cluster_ci(v):
    b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(a.boot)]
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


if a.pair:
    assert len(a.files) == 2, "--pair takes exactly two files: A B"
    dA, dB = (np.load(f, allow_pickle=True) for f in a.files)
    assert np.array_equal(dA["grasp_idx"], dB["grasp_idx"]), "files must use the same trials"
    diff = per_grasp(dA, strict_of(dB).astype(float) - strict_of(dA).astype(float))
    lo, hi = cluster_ci(diff)
    sA, sB = strict_of(dA), strict_of(dB)
    print(f"B - A = {100 * diff.mean():+.1f} pts, paired grasp bootstrap 95% CI [{100 * lo:+.1f}, {100 * hi:+.1f}] | "
          f"B-only successes {int((sB & ~sA).sum())}, A-only {int((sA & ~sB).sum())}")
    raise SystemExit

print(f"{'run':24s} {'hold':>6s} {'success':>8s} {'strict':>7s} {'95% CI (by grasp)':>18s} {'survival[s]':>12s} {'recovery[s]':>12s} {'unrecov.':>9s} {'effort[Nm]':>11s}")
for f in a.files:
    d = np.load(f, allow_pickle=True)
    args = ast.literal_eval(str(d["args"]))
    dt = args["dt"] * int(d["ts_stride"])
    rot = np.abs(d["ts_axis_rot"]) * 180 / np.pi        # [N, S]
    w = np.abs(d["ts_w_axis"])
    N, S = rot.shape
    held = d["success_hold"].astype(bool)
    failed = rot > a.fail_deg
    t_fail = np.where(failed.any(1), failed.argmax(1), S) * dt
    surv = t_fail[held]
    sw = d["switch_steps"][d["profile_idx"]] // int(d["ts_stride"])  # [N, n_switch] in log samples
    still_n = max(1, int(round(a.still_s / dt)))
    rec_t, unrec = [], 0
    for e in np.where(held)[0]:
        cuts = [c for c in sw[e] if c >= 0]
        for k, c in enumerate(cuts):
            end = cuts[k + 1] if k + 1 < len(cuts) else S
            if t_fail[e] <= c * dt:
                break
            seg = w[e, c:end] < a.w_still
            run = np.convolve(seg.astype(int), np.ones(still_n, int), "valid") >= still_n
            if run.any():
                rec_t.append(run.argmax() * dt)
            else:
                unrec += 1
    rec = np.array(rec_t)
    sv = strict_of(d)
    st = f"{sv.mean()*100:6.1f}%"
    lo, hi = cluster_ci(per_grasp(d, sv.astype(float)))
    ci = f"[{100 * lo:4.1f}, {100 * hi:4.1f}]"
    print(f"{os.path.basename(f)[:24]:24s} {held.mean()*100:5.0f}% {d['success_motor'].mean()*100:7.0f}% {st} {ci:>18s} "
          f"{np.median(surv) if len(surv) else np.nan:7.2f} (mean {surv.mean() if len(surv) else np.nan:4.2f}) "
          f"{np.median(rec) if len(rec) else np.nan:7.3f} {unrec:5d}/{len(rec)+unrec:<3d} {d['effort_motor'].mean():8.2f}")
