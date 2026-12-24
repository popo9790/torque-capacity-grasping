"""Do the links the capacity LP loads carry the force in the simulation? (scripts/run_capforce.sh, Exp Z drill)
Per grasp and torque direction:
  sim     per-link contact force with the drill at the onset of the motor torque (preload) and at the load point
          tau_L = min(0.5 N m, 0.8 x the grasp's tolerance); "touching" link = > 0.2 N at onset or load
  LP      per-link force of the capacity LP (tools/torque_capacity_hf.py, both signs; the sign that matches the simulated
          direction better over all grasps of the hand is used, reported)
  phantom LP force share on links that do not touch in the simulation
  cos     cosine between the LP per-link force and the simulated per-link force increase (onset -> load)
Compared base vs cap arm, and in pairs matched on capacity (|d| <= 10%).
usage (dga env, repo root): python tools/capforce_analysis.py [hand:arm ...]   (default shadow:cap mano:cap allegro:rec)
"""
import os
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); O = f"{R}/res_capforce"


def strip(n):
    return str(n).replace("robot0_", "")


def sim_side(f):
    z = np.load(f); F = z["contact_force"].astype(np.float32); tau = z["force_tau"]; tol = z["tolerance"]; N = len(tol)
    on_f, ld_f, ok = np.zeros((N, F.shape[2])), np.zeros((N, F.shape[2])), np.zeros(N, bool)
    for i in range(N):
        if tol[i] <= 0.05 or not (tau[i] > 1e-3).any():
            continue
        on = int(np.argmax(tau[i] > 1e-3)); tl = min(0.5, 0.8 * tol[i]); k = int(np.argmax(tau[i] >= tl)) if (tau[i] >= tl).any() else tau.shape[1] - 1
        on_f[i], ld_f[i], ok[i] = F[i, on], F[i, k], True
    return dict(tol=tol, on=on_f, ld=ld_f, ok=ok, names=[strip(n) for n in z["body_names"]])


def metrics(lp, s, names_lp):
    idx = [names_lp.index(n) if n in names_lp else -1 for n in s["names"]]
    L = np.stack([lp[:, j] if j >= 0 else np.zeros(len(lp)) for j in idx], 1)          # LP force in sim link order
    touch = (s["on"] > 0.2) | (s["ld"] > 0.2); tot = L.sum(1)
    phantom = np.where(tot > 0, (L * ~touch).sum(1) / np.maximum(tot, 1e-9), np.nan)
    dF = np.maximum(s["ld"] - s["on"], 0.0)
    cos = np.where((tot > 0) & (np.linalg.norm(dF, axis=1) > 0), (L * dF).sum(1) / (np.linalg.norm(L, axis=1) * np.linalg.norm(dF, axis=1) + 1e-12), np.nan)
    phantom[~s["ok"]] = np.nan; cos[~s["ok"]] = np.nan
    return phantom, cos, touch.sum(1)


if __name__ == "__main__":
    import sys
    SETS = [("shadow", "cap"), ("mano", "cap"), ("allegro", "rec")] if len(sys.argv) < 2 else [tuple(x.split(":")) for x in sys.argv[1:]]
    for h, arm2 in SETS:                     # arm2: the optimised arm compared with base (cap: Exp Z, rec: Exp AA)
        D = {}
        for a in ("base", arm2):
            fl = f"{O}/lp_{a}_{h}.npz"
            if not (os.path.exists(fl) and os.path.exists(f"{O}/f_{a}_{h}_neg.npz")):
                continue
            lp = np.load(fl); nl = [strip(n) for n in lp["body_names"]]
            D[a] = dict(cap=lp["cap"], **{t: sim_side(f"{O}/f_{a}_{h}_{t}.npz") for t in ("pos", "neg")}, lp=lp, nl=nl)
        if len(D) < 2:
            print(f"== {h}: missing"); continue
        # sign matching: simulated +sign vs LP lp_link_pos or lp_link_neg (median cos over both arms)
        sc = {}
        for m in ("same", "swap"):
            v = []
            for a in D:
                for t in ("pos", "neg"):
                    k = ("lp_link_" + t) if m == "same" else ("lp_link_" + ("neg" if t == "pos" else "pos"))
                    v.append(metrics(D[a]["lp"][k], D[a][t], D[a]["nl"])[1])
            sc[m] = np.nanmedian(np.concatenate(v))
        mode = max(sc, key=sc.get); print(f"== {h}: LP sign mapping {mode} (median cos same {sc['same']:.2f} / swap {sc['swap']:.2f})")
        for a in ("base", arm2):
            ph, co, nt, q = [], [], [], []
            for t in ("pos", "neg"):
                k = ("lp_link_" + t) if mode == "same" else ("lp_link_" + ("neg" if t == "pos" else "pos"))
                p, c, n = metrics(D[a]["lp"][k], D[a][t], D[a]["nl"]); ph.append(p); co.append(c); nt.append(n); q.append(D[a][t]["tol"])
            D[a].update(ph=np.nanmean(np.stack(ph), 0), co=np.nanmean(np.stack(co), 0), nt=np.mean(np.stack(nt), 0), q=np.minimum(*q))
            print(f"   {a:4s} n {len(D[a]['cap'])} | capacity median {np.median(D[a]['cap']):.2f} | Q (min of both directions, 1 copy) {D[a]['q'].mean():.2f} | "
                  f"touching links {np.median(D[a]['nt']):.0f} | LP force on non-touching links {np.nanmean(D[a]['ph']):.0%} | cos(LP, sim load increase) {np.nanmedian(D[a]['co']):.2f}")
        b, c = D["base"], D[arm2]; used = np.zeros(len(b["cap"]), bool); pr = []
        for i in np.argsort(-c["cap"]):
            if c["cap"][i] <= 0.05:
                continue
            d = np.abs(b["cap"] - c["cap"][i]) / c["cap"][i]; d[used] = np.inf; j = int(np.argmin(d))
            if d[j] <= 0.10:
                used[j] = True; pr.append((i, j))
        i, j = np.array(pr).T; dq = c["q"][i] - b["q"][j]
        print(f"   matched on capacity: {len(pr)} pairs (median {np.median(c['cap'][i]):.2f}) | Q cap {c['q'][i].mean():.2f} vs base {b['q'][j].mean():.2f} "
              f"(t {dq.mean() / (dq.std(ddof=1) / np.sqrt(len(dq))):+.1f}) | non-touching LP share {np.nanmean(c['ph'][i]):.0%} vs {np.nanmean(b['ph'][j]):.0%} | "
              f"cos {np.nanmedian(c['co'][i]):.2f} vs {np.nanmedian(b['co'][j]):.2f}")
        for a in ("base", arm2):
            x = D[a]; m = np.isfinite(x["ph"]) & (x["cap"] > 0)
            if m.sum() > 20:
                print(f"   {a}: corr(Q, capacity) {np.corrcoef(x['q'][m], x['cap'][m])[0, 1]:+.2f}, corr(Q, capacity x (1 - phantom)) "
                      f"{np.corrcoef(x['q'][m], x['cap'][m] * (1 - x['ph'][m]))[0, 1]:+.2f}, corr(Q, phantom) {np.corrcoef(x['q'][m], x['ph'][m])[0, 1]:+.2f}")
