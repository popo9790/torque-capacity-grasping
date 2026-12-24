"""Mine Dexonomy templates from grasps that have the torque-resisting structure (run in the `dga` env).

Source pool: Exp D grasps (Dexonomy, menagerie hand, grip seeds 81/82, arms with the structure rule in the sampler) that
(1) passed the rule on Dexonomy's own contacts, (2) satisfy it on the official geometry after refinement, (3) held the
tool statically and reached Q >= 1 N m in the uniform-squeeze torque test. A template = the grasp's joint angles plus its
REAL contacts (positions / normals / bodies, Dexonomy's "real" template update), so the grasp step pulls every one of
those segments (incl. the thumb's middle / proximal phalanx) onto the new object. required_cbody: the thumb's non-distal
segments and the ring finger must touch. k templates by farthest-point sampling on the finger joint angles.
Written as assets/hand/shadow/init_tmpl/<40+i>_Torque_Wrap_<i>.npy (also visible to hand=shadow_off through its symlink).

Generic pool (Exp G): --sources arm:sfx ... (res_dtq/<arm>_<sfx>_*), --rule hf2 (hand-agnostic: opp >= 120 and
prox_opp <= 0.45 on the official geometry, tools/handfree_features.py, cached res_dtq/hf3_<arm>.npz), --qmin, --start, --tag.

usage: python tools/mine_templates.py [--k 8] [--seeds 81 82] [--arms fcst tqbst]                 (Exp F templates)
       python tools/mine_templates.py --sources fcst_s81:d ... --rule hf2 --qmin 1.5 --k 24 --start 60 --tag TWC
"""
import argparse, os, sys
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{R}/tools")
from two_stage import two_stage

ap = argparse.ArgumentParser(); ap.add_argument("--k", type=int, default=8)
ap.add_argument("--seeds", type=int, nargs="+", default=[81, 82]); ap.add_argument("--arms", nargs="+", default=["fcst", "tqbst"])
ap.add_argument("--sources", nargs="*", default=None); ap.add_argument("--rule", default="rule4", choices=["rule4", "hf2"])
ap.add_argument("--qmin", type=float, default=1.0); ap.add_argument("--start", type=int, default=40); ap.add_argument("--tag", default="Torque_Wrap")
ap.add_argument("--dir", default="dtq", help="grasps/<dir>, res_<dir> (dtqd: drill)")
ap.add_argument("--axis", type=float, nargs=3, default=(0.0, 1.0, 0.0)); ap.add_argument("--center", type=float, nargs=3, default=(0.0, 0.0, 0.0))
args = ap.parse_args()
srcs = args.sources or [f"{g}_s{s}:d" for g in args.arms for s in args.seeds]
OUT = f"{R}/third_party/Dexonomy/assets/hand/shadow/init_tmpl"
pool = []
for src in srcs:
    a, sfx = src.split(":"); h = np.load(f"{R}/grasps/{args.dir}/{a}_held.npz", allow_pickle=True)
    r = two_stage([f"{R}/res_{args.dir}/{a}_{sfx}_unisq_torque_pos.npz"], [f"{R}/res_{args.dir}/{a}_{sfx}_unisq_torque_neg.npz"])
    q = np.where(r["held"], r["both"], 0.0)
    if args.rule == "rule4":
        rule = np.load(f"{R}/grasps/{args.dir}/{a}_offscores.npz")["score"][h["held_src_idx"]] >= 4
    else:
        from handfree_features import NAMES, features
        cache = f"{R}/res_{args.dir}/hf3_{a}.npz"
        if not os.path.exists(cache):
            np.savez(cache, F=features(f"{R}/grasps/{args.dir}/{a}_held.npz", args.axis, args.center))
        F = np.load(cache)["F"]; I = {n: i for i, n in enumerate(NAMES)}
        with np.errstate(invalid="ignore"):
            rule = (F[:, I["opp"]] >= 120) & (F[:, I["prox_opp"]] <= 0.45)
    for p, qq, ok in zip(h["path"], q, rule):
        if ok and qq >= args.qmin:
            pool.append((str(p), float(qq)))
print(f"pool: {len(pool)} grasps ({args.rule} on the official geometry, held, Q >= {args.qmin}) from {len(srcs)} arms")
D = [np.load(p, allow_pickle=True).item() for p, _ in pool]
X = np.stack([np.asarray(d["grasp_qpos"]).reshape(-1)[7:] for d in D])
sel = [int(np.argmax([qq for _, qq in pool]))]                       # start from the strongest, then farthest-point
for _ in range(args.k - 1):
    dmin = np.min(np.linalg.norm(X[:, None] - X[sel][None], axis=-1), axis=1); sel.append(int(np.argmax(dmin)))
for i, j in enumerate(sel):
    d = D[j]; c = d["ho_c"]; bn = [str(b) for b in c["bn1"]]
    keep = [k for k, b in enumerate(bn) if b != "rh_forearm"]

    req = [["rh_thproximal", "rh_thhub", "rh_thmiddle"], ["rh_rfproximal", "rh_rfmiddle", "rh_rfdistal"]]   # any non-distal thumb segment
    name = f"{args.start + i}_{args.tag}_{i}"
    t = dict(tmpl_name=name, grasp_qpos=np.asarray(d["grasp_qpos"], np.float32).reshape(1, -1),
             hand_cpn_w=np.concatenate([np.asarray(c["pos"])[keep], np.asarray(c["normal"])[keep]], -1).astype(np.float32),
             hand_cbody=[bn[k] for k in keep], required_cbody=req, n_evo=np.zeros(1, np.int64), source=pool[j][0], source_Q=pool[j][1])
    np.save(f"{OUT}/{name}.npy", t, allow_pickle=True)
    print(f"{name}: Q {pool[j][1]:.2f}, {len(keep)} contacts on {sorted(set(t['hand_cbody']))}; required {req}")
