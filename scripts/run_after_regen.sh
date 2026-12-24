#!/bin/bash
# After regen.sh: (1) wrap arm of the guidance experiment, (2) the grasp-selection test on the full new pool.
source ~/miniconda3/etc/profile.d/conda.sh
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs
log() { echo "$(date +%H:%M) $*" >> $L/run_after_regen.out; }
until grep -q "regen done" $L/regen.out 2>/dev/null; do sleep 60; done
conda activate rpl_isaaclab; cd $R
python3 - <<'EOF' >> $L/run_after_regen.out 2>&1
import re, numpy as np, glob
def pool(pattern, out, cap=None):
    parts = []; n_raw = 0
    for f in sorted(glob.glob(pattern)):
        n = f.replace(".inspect.txt", "")
        r = {int(m[1]): (int(m[2]), float(m[3]), m[4]) for m in (re.match(r"grasp\s+(\d+): contacts=\s*(\d+)\s+max_pen=\s*([\d.]+)mm\s+region=(\S+)", l) for l in open(f)) if m}
        ids = [k for k, v in r.items() if v[2] == "handle" and v[0] >= 15 and v[1] < 15]
        d = dict(np.load(n + ".npz", allow_pickle=True)); K = len(d["qpos"]); n_raw += K
        parts.append({k: (v[ids] if np.ndim(v) and v.shape[0] == K else v) for k, v in d.items()} | {"src": np.array([f"{n}:{i}" for i in ids])})
    keys = [k for k in parts[0] if np.ndim(parts[0][k]) and parts[0][k].shape[0] == len(parts[0]["qpos"])]
    o = {k: (np.concatenate([p[k] for p in parts]) if k in keys else parts[0][k]) for k in parts[0]}
    n = len(o["qpos"])
    if cap:
        sel = np.sort(np.random.default_rng(0).choice(n, min(n, cap), replace=False)); o = {k: (v[sel] if k in keys else v) for k, v in o.items()}
    np.savez(out, **o); print(f"{out}: {n}/{n_raw} pass the geometric filter, kept {len(o['qpos'])}")
pool("grasps/g/wrap_s*.inspect.txt", "grasps/g/wrap_pool.npz", cap=100)
pool("grasps/v3/web*_s*.inspect.txt", "grasps/v3_pool.npz")
EOF
python tools/convert_grasps_official.py grasps/g/wrap_pool.npz grasps/g/wrap_official.npz > /dev/null
python tools/convert_grasps_official.py grasps/v3_pool.npz grasps/v3_pool_official.npz > /dev/null
EV="--hand official --obs_mode proprio --policy_start stable --pairs --switch_s 2.0 --levels 0.5 1 1.5 2.5 --filter_env_collisions"
MLP=$(grep -o "\-> .*" $L/sw1_train_mlp.log | head -1 | cut -c4-)/model_best.pt
cd $B/IsaacLab
./isaaclab.sh -p $R/tools/probe_contacts.py --grasps $R/grasps/g/wrap_official.npz --copies 4 --out $R/res_handle/contacts_g_wrap.npz > $L/probe_g_wrap.log 2>&1
(cd $R && python tools/grasp_metrics.py res_handle/contacts_g_wrap.npz res_handle/grasp_metrics_g_wrap.npz --no_outcomes >> $L/run_after_regen.out 2>&1)
for m in zero mlp; do A=$([ $m = zero ] && echo "--scripted zero" || echo "--variant mlp --ckpt $MLP")
  ./isaaclab.sh -p $R/rl/eval.py $A $EV --grasps $R/grasps/g/wrap_official.npz --out $R/res_rl/g_wrap_$m.npz > $L/g_wrap_$m.log 2>&1
  log "wrap $m $(grep '\[eval\]' $L/g_wrap_$m.log)"; done
log "wrap done"
./isaaclab.sh -p $R/tools/probe_contacts.py --grasps $R/grasps/v3_pool_official.npz --copies 4 --out $R/res_handle/contacts_v3.npz > $L/probe_v3.log 2>&1
log "probe v3 $(grep '\[probe\]' $L/probe_v3.log | tail -1)"
cd $R
python tools/grasp_metrics.py res_handle/contacts_v3.npz res_handle/grasp_metrics_v3.npz --no_outcomes >> $L/run_after_regen.out 2>&1
python tools/select_grasps.py grasps/v3_pool_official.npz res_handle/grasp_metrics_v3.npz grasps/v3_sel --k 68 >> $L/run_after_regen.out 2>&1
cd $B/IsaacLab
for s in top random held top_held; do for m in zero mlp; do A=$([ $m = zero ] && echo "--scripted zero" || echo "--variant mlp --ckpt $MLP")
  ./isaaclab.sh -p $R/rl/eval.py $A $EV --grasps $R/grasps/v3_sel_$s.npz --out $R/res_rl/v3_${s}_$m.npz > $L/v3_${s}_$m.log 2>&1
  log "v3 $s $m $(grep '\[eval\]' $L/v3_${s}_$m.log)"; done; done
log "all done"
