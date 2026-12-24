#!/bin/bash
# Original DGA grasps on a plain cylinder handle: merge -> refine (DGA hand) -> official hand -> refine on the official
# geometry (+ tendon) -> IsaacLab hold test (with weight / weightless, delta 0 and 0.1, both directions).
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs; G=$R/grasps/cyl
until grep -q "cyl sample done" $L/cyl_sample.out 2>/dev/null; do sleep 20; done
log() { echo "$(date +%H:%M) $*" >> $L/run_cyl.out; }
source ~/miniconda3/etc/profile.d/conda.sh; cd $R
conda activate dga
python - <<'PY'
import numpy as np
fs = [f"grasps/cyl/orig_s{s}.npz" for s in range(4)]; ds = [dict(np.load(f, allow_pickle=True)) for f in fs]
out = {k: (np.concatenate([d[k] for d in ds]) if np.ndim(ds[0][k]) and len(ds[0][k]) == 64 and k != "joint_names" else ds[0][k]) for k in ds[0]}
np.savez("grasps/cyl/orig_raw.npz", **out); print("merged", len(out["qpos"]))
PY
python tools/refine_grasps.py $G/orig_raw.npz $G/orig_ref.npz > $L/cyl_refine.log 2>&1; log "refined DGA hand: $(grep 'penetration median' $L/cyl_refine.log | tail -1)"
conda activate rpl_isaaclab; python tools/convert_grasps_official.py $G/orig_ref.npz $G/orig_refoff.npz > /dev/null
conda activate dga; python tools/refine_official.py $G/orig_refoff.npz $G/orig_offref.npz > $L/cyl_offref.log 2>&1; log "official: $(grep -E 'after' $L/cyl_offref.log)"
python - <<'PY'
import numpy as np
d = dict(np.load("grasps/cyl/orig_offref.npz", allow_pickle=True)); N = len(d["qpos"])
for c, i in enumerate(range(0, N, 128)):
    np.savez(f"grasps/cyl/orig_offref_c{c}.npz", **{k: (v[i:i + 128] if np.ndim(v) and len(v) == N and k != "joint_names" else v) for k, v in d.items()})
PY
conda activate rpl_isaaclab; mkdir -p $R/res_cyl; cd $B/IsaacLab
run() { ./isaaclab.sh -p $R/tools/torque_test.py --object cylinder:0.02:0.12 --hold_drill --out $R/res_cyl/$1.npz "${@:2}" > $L/cyl_test.log 2>&1 || log "FAIL $1"; }
for d in 0.0 0.1; do for c in 0 1; do for sg in 1 -1; do t=$([ $sg = 1 ] && echo pos || echo neg)
  run orig_g_${t}_d${d}_c$c --grasps $G/orig_offref_c$c.npz --sign $sg --delta $d
  run orig_free_${t}_d${d}_c$c --grasps $G/orig_offref_c$c.npz --sign $sg --delta $d --weightless; done; done; log "tested d$d"; done
log "cyl done"
