#!/bin/bash
# Direction-specific torque term on the ribbed grip (DGA, same seeds 0-15 x 64 = 1024 per arm):
#   orig (--opt) | tqp (+x torque term, w 10) | tqn (-x torque term, w 10)
# -> refine (DGA hand) -> official hand -> refine on the official geometry (+ tendon)
# -> static screen (gravity ramp, delta 0) -> held grasps: 6-direction push test + slow torque ramp, both directions.
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs; G=$R/grasps/tq
log() { echo "$(date +%H:%M) $*" >> $L/run_tq_cyl.out; }
source ~/miniconda3/etc/profile.d/conda.sh; cd $R; mkdir -p $G res_tq
M=assets/cylinder/grip_r20_h120.obj; C=ckpts/DexGraspNet.pth
declare -A ARGS=( [orig]="--opt" [tqp]="--opt --generic --w_attract 0 --w_off 0 --w_torque 10 --torque_sign 1"
                  [tqn]="--opt --generic --w_attract 0 --w_off 0 --w_torque 10 --torque_sign -1" )
conda activate dga
for arm in orig tqp tqn; do for s in $(seq 0 15); do
  [ -f $G/${arm}_s$s.npz ] || python dga/sample_drill.py --mesh $M --ckpt $C --k 64 --seed $s --out $G/${arm}_s$s.npz ${ARGS[$arm]} > /dev/null 2>&1; done; log "sampled $arm"; done
for arm in orig tqp tqn; do
  python - $arm <<'PY'
import sys, numpy as np
a = sys.argv[1]; ds = [dict(np.load(f"grasps/tq/{a}_s{s}.npz", allow_pickle=True)) for s in range(16)]
cat = lambda k: np.concatenate([d[k] for d in ds]) if np.ndim(ds[0][k]) and len(ds[0][k]) == 64 and k != "joint_names" else ds[0][k]
out = {k: cat(k) for k in ds[0]}
for h in range(2):
    np.savez(f"grasps/tq/{a}_raw_h{h}.npz", **{k: (v[h * 512:(h + 1) * 512] if np.ndim(v) and len(v) == 1024 and k != "joint_names" else v) for k, v in out.items()})
PY
  for h in 0 1; do python tools/refine_grasps.py $G/${arm}_raw_h$h.npz $G/${arm}_ref_h$h.npz > $L/tq_refine_${arm}_$h.log 2>&1; done
  python - $arm <<'PY'
import sys, numpy as np
a = sys.argv[1]; ds = [dict(np.load(f"grasps/tq/{a}_ref_h{h}.npz", allow_pickle=True)) for h in range(2)]
out = {k: (np.concatenate([d[k] for d in ds]) if np.ndim(ds[0][k]) and len(ds[0][k]) == 512 and k != "joint_names" else ds[0][k]) for k in ds[0]}
np.savez(f"grasps/tq/{a}_ref.npz", **out); print(a, len(out["qpos"]))
PY
  conda activate rpl_isaaclab; python tools/convert_grasps_official.py $G/${arm}_ref.npz $G/${arm}_refoff.npz > /dev/null
  conda activate dga; python tools/refine_official.py $G/${arm}_refoff.npz $G/${arm}_offref.npz > $L/tq_offref_$arm.log 2>&1
  python - $arm <<'PY'
import sys, numpy as np
a = sys.argv[1]; d = dict(np.load(f"grasps/tq/{a}_offref.npz", allow_pickle=True)); N = len(d["qpos"])
for c, i in enumerate(range(0, N, 128)):
    np.savez(f"grasps/tq/{a}_offref_c{c}.npz", **{k: (v[i:i + 128] if np.ndim(v) and len(v) == N and k != "joint_names" else v) for k, v in d.items()})
PY
  log "refined $arm: $(grep after $L/tq_offref_$arm.log)"; done
conda activate rpl_isaaclab; cd $B/IsaacLab
GRIP="--object usd:$R/assets/usd/grip_r20_h120/grip_r20_h120.usd --object_friction 1.3 1.1"
run() { ./isaaclab.sh -p $R/tools/torque_test.py --gravity_ramp 0.3 --delta 0.0 $GRIP --out $R/res_tq/$1.npz "${@:2}" > $L/tq_test.log 2>&1 || log "FAIL $1"; }
for arm in orig tqp tqn; do for c in 0 1 2 3 4 5 6 7; do run screen_${arm}_c$c --grasps $G/${arm}_offref_c$c.npz --sign 1; done; log "screened $arm"; done
cd $R; conda activate dexonomy
python - <<'PY'
import numpy as np
for a in ["orig", "tqp", "tqn"]:
    idx, parts = [], []
    for c in range(8):
        z = np.load(f"res_tq/screen_{a}_c{c}.npz"); t, g, ff, k = z["tolerance"], z["grasp_idx"], z["first_fail_row"], int(z["rows_before_motor"])
        held = np.array([np.median(((ff >= 0) & (ff < k))[g == i].astype(float)) <= 0.5 for i in range(g.max() + 1)])
        idx += list(np.where(held)[0] + 128 * c)
    d = dict(np.load(f"grasps/tq/{a}_offref.npz", allow_pickle=True)); N = len(d["qpos"]); idx = np.array(idx)
    out = {kk: (v[idx] if np.ndim(v) and len(v) == N and kk != "joint_names" else v) for kk, v in d.items()}; out["held_src_idx"] = idx
    np.savez(f"grasps/tq/{a}_held.npz", **out); print(a, "held", len(idx), "/", N)
PY
cd $B/IsaacLab; conda activate rpl_isaaclab
for arm in orig tqp tqn; do
  for d in "px:1 0 0" "nx:-1 0 0" "py:0 1 0" "ny:0 -1 0" "pz:0 0 1" "nz:0 0 -1"; do run ${arm}_force_${d%%:*} --grasps $G/${arm}_held.npz --force_dir ${d#*:} --tau_max 20 --t_ramp 4; done
  run ${arm}_torque_pos --grasps $G/${arm}_held.npz --sign 1 --tau_max 3 --t_ramp 6; run ${arm}_torque_neg --grasps $G/${arm}_held.npz --sign -1 --tau_max 3 --t_ramp 6
  log "tested held $arm"; done
log "tq cyl done"
