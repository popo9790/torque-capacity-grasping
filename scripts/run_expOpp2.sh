#!/bin/bash
# Step 1 (re-run with gpu_collision_stack_size 2**30; 2**28 dropped contacts in the large test batches):
# thumb opposition in the official-hand refinement (--w_opp 1) vs the same grasps without it (w0), both tested now.
# Grip: Exp A grasps (fc/tqb seeds 31-32); drill: Exp B grasps (fc/tqb seeds 41-42). Outputs *_v2 (w0) / *_opp_v2 (w1).
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs
log() { echo "$(date +%H:%M) $*" >> $L/run_expOpp2.out; }
source ~/miniconda3/etc/profile.d/conda.sh; cd $R
sim() { ( cd $B/IsaacLab; conda activate rpl_isaaclab; ./isaaclab.sh -p $R/tools/torque_test.py --gravity_ramp 0.3 "$@" > $L/expOpp2_test.log 2>&1 ) || log "FAIL $*"
        n=$(grep -c collisionStackSize $L/expOpp2_test.log); [ "$n" -gt 0 ] && log "OVERFLOW ($n) in: $*"; }
tests() {  # $1 held file, $2 output prefix, rest: object args
  local H=$1 P=$2; shift 2
  for sg in 1 -1; do t=$([ $sg = 1 ] && echo pos || echo neg)
    sim --grasps $H --delta 0.0 --sign $sg --tau_max 3 --t_ramp 6 "$@" --out ${P}_d0_torque_$t.npz
    sim --grasps $H --delta 0.05 --k_scale 0.05 --sign $sg --tau_max 3 --t_ramp 6 "$@" --out ${P}_unisq_torque_$t.npz; done
  for d in "px:1 0 0" "nx:-1 0 0" "py:0 1 0" "ny:0 -1 0" "pz:0 0 1" "nz:0 0 -1"; do sim --grasps $H --delta 0.0 --force_dir ${d#*:} --tau_max 40 --t_ramp 4 "$@" --out ${P}_force_${d%%:*}.npz; done; }
for spec in "dtq:fc_s31 fc_s32 tqb_s31 tqb_s32:--opp_axis 0 1 0 --opp_center 0 0 0:--object usd:$R/assets/usd/grip_r20_h120/grip_r20_h120.usd --object_friction 1.3 1.1" \
            "dtqd:fc_s41 fc_s42 tqb_s41 tqb_s42:--opp_axis 0.075 -0.996 0.041 --opp_center -0.007 0.002 0.023:"; do
  IFS=: read D ARMS OPP OBJ <<< "$spec"; G=$R/grasps/$D; RES=$R/res_$D
  for a in $ARMS; do
    conda activate dga; python tools/refine_official.py $G/${a}_grasp_off.npz $G/${a}_opp_offref.npz --w_opp 1 $OPP > $L/expOpp2_ref_${D}_$a.log 2>&1
    log "$D $a: $(grep after $L/expOpp2_ref_${D}_$a.log | sed 's/.*soft thumb opposition/opposition/')"
    python - $G/${a}_opp_offref.npz <<'PY'
import sys, numpy as np
f = sys.argv[1]; d = dict(np.load(f, allow_pickle=True)); N = len(d["qpos"])
for c, i in enumerate(range(0, N, 128)):
    np.savez(f.replace(".npz", f"_c{c}.npz"), **{k: (v[i:i + 128] if np.ndim(v) and len(v) == N and k != "joint_names" else v) for k, v in d.items()})
PY
    for f in $G/${a}_opp_offref_c*.npz; do c=$(basename $f .npz); sim --grasps $f --delta 0.0 --sign 1 $OBJ --out $RES/screen_$c.npz; done
    conda activate dexonomy
    python - $D $a <<'PY'
import sys, numpy as np
D, a = sys.argv[1], sys.argv[2]; g = dict(np.load(f"grasps/{D}/{a}_opp_offref.npz", allow_pickle=True)); N = len(g["qpos"]); idx = []
for c in range((N + 127) // 128):
    z = np.load(f"res_{D}/screen_{a}_opp_offref_c{c}.npz"); gi, ff, k = z["grasp_idx"], z["first_fail_row"], int(z["rows_before_motor"])
    idx += [128 * c + i for i in range(gi.max() + 1) if np.median(((ff >= 0) & (ff < k))[gi == i].astype(float)) <= 0.5]
idx = np.array(idx, int)
np.savez(f"grasps/{D}/{a}_opp_held.npz", **{k: (v[idx] if np.ndim(v) and len(v) == N and k != "joint_names" else v) for k, v in g.items()}, held_src_idx=idx)
print(a, "held", len(idx), "/", N)
PY
    log "$D $a held: w0 $(python -c "import numpy as np; print(len(np.load('$G/${a}_held.npz')['qpos']))") / w1 $(python -c "import numpy as np; print(len(np.load('$G/${a}_opp_held.npz')['qpos']))")"
    tests $G/${a}_held.npz $RES/${a}_v2 $OBJ
    tests $G/${a}_opp_held.npz $RES/${a}_opp_v2 $OBJ
    log "tested $D $a"; done; done
log "expOpp2 done"
