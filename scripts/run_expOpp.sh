#!/bin/bash
# Step 1: thumb opposition inside the refinement on the evaluation (official) hand geometry (refine_official.py --w_opp 1).
# Same Dexonomy grasps as Exp A (grip, seeds 31-32) and Exp B (drill, seeds 41-42); the w_opp = 0 versions are already
# tested (paired comparison). Protocol unchanged: gravity ramp, slow torque ramp (no squeeze / uniform squeeze), 6-dir push.
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs
log() { echo "$(date +%H:%M) $*" >> $L/run_expOpp.out; }
source ~/miniconda3/etc/profile.d/conda.sh; cd $R
sim() { ( cd $B/IsaacLab; conda activate rpl_isaaclab; ./isaaclab.sh -p $R/tools/torque_test.py --gravity_ramp 0.3 "$@" > $L/expOpp_test.log 2>&1 ) || log "FAIL $*"; }
for spec in "dtq:fc_s31 fc_s32 tqb_s31 tqb_s32:--opp_axis 0 1 0 --opp_center 0 0 0:--object usd:$R/assets/usd/grip_r20_h120/grip_r20_h120.usd --object_friction 1.3 1.1" \
            "dtqd:fc_s41 fc_s42 tqb_s41 tqb_s42:--opp_axis 0.075 -0.996 0.041 --opp_center -0.007 0.002 0.023:"; do
  IFS=: read D ARMS OPP OBJ <<< "$spec"; G=$R/grasps/$D; RES=$R/res_$D
  for a in $ARMS; do
    conda activate dga; python tools/refine_official.py $G/${a}_grasp_off.npz $G/${a}_opp_offref.npz --w_opp 1 $OPP > $L/expOpp_ref_${D}_$a.log 2>&1
    log "$D $a: $(grep after $L/expOpp_ref_${D}_$a.log | sed 's/.*opposition/opposition/')"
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
    H=$G/${a}_opp_held.npz
    for sg in 1 -1; do t=$([ $sg = 1 ] && echo pos || echo neg)
      sim --grasps $H --delta 0.0 --sign $sg --tau_max 3 --t_ramp 6 $OBJ --out $RES/${a}_opp_d0_torque_$t.npz
      sim --grasps $H --delta 0.05 --k_scale 0.05 --sign $sg --tau_max 3 --t_ramp 6 $OBJ --out $RES/${a}_opp_unisq_torque_$t.npz; done
    for d in "px:1 0 0" "nx:-1 0 0" "py:0 1 0" "ny:0 -1 0" "pz:0 0 1" "nz:0 0 -1"; do sim --grasps $H --delta 0.0 --force_dir ${d#*:} --tau_max 40 --t_ramp 4 $OBJ --out $RES/${a}_opp_force_${d%%:*}.npz; done
    log "tested $D $a"; done; done
log "expOpp done"
