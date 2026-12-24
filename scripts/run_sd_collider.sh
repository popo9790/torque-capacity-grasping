#!/bin/bash
# Screwdriver lock diagnosis (A8.59 correction): the handle mesh has no grooves, and its collider was PhysX convexDecomposition
# (the grip and the stick blender use SDF). Same first 100 base grasps (Shadow, MANO) of A8.56, torque +y 0 -> 30 N m over 60 s
# (as the A8.59 retest), 2 copies, joint positions / limits logged (--log_q): convex collider vs SDF collider (sim/convert_mesh_sdf.py,
# resolution 256); Shadow also with object friction 0. Then the stills script redoes the screwdriver overview with a normal-grip grasp.
# usage: GPU=<card> RUN_GPU=<sandbox launcher> OUTD=<dir> scripts/run_sd_collider.sh
R=${R:-$(cd "$(dirname "$0")/.." && pwd)}; N=phillips_screwdriver; GS=$R/grasps/tool_$N/scr/sqb_y_sd
OUTD=${OUTD:-$R/res_sd_collider}; W=$OUTD/grasps; mkdir -p $W $OUTD/logs
source ${CONDA_SH:-${HOME}/miniconda3/etc/profile.d/conda.sh}; conda activate dga; cd $R
U_CVX=$R/assets/usd/$N/$N.usd; U_SDF=$R/assets/usd/${N}_sdf/$N.usd
if [ ! -f $U_SDF ]; then REPO=$R GPU=$GPU $RUN_GPU $OUTD/logs/convert.log sim/convert_mesh_sdf.py --mesh assets/tools/$N/$N.obj --out assets/usd/${N}_sdf
  grep -q "MESH_SDF_USD" $OUTD/logs/convert.log || { echo "FAIL convert" >> $OUTD/status; exit 1; }; fi
for h in shadow mano; do for k in test bal; do [ -f $W/base_${h}_$k.npz ] || python - $GS/base_${h}_$k.npz $W/base_${h}_$k.npz <<'PY'
import sys, numpy as np
d = dict(np.load(sys.argv[1], allow_pickle=True)); M = len(d["qpos"]); idx = np.arange(min(100, M))
np.savez(sys.argv[2], **{k: (v[idx] if np.ndim(v) and len(v) == M and k != "joint_names" else v) for k, v in d.items()})
PY
done; done
declare -A SHN=([shadow]=official [mano]=mano)
run() { local tag=$1 h=$2 usd=$3; shift 3; local o=$OUTD/${tag}_$h.npz LG=$OUTD/logs/${tag}_$h.log; [ -f $o ] && return
  REPO=$R GPU=$GPU $RUN_GPU $LG tools/torque_test.py --gravity_ramp 0.3 --squeeze_dirs v2 --torque_axis y --object usd:$usd --mass 0.0978 \
    --grasps $W/base_${h}_test.npz --target $W/base_${h}_bal.npz --hand ${SHN[$h]} --solver_iters 128 --copies 2 --k_scale 0.05 \
    --tau_max 30 --t_ramp 60 --sign 1 --log_q --out $o "$@"
  grep -q "^\[run_gpu\] exit 0" $LG || echo "FAIL $tag $h" >> $OUTD/status; }
run cvx shadow $U_CVX; run sdf shadow $U_SDF; run cvx0 shadow $U_CVX --object_friction 0 0; run sdf0 shadow $U_SDF --object_friction 0 0
run cvx mano $U_CVX; run sdf mano $U_SDF
echo "$(date '+%m-%d %H:%M') collider runs done" >> $OUTD/status
