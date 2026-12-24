#!/bin/bash
# DGA grasps on the DGA hand model (same geometry as generation/refinement), chunk 0: refined vs snapped vs balanced
# vs uniform squeeze; free weightless and with weight; both directions.
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs; G=$R/grasps/c
log() { echo "$(date +%H:%M) $*" >> $L/run_dgahand.out; }
source ~/miniconda3/etc/profile.d/conda.sh; conda activate rpl_isaaclab; cd $B/IsaacLab
run() { ./isaaclab.sh -p $R/tools/torque_test.py --hand dga --hold_drill --log_forces --out $R/res_bal/$1.npz "${@:2}" > $L/dgahand_test.log 2>&1 || log "FAIL $1"; }
c=0
for arm in "ref_d0:--grasps $G/all_ref_c$c.npz --delta 0.0" "snap_d0:--grasps $G/all_snap_c$c.npz --delta 0.0" \
           "bal:--grasps $G/all_snap_c$c.npz --target $G/all_bal_target_c$c.npz" \
           "snap_d0.1:--grasps $G/all_snap_c$c.npz --delta 0.1" "snap_d0.3:--grasps $G/all_snap_c$c.npz --delta 0.3"; do
  tag=${arm%%:*}; a=${arm#*:}
  for sg in 1 -1; do s=$([ $sg = 1 ] && echo pos || echo neg)
    run dgahand_${tag}_free_${s}_c$c $a --weightless --sign $sg
    run dgahand_${tag}_g_${s}_c$c $a --sign $sg; done
  log "$tag"; done
log "dgahand done"
