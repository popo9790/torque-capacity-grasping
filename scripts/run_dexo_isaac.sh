#!/bin/bash
# Dexonomy grasps (converted to the official hand) in the same clean torque test as the refined DGA arms (res_ref):
# drill held until 1.0 s, torque ramp 0->5 Nm from 1.5 s, both directions, with weight and weightless.
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs
log() { echo "$(date +%H:%M) $*" >> $L/run_dexo_isaac.out; }
source ~/miniconda3/etc/profile.d/conda.sh; conda activate rpl_isaaclab; mkdir -p $R/res_dexo; cd $B/IsaacLab
run() { ./isaaclab.sh -p $R/tools/torque_test.py --grasps $R/grasps/c/$1_off.npz --hold_drill --out $R/res_dexo/$2.npz "${@:3}" > $L/dexo_isaac_test.log 2>&1 || log "FAIL $2"; }
for s in dexoh_grasp dexof_grasp; do a=${s%_grasp}
  for d in 0.0 0.3; do run $s ${a}_g_pos_d$d --sign 1 --delta $d; run $s ${a}_g_neg_d$d --sign -1 --delta $d; log "$a d$d weight"; done
  run $s ${a}_w_pos_d0.3 --sign 1 --weightless; run $s ${a}_w_neg_d0.3 --sign -1 --weightless; log "$a weightless"; done
for s in dexoh_squeeze dexof_squeeze; do a=${s%_squeeze}sq
  run $s ${a}_g_pos_d0.0 --sign 1 --delta 0.0; run $s ${a}_g_neg_d0.0 --sign -1 --delta 0.0; log "$a squeeze pose d0"; done
log "dexo isaac done"
