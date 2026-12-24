#!/bin/bash
# DGA grasps that held the ribbed grip statically (gravity ramp, delta 0): static stability (ramped 0 -> 20 N push in
# 6 world directions, no torque) and torque capacity (slow ramp 0 -> 3 N m over 6 s, both directions).
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs; G=$R/grasps/cyl
log() { echo "$(date +%H:%M) $*" >> $L/run_held.out; }
source ~/miniconda3/etc/profile.d/conda.sh; conda activate rpl_isaaclab; mkdir -p $R/res_held; cd $B/IsaacLab
GRIP="--object usd:$R/assets/usd/grip_r20_h120/grip_r20_h120.usd --object_friction 1.3 1.1"
run() { ./isaaclab.sh -p $R/tools/torque_test.py --grasps $G/orig_held.npz --gravity_ramp 0.3 --delta 0.0 $GRIP --out $R/res_held/$1.npz "${@:2}" > $L/held_test.log 2>&1 || log "FAIL $1"; }
for d in "px:1 0 0" "nx:-1 0 0" "py:0 1 0" "ny:0 -1 0" "pz:0 0 1" "nz:0 0 -1"; do run force_${d%%:*} --force_dir ${d#*:} --tau_max 20 --t_ramp 4; done; log "static done"
run torque_pos --sign 1 --tau_max 3 --t_ramp 6; run torque_neg --sign -1 --tau_max 3 --t_ramp 6; log "held done"
