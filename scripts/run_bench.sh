#!/bin/bash
# Torque bench (drill on a revolute joint about the chuck axis, weightless): pure torque tolerance, both directions.
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs
log() { echo "$(date +%H:%M) $*" >> $L/run_bench.out; }
source ~/miniconda3/etc/profile.d/conda.sh; conda activate rpl_isaaclab; mkdir -p $R/res_bench; cd $B/IsaacLab
run() { ./isaaclab.sh -p $R/tools/torque_test.py --grasps $1 --bench --out $R/res_bench/$2.npz "${@:3}" > $L/bench_test.log 2>&1 || log "FAIL $2"; }
D=0.0
for s in dexoh_grasp dexoh_squeeze dexof_grasp dexof_squeeze; do
  for sg in pos neg; do run $R/grasps/c/${s}_off.npz ${s}_${sg}_d$D --sign $([ $sg = pos ] && echo 1 || echo -1) --delta $D; done; log "$s"; done
for a in orig handle all; do for c in 0 1 2 3; do
  for sg in pos neg; do run $R/grasps/c/${a}_refoff_c$c.npz ${a}_${sg}_d${D}_c$c --sign $([ $sg = pos ] && echo 1 || echo -1) --delta $D; done; done; log "$a"; done
log "bench done"
