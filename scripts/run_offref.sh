#!/bin/bash
# Re-test after refining every grasp set on the official hand's own geometry (tools/refine_official.py):
# normal test with weight (all arms) and free weightless (orig/handle/all + Dexonomy), delta 0, both directions.
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs; G=$R/grasps/c
log() { echo "$(date +%H:%M) $*" >> $L/run_offref.out; }
source ~/miniconda3/etc/profile.d/conda.sh; conda activate rpl_isaaclab; mkdir -p $R/res_offref; cd $B/IsaacLab
run() { ./isaaclab.sh -p $R/tools/torque_test.py --hold_drill --delta 0.0 --out $R/res_offref/$1.npz "${@:2}" > $L/offref_test.log 2>&1 || log "FAIL $1"; }
for s in dexoh dexof; do for sg in 1 -1; do t=$([ $sg = 1 ] && echo pos || echo neg)
  run ${s}_g_${t} --grasps $G/${s}_offref.npz --sign $sg; run ${s}_free_${t} --grasps $G/${s}_offref.npz --sign $sg --weightless; done; log "$s"; done
for a in orig handle palm rl thumb all no_palm no_rl no_thumb; do for c in 0 1 2 3; do for sg in 1 -1; do t=$([ $sg = 1 ] && echo pos || echo neg)
  run ${a}_g_${t}_c$c --grasps $G/${a}_offref_c$c.npz --sign $sg
  case $a in orig|handle|all) run ${a}_free_${t}_c$c --grasps $G/${a}_offref_c$c.npz --sign $sg --weightless;; esac
  done; done; log "$a"; done
log "offref done"
