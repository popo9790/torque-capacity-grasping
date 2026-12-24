#!/bin/bash
# Is the drill too heavy? Same official-geometry grasps, drill mass 0.1 / 0.3 / 0.6 kg (0.895 kg = res_offref),
# normal test with weight, delta 0, both directions. DGA original + all terms (chunks 0-1, 256 grasps) and Dexonomy handle.
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs; G=$R/grasps/c
until grep -q "offref done" $L/run_offref.out 2>/dev/null || ! pgrep -f run_offref.sh >/dev/null; do sleep 30; done
log() { echo "$(date +%H:%M) $*" >> $L/run_mass.out; }
source ~/miniconda3/etc/profile.d/conda.sh; conda activate rpl_isaaclab; mkdir -p $R/res_mass; cd $B/IsaacLab
run() { ./isaaclab.sh -p $R/tools/torque_test.py --hold_drill --delta 0.0 --out $R/res_mass/$1.npz "${@:2}" > $L/mass_test.log 2>&1 || log "FAIL $1"; }
for m in 0.1 0.3 0.6; do
  for sg in 1 -1; do t=$([ $sg = 1 ] && echo pos || echo neg)
    run dexoh_m${m}_${t} --grasps $G/dexoh_offref.npz --sign $sg --mass $m
    for a in orig all; do for c in 0 1; do run ${a}_m${m}_${t}_c$c --grasps $G/${a}_offref_c$c.npz --sign $sg --mass $m; done; done
  done; log "mass $m"; done
log "mass done"
