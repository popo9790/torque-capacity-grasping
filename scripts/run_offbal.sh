#!/bin/bash
# Balanced squeeze on the official hand (official-geometry grasps), compliant fingers (K = 20): no squeeze vs balanced
# target vs uniform squeeze; with weight and free weightless; both directions. DGA all terms chunk 0 + Dexonomy handle.
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs; G=$R/grasps/c
log() { echo "$(date +%H:%M) $*" >> $L/run_offbal.out; }
source ~/miniconda3/etc/profile.d/conda.sh; conda activate rpl_isaaclab; mkdir -p $R/res_offbal; cd $B/IsaacLab
run() { ./isaaclab.sh -p $R/tools/torque_test.py --hold_drill --k_scale 0.05 --out $R/res_offbal/$1.npz "${@:2}" > $L/offbal_test.log 2>&1 || log "FAIL $1"; }
for gs in "all:all_offref_c0:all_offbal_c0" "dexoh:dexoh_offref:dexoh_offbal"; do IFS=: read s gr gt <<< "$gs"
  for arm in "k20_d0:--delta 0.0" "k20_bal:--target $G/$gt.npz" "k20_d0.02:--delta 0.02" "k20_d0.05:--delta 0.05"; do tag=${arm%%:*}; a=${arm#*:}
    for sg in 1 -1; do t=$([ $sg = 1 ] && echo pos || echo neg)
      run ${s}_${tag}_g_${t} --grasps $G/$gr.npz --sign $sg $a; run ${s}_${tag}_free_${t} --grasps $G/$gr.npz --sign $sg --weightless $a; done
    log "$s $tag"; done; done
log "offbal done"
