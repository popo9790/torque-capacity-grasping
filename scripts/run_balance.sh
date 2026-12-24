#!/bin/bash
# Contact-force balance on DGA (all terms, refined), chunk 0 (128 grasps): does closing the gaps (snap) and a balanced
# squeeze target reduce the drops before the torque? Free weightless test and the normal test with weight, delta 0.
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs; G=$R/grasps/c
log() { echo "$(date +%H:%M) $*" >> $L/run_balance.out; }
source ~/miniconda3/etc/profile.d/conda.sh; conda activate rpl_isaaclab; mkdir -p $R/res_bal; cd $B/IsaacLab
run() { ./isaaclab.sh -p $R/tools/torque_test.py --hold_drill --delta 0.0 --out $R/res_bal/$1.npz "${@:2}" > $L/bal_test.log 2>&1 || log "FAIL $1"; }
c=0
for arm in "ref_k1:--grasps $G/all_refoff_c$c.npz" "snap_k1:--grasps $G/all_snap_off_c$c.npz" \
           "bal_k1:--grasps $G/all_snap_off_c$c.npz --target $G/all_bal_target_off_c$c.npz" \
           "ref_k005:--grasps $G/all_refoff_c$c.npz --k_scale 0.05" "snap_k005:--grasps $G/all_snap_off_c$c.npz --k_scale 0.05" \
           "bal_k005:--grasps $G/all_snap_off_c$c.npz --target $G/all_balk_target_off_c$c.npz --k_scale 0.05"; do
  tag=${arm%%:*}; a=${arm#*:}
  for sg in 1 -1; do s=$([ $sg = 1 ] && echo pos || echo neg)
    run ${tag}_free_${s}_c$c $a --weightless --sign $sg
    run ${tag}_g_${s}_c$c $a --sign $sg; done
  log "$tag"; done
log "balance done"
