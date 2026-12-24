#!/bin/bash
# Grasp study step 4: (1) ramp to 5 Nm both directions for all grasps; (2) finger ablation on balanced >=4-finger grasps.
source ~/miniconda3/etc/profile.d/conda.sh; conda activate rpl_isaaclab
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs
log() { echo "$(date +%H:%M) $*" >> $L/run_study2.out; }
cd $B/IsaacLab
EV="--scripted zero --hand official --obs_mode proprio --policy_start stable --ramp 5.0 --profiles 4 --filter_env_collisions --reref_at_motor --weightless"
for c in 0 1 2 3; do for sg in 1 -1; do t=$([ $sg = 1 ] && echo pos || echo neg)
  ./isaaclab.sh -p $R/rl/eval.py $EV --torque_sign $sg --grasps $R/grasps/study/s_c$c.npz --out $R/res_study/wl5_${t}_c$c.npz > $L/study5_${t}_c$c.log 2>&1; log "c$c wl5_$t $?"; done; done
for f in -1 0 1 2 3 4; do for sg in 1 -1; do t=$([ $sg = 1 ] && echo pos || echo neg)
  ./isaaclab.sh -p $R/rl/eval.py $EV --torque_sign $sg --ablate_finger $f --grasps $R/grasps/study/ablate_set.npz --out $R/res_study/abl_f${f}_$t.npz > $L/study_abl_f${f}_$t.log 2>&1; log "ablate f$f $t $?"; done; done
log "study2 done"
