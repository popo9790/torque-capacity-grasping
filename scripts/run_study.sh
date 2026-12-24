#!/bin/bash
# Grasp study, steps 1-2: for every grasp (767, 4 chunks, 4 copies each) measure
#   wl_pos / wl_neg : weightless, torque ramp 0->3 Nm about +x / -x, pose error re-referenced at motor onset
#   w_pos           : with the drill's weight, +x ramp, re-referenced at motor onset
#   probe           : contacts while the static grip holds the drill (weightless), for grasp features
source ~/miniconda3/etc/profile.d/conda.sh; conda activate rpl_isaaclab
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs; mkdir -p $R/res_study
log() { echo "$(date +%H:%M) $*" >> $L/run_study.out; }
cd $B/IsaacLab
EV="--scripted zero --hand official --obs_mode proprio --policy_start stable --ramp 3.0 --profiles 4 --filter_env_collisions --reref_at_motor"
for c in 0 1 2 3; do G=$R/grasps/study/s_c$c.npz
  ./isaaclab.sh -p $R/rl/eval.py $EV --weightless --torque_sign 1 --grasps $G --out $R/res_study/wl_pos_c$c.npz > $L/study_wl_pos_c$c.log 2>&1; log "c$c wl_pos $? $(grep -o 'valid [0-9]*%' $L/study_wl_pos_c$c.log)"
  ./isaaclab.sh -p $R/rl/eval.py $EV --weightless --torque_sign -1 --grasps $G --out $R/res_study/wl_neg_c$c.npz > $L/study_wl_neg_c$c.log 2>&1; log "c$c wl_neg $? $(grep -o 'valid [0-9]*%' $L/study_wl_neg_c$c.log)"
  ./isaaclab.sh -p $R/rl/eval.py $EV --torque_sign 1 --grasps $G --out $R/res_study/w_pos_c$c.npz > $L/study_w_pos_c$c.log 2>&1; log "c$c w_pos $? $(grep -o 'valid [0-9]*%' $L/study_w_pos_c$c.log)"
  ./isaaclab.sh -p $R/tools/probe_contacts.py --grasps $G --copies 4 --weightless --out $R/res_study/probe_c$c.npz > $L/study_probe_c$c.log 2>&1; log "c$c probe $? $(grep '\[probe\] contacts' $L/study_probe_c$c.log)"
done
log "study measurements done"
