#!/bin/bash
# Single gear-change experiment (hand sensing only): levels 0.5/1/1.5/2.5 N·m in eval (all 12 ordered pairs, switch at
# 2 s after motor onset); training draws a start level and ONE switch (0.6–3.4 s later), torque 0–3 N·m.
# Policy takes over at the stable-grasp flag; environments do not collide with each other. Evaluate model_best.pt.
source ~/miniconda3/etc/profile.d/conda.sh; conda activate rpl_isaaclab
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs
log() { echo "$(date +%H:%M) $*" >> $L/run_sw1.out; }
log "start"
cd $B/IsaacLab
TR="--hand official --reward v2 --obs_mode proprio --policy_start stable --torque_max 3.0 --n_switch 1 --seg_range 0.6 3.4 --filter_env_collisions"
EV="--hand official --obs_mode proprio --policy_start stable --pairs --switch_s 2.0 --levels 0.5 1 1.5 2.5 --filter_env_collisions"
for v in oracle mlp; do
  ./isaaclab.sh -p $R/rl/train.py --variant $v $TR --run_name ${v}_sw1_prop_s42 > $L/sw1_train_$v.log 2>&1
  log "train $v exit $? $(grep '\[conv\] converged\|\[conv\] collapse' $L/sw1_train_$v.log) | stack errors $(grep -c collisionStackSize $L/sw1_train_$v.log)"
  D=$(grep -o "\-> .*" $L/sw1_train_$v.log | head -1 | cut -c4-)
  ./isaaclab.sh -p $R/rl/eval.py --variant $v --ckpt $D/model_best.pt $EV --out $R/res_rl/sw1_$v.npz > $L/sw1_eval_$v.log 2>&1
  log "eval $v (best $(cat $D/best.json)) exit $? $(grep '\[eval\]' $L/sw1_eval_$v.log)"
done
log "sw1 pipeline done"
