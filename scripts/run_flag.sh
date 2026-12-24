#!/bin/bash
# Motor-on flag experiment: same as run_sw1.sh (single gear change, hand sensing only) but the policy also observes
# whether the motor is on (0/1). MLP only. Evaluate model_best.pt with action logging.
source ~/miniconda3/etc/profile.d/conda.sh; conda activate rpl_isaaclab
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs
log() { echo "$(date +%H:%M) $*" >> $L/run_flag.out; }
log "start"
cd $B/IsaacLab
TR="--hand official --reward v2 --obs_mode proprio --policy_start stable --torque_max 3.0 --n_switch 1 --seg_range 0.6 3.4 --filter_env_collisions --motor_flag"
EV="--hand official --obs_mode proprio --policy_start stable --pairs --switch_s 2.0 --levels 0.5 1 1.5 2.5 --filter_env_collisions --motor_flag --log_actions"
./isaaclab.sh -p $R/rl/train.py --variant mlp $TR --run_name mlp_sw1_flag_prop_s42 > $L/flag_train_mlp.log 2>&1
log "train mlp exit $? $(grep '\[conv\] converged\|\[conv\] collapse' $L/flag_train_mlp.log) | stack errors $(grep -c collisionStackSize $L/flag_train_mlp.log)"
D=$(grep -o "\-> .*" $L/flag_train_mlp.log | head -1 | cut -c4-)
./isaaclab.sh -p $R/rl/eval.py --variant mlp --ckpt $D/model_best.pt $EV --out $R/res_rl/flag_mlp.npz > $L/flag_eval_mlp.log 2>&1
log "eval mlp (best $(cat $D/best.json)) exit $? $(grep '\[eval\]' $L/flag_eval_mlp.log)"
log "flag pipeline done"
