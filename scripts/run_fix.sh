#!/bin/bash
# After the contact-drop fix (gpu_collision_stack_size 2**27): grasp capacity test, then retrain the full-obs Oracle.
source ~/miniconda3/etc/profile.d/conda.sh; conda activate rpl_isaaclab
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs
log() { echo "$(date +%H:%M) $*" >> $L/run_fix.out; }
log "start"
cd $B/IsaacLab
C="--grasps $R/grasps/official_handle_baseline.npz --hand official --headless --collision sdf --effort_profile shadow --schedule ramp --torques 6 --n_profiles 4 --t_motor 6.0 --controller static"
./isaaclab.sh -p $R/sim/drill_test.py $C --close_delta 0.3 --out $R/res_handle/cap_b2.npz > $L/cap_b2.log 2>&1; log "cap_b2 exit $?"
./isaaclab.sh -p $R/sim/drill_test.py $C --close_delta 3.0 --out $R/res_handle/cap_b3.npz > $L/cap_b3.log 2>&1; log "cap_b3 exit $?"
(cd $R && python3 tools/grasp_capacity.py --ramp res_handle/cap_b2.npz res_handle/cap_b3.npz --out res_handle/grasp_capacity.npz \
  --results res_handle/off_hi_b2.npz res_handle/off_hi_b3.npz res_handle/off_hi_b4.npz res_rl/off_zero_action.npz res_rl/off_oracle.npz \
  res_rl/off_mlp.npz res_rl/off_lstm.npz res_rl/off_rma_teacher.npz res_rl/off_rma.npz res_rl/prop_oracle_early.npz res_rl/prop_mlp_early.npz res_rl/prop_lstm_early.npz \
  > $L/capacity_report.txt 2>&1)
log "capacity done"
./isaaclab.sh -p $R/rl/train.py --variant oracle --hand official --reward v2 --torque_max 5 > $L/fix_train_oracle.log 2>&1
log "train oracle exit $? $(grep '\[conv\] converged' $L/fix_train_oracle.log) $(grep -c collisionStackSize $L/fix_train_oracle.log) stack errors"
D=$(grep -o "\-> .*" $L/fix_train_oracle.log | head -1 | cut -c4-); CK=$(ls $D/model_*.pt | sort -V | tail -1)
./isaaclab.sh -p $R/rl/eval.py --variant oracle --ckpt $CK --hand official --levels 0.5 1 2 4 --out $R/res_rl/fix_off_oracle.npz > $L/fix_eval_oracle.log 2>&1
log "eval oracle ($D $(basename $CK)) exit $? $(grep '\[eval\]' $L/fix_eval_oracle.log)"
(cd $R && python3 tools/eval_schedule.py --pair res_rl/off_oracle.npz res_rl/fix_off_oracle.npz > $L/fix_compare_oracle.txt 2>&1)
log "fix pipeline done"
