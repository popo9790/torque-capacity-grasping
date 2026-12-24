#!/bin/bash
# New protocol: policy takes over when the stable-grasp flag fires (static grip before) + contact-drop fix. Retrain B5-B8.
# Full observation first (Fig. 8), then proprio (Fig. 9). Results: res_rl/ps_<variant>.npz, res_rl/ps_prop_<variant>.npz
source ~/miniconda3/etc/profile.d/conda.sh; conda activate rpl_isaaclab
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs
log() { echo "$(date +%H:%M) $*" >> $L/run_ps.out; }
log "waiting for run_fix"
until grep -q "fix pipeline done" $L/run_fix.out; do sleep 120; done
cd $B/IsaacLab
for OM in full proprio; do
  P=$([ $OM = proprio ] && echo "ps_prop" || echo "ps")
  log "=== obs_mode $OM ==="
  TR="--hand official --reward v2 --torque_max 5 --obs_mode $OM --policy_start stable"
  for v in oracle mlp lstm rma_teacher; do
    ./isaaclab.sh -p $R/rl/train.py --variant $v $TR > $L/${P}_train_$v.log 2>&1
    log "train $OM $v exit $? $(grep '\[conv\] converged' $L/${P}_train_$v.log) | stack errors $(grep -c collisionStackSize $L/${P}_train_$v.log)"
  done
  T=$(grep -o "\-> .*" $L/${P}_train_rma_teacher.log | head -1 | cut -c4-); TCK=$(ls $T/model_*.pt | sort -V | tail -1)
  ./isaaclab.sh -p $R/rl/rma_adapt.py --teacher $TCK --iters 15000 --hand official --torque_max 5 --obs_mode $OM --policy_start stable > $L/${P}_train_rma_adapt.log 2>&1
  log "rma_adapt $OM exit $?"
  EV="--hand official --obs_mode $OM --policy_start stable --levels 0.5 1 2 4"
  for v in oracle mlp lstm rma_teacher; do
    D=$(grep -o "\-> .*" $L/${P}_train_$v.log | head -1 | cut -c4-); CK=$(ls $D/model_*.pt | sort -V | tail -1)
    ./isaaclab.sh -p $R/rl/eval.py --variant $v --ckpt $CK $EV --out $R/res_rl/${P}_$v.npz > $L/${P}_eval_$v.log 2>&1
    log "eval $OM $v ($(basename $CK)) exit $? $(grep '\[eval\]' $L/${P}_eval_$v.log)"
  done
  ./isaaclab.sh -p $R/rl/eval.py --variant rma --ckpt $T/rma_adapt.pt $EV --out $R/res_rl/${P}_rma.npz > $L/${P}_eval_rma.log 2>&1
  log "eval $OM rma exit $? $(grep '\[eval\]' $L/${P}_eval_rma.log)"
  log "obs_mode $OM done"
done
log "ps pipeline done"
