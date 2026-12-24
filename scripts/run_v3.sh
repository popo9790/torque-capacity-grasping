#!/bin/bash
# Grasp-selection test on a NEW DGA pool: probe contacts -> metrics -> sets (top / random / held / top_held)
# -> evaluate B2 (static grip) and the single-gear-change MLP (zero-shot; trained on the 68 baseline grasps).
source ~/miniconda3/etc/profile.d/conda.sh; conda activate rpl_isaaclab
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs
log() { echo "$(date +%H:%M) $*" >> $L/run_v3.out; }
log "waiting for the pool and the flag run"
until grep -q "gen done" $L/gen_v3.out 2>/dev/null && grep -q "flag pipeline done" $L/run_flag.out; do sleep 120; done
log "start"
cd $B/IsaacLab
./isaaclab.sh -p $R/tools/probe_contacts.py --grasps $R/grasps/v3_pool_official.npz --copies 4 --out $R/res_handle/contacts_v3.npz > $L/probe_v3.log 2>&1
log "probe exit $? $(grep '\[probe\]' $L/probe_v3.log | tail -1)"
cd $R
python tools/grasp_metrics.py res_handle/contacts_v3.npz res_handle/grasp_metrics_v3.npz --no_outcomes >> $L/run_v3.out 2>&1
python tools/select_grasps.py grasps/v3_pool_official.npz res_handle/grasp_metrics_v3.npz grasps/v3_sel --k 68 >> $L/run_v3.out 2>&1
cd $B/IsaacLab
EV="--hand official --obs_mode proprio --policy_start stable --pairs --switch_s 2.0 --levels 0.5 1 1.5 2.5 --filter_env_collisions"
MLP=$(grep -o "\-> .*" $L/sw1_train_mlp.log | head -1 | cut -c4-)/model_best.pt
for s in top random held top_held; do
  ./isaaclab.sh -p $R/rl/eval.py --scripted zero $EV --grasps $R/grasps/v3_sel_$s.npz --out $R/res_rl/v3_${s}_zero.npz > $L/v3_${s}_zero.log 2>&1
  log "B2  $s exit $? $(grep '\[eval\]' $L/v3_${s}_zero.log)"
  ./isaaclab.sh -p $R/rl/eval.py --variant mlp --ckpt $MLP $EV --grasps $R/grasps/v3_sel_$s.npz --out $R/res_rl/v3_${s}_mlp.npz > $L/v3_${s}_mlp.log 2>&1
  log "MLP $s exit $? $(grep '\[eval\]' $L/v3_${s}_mlp.log)"
done
log "v3 pipeline done"
