#!/bin/bash
# Torque-aware grasp sampling (validated 2026-12-09 on fresh seeds; REPORT.md A8.7; as a sampler filter: A8.8–A8.9):
#   1. Dexonomy with the tool load in its contact QP (weight + 0.5 N m about the torque axis in both directions; tqb task),
#      templates 2_Small_Diameter + 3_Medium_Wrap
#   2. official IsaacLab hand + refinement on its own geometry (tools/refine_official.py, incl. the J0/J1 tendon)
#   3. selection by the torque-resisting structure rule on that geometry (tools/select_torque_grasps.py, all four of:
#      thumb opposition >= 120 deg, thumb touching with a non-distal segment, fingers mostly non-distal, ring finger in contact)
# Output: grasps/sampled/<object>_s<seed>_selected.npz (official-hand format, ready for tools/torque_test.py).
#
# usage: scripts/sample_torque_aware.sh grip|drill <seed> [epochs=25]
# Needs: patches/dexonomy_task_wrench_opposition.patch applied, tools/make_dexonomy_drill.py and tools/make_dexonomy_tasks.py run.
set -e
OBJ=$1; SEED=$2; EPOCHS=${3:-25}
[ -z "$OBJ" ] || [ -z "$SEED" ] && { echo "usage: $0 grip|drill <seed> [epochs]"; exit 1; }
R=$(cd "$(dirname "$0")/.." && pwd); X=$R/third_party/Dexonomy; OUT=$R/grasps/sampled; mkdir -p $OUT
case $OBJ in
  grip)  ASSET=DGN_grip;  CFG=scene_cfg_tqb;        CONV="--asset grip --mesh assets/cylinder/grip_r20_h120.obj"; AXIS="--axis 0 1 0 --center 0 0 0";;
  drill) ASSET=DGN_drill; CFG=scene_cfg_handle_tqb; CONV="--asset drill"; AXIS="--axis 0.075 -0.996 0.041 --center -0.007 0.002 0.023";;
  *) echo "object must be grip or drill"; exit 1;;
esac
source ~/miniconda3/etc/profile.d/conda.sh; export MUJOCO_GL=egl DEXO_SEED=$SEED
P=$OUT/${OBJ}_s${SEED}; exps=""
conda activate dexonomy; cd $X
for t in 2_Small_Diameter 3_Medium_Wrap; do e=ta_${OBJ}_s${SEED}_${t%%_*}; C="hand=shadow exp_name=$e n_worker=8"
  [ -d output/${e}_shadow/grasp_data ] || { dexrun op=init $C tmpl_name=$t 'init_gpu=[0]' "op.object.cfg_path=assets/object/$ASSET/$CFG/**/floating/*.npy" \
      op.epoch=$EPOCHS op.filter.general.n_final=50 > $P.dexonomy_init_${t%%_*}.log 2>&1; dexrun op=grasp $C > $P.dexonomy_grasp_${t%%_*}.log 2>&1; }
  exps="$exps $X/output/${e}_shadow"; done
cd $R; python tools/convert_dexonomy.py $exps $CONV --use grasp --out ${P}_raw.npz 2>&1 | grep -v Warp | tail -1
conda activate rpl_isaaclab; python tools/convert_grasps_official.py ${P}_raw.npz ${P}_off.npz > /dev/null
conda activate dga; python tools/refine_official.py ${P}_off.npz ${P}_offref.npz 2>&1 | grep after
python tools/select_torque_grasps.py ${P}_offref.npz $AXIS --min_score 4 --out ${P}_selected.npz --scores ${P}_scores.npz 2>&1 | grep -v Warn
