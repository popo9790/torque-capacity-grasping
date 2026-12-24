#!/bin/bash
# Dexonomy grasps on the drill handle (Shadow Hand): init (GPU) -> grasp refinement (MuJoCo) -> eval (MuJoCo)
source ~/miniconda3/etc/profile.d/conda.sh; conda activate dexonomy; export MUJOCO_GL=egl
cd ${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}/third_party/Dexonomy
L=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}/logs; log() { echo "$(date +%H:%M) $*" >> $L/run_dexonomy.out; }
COMMON="hand=shadow exp_name=drill n_worker=8 obj_mass=0.895 op.object.cfg_path=assets/object/drill/scene_cfg/**/floating/*.npy"
for t in 1_Large_Diameter 2_Small_Diameter 3_Medium_Wrap 5_Light_Tool; do
  dexrun op=init $COMMON tmpl_name=$t 'init_gpu=[0]' op.epoch=20 op.filter.general.n_final=50 > $L/dexo_init_$t.log 2>&1
  log "init $t exit $? $(find output/drill_shadow/init_data/$t -name '*.npy' 2>/dev/null | wc -l) inits"
done
dexrun op=grasp $COMMON > $L/dexo_grasp.log 2>&1; log "grasp exit $? $(find output/drill_shadow/grasp_data -name '*.npy' | wc -l) refined"
dexrun op=eval $COMMON > $L/dexo_eval.log 2>&1; log "eval exit $? $(find output/drill_shadow/succ_grasp -name '*.npy' | wc -l) successful"
dexrun op=stat $COMMON > $L/dexo_stat.log 2>&1; log "stat done"
