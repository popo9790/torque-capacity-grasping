#!/bin/bash
# Dexonomy on cylinder handles: ribbed rubber grip (ribs 1 mm, friction 1.3/1.1) and smooth cylinder.
# Power-grasp templates 1/2/3 -> official hand -> refine on the official geometry (+ tendon) -> IsaacLab hold test.
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs; X=$R/third_party/Dexonomy; G=$R/grasps/cyl
log() { echo "$(date +%H:%M) $*" >> $L/run_dexo_cyl.out; }
source ~/miniconda3/etc/profile.d/conda.sh; export MUJOCO_GL=egl
conda activate dexonomy; cd $X
for obj in grip cyl; do exps=""
  for t in 1_Large_Diameter 2_Small_Diameter 3_Medium_Wrap; do e=${obj}_${t%%_*}; C="hand=shadow exp_name=$e n_worker=8"
    [ -d output/${e}_shadow/grasp_data ] || { timeout 1800 dexrun op=init $C tmpl_name=$t 'init_gpu=[0]' "op.object.cfg_path=assets/object/DGN_$obj/scene_cfg/**/floating/*.npy" op.epoch=10 op.filter.general.n_final=50 > $L/dc_${e}_init.log 2>&1
      timeout 1800 dexrun op=grasp $C > $L/dc_${e}_grasp.log 2>&1; timeout 1800 dexrun op=eval $C > $L/dc_${e}_eval.log 2>&1; }
    log "$e: grasp $(find output/${e}_shadow/grasp_data -name '*.npy' 2>/dev/null | wc -l) succ $(find output/${e}_shadow/succ_grasp -name '*.npy' 2>/dev/null | wc -l)"
    exps="$exps $X/output/${e}_shadow"; done
  cd $R; m=$([ $obj = grip ] && echo grip_r20_h120 || echo cyl_r20_h120)
  python tools/convert_dexonomy.py $exps --asset $obj --mesh assets/cylinder/$m.obj --out $G/dexo_${obj}_raw.npz 2>&1 | grep -v Warp | tail -1 >> $L/run_dexo_cyl.out
  conda activate rpl_isaaclab; python tools/convert_grasps_official.py $G/dexo_${obj}_raw.npz $G/dexo_${obj}_off.npz > /dev/null
  conda activate dga; python tools/refine_official.py $G/dexo_${obj}_off.npz $G/dexo_${obj}_offref.npz > $L/dc_${obj}_offref.log 2>&1; log "$obj official: $(grep after $L/dc_${obj}_offref.log)"
  conda activate dexonomy; cd $X; done
cd $B/IsaacLab; conda activate rpl_isaaclab; mkdir -p $R/res_cyl
run() { ./isaaclab.sh -p $R/tools/torque_test.py --hold_drill --out $R/res_cyl/$1.npz "${@:2}" > $L/dc_test.log 2>&1 || log "FAIL $1"; }
GRIP="--object usd:$R/assets/usd/grip_r20_h120/grip_r20_h120.usd --object_friction 1.3 1.1"
CYL="--object usd:$R/assets/usd/cyl_r20_h120/cyl_r20_h120.usd"
for set in "dexo_grip:$G/dexo_grip_offref.npz:$GRIP" "dexo_cyl:$G/dexo_cyl_offref.npz:$CYL" "dga_on_grip:$G/orig_offref.npz:$GRIP"; do
  IFS=: read tag gf obj <<< "$set"
  for sg in 1 -1; do t=$([ $sg = 1 ] && echo pos || echo neg)
    run ${tag}_g_${t} --grasps $gf --sign $sg --delta 0.0 $obj
    run ${tag}_free_${t} --grasps $gf --sign $sg --delta 0.0 --weightless $obj
    run ${tag}_k20sq_g_${t} --grasps $gf --sign $sg --delta 0.05 --k_scale 0.05 $obj; done; log "tested $tag"; done
log "dexo cyl done"
