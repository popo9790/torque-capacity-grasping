#!/bin/bash
# Experiment S, phase 1 (protocol-independent): MANO (human hand) grasps. Pre-registered 2026-12-12 ~00:40 before running.
# Setup (third_party, not in git): Dexonomy assets/hand/mano/right.xml option typo fixed (noslip_stepations -> noslip_iterations;
#   original kept as right.xml.orig); keypoints from tools/make_mano_keypoints.py (checked against the shipped 4_Adducted_Thumb
#   annotation: normals cos 0.8-1.0, 4-9 mm); wrap templates synthesised by tools/synth_wrap_template.py:
#   1_Large_Diameter (--radius 0.025, index/middle/ring/pinky 2+3, thumb3, palm), 3_Medium_Wrap (--radius 0.02, 1x+2 of the four
#   fingers, thumb3, palm); plus the shipped 4_Adducted_Thumb; then dexrun op=tmpl hand=mano.
#   seed-99 test yields per init: Large Diameter 31 %, Medium Wrap 3 %, Adducted Thumb 72 %.
# Generation: grip, fresh seeds 201/202; epochs LD 30, MW 60, AT 15 -> tools/convert_dexonomy_hand.py --hand mano (exact mapping).
# Refinement of the same grasps: base, and v2 structure objective (--w_struct 10 --struct_v 2; Exp N weight rule on seed 99:
#   largest of 0.3/1/3/10 with <= 2 % penetrating > 1 mm and median motion <= base + 3 mm; base 1.1 mm, w10 3.7 mm (w3 5.9 mm
#   fails: the rule is not monotone here, it is applied as written)).
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs; X=$R/third_party/Dexonomy; G=$R/grasps/mn
log() { echo "$(date +%H:%M) $*" >> $L/run_expS.out; }
source ~/miniconda3/etc/profile.d/conda.sh; export MUJOCO_GL=egl
for s in 201 202; do export DEXO_SEED=$s; exps=""; conda activate dexonomy; cd $X
  [ -f $G/v2_s${s}_offref.npz ] && continue
  for spec in 1_Large_Diameter:30 3_Medium_Wrap:60 4_Adducted_Thumb:15; do t=${spec%%:*}; ep=${spec##*:}; e=mns_s${s}_${t%%_*}; C="hand=mano exp_name=$e n_worker=8"
    [ -d output/${e}_mano/grasp_data ] || { timeout 3600 dexrun op=init $C tmpl_name=$t 'init_gpu=[0]' "op.object.cfg_path=assets/object/DGN_grip/scene_cfg/**/floating/*.npy" op.epoch=$ep op.filter.general.n_final=50 > $L/expS_${e}_init.log 2>&1
      timeout 3600 dexrun op=grasp $C > $L/expS_${e}_grasp.log 2>&1; }
    log "$e: init $(find output/${e}_mano/init_data -name '*.npy' | wc -l) grasp $(find output/${e}_mano/grasp_data -name '*.npy' 2>/dev/null | wc -l)"
    exps="$exps $X/output/${e}_mano"; done
  cd $R; python tools/convert_dexonomy_hand.py --hand mano $exps --out $G/s${s}_raw.npz 2>&1 | grep -v Warp | tail -1 >> $L/run_expS.out
  conda activate dga; nk=$(python tools/chunk_grasps.py split $G/s${s}_raw.npz --size 256); pb=""; pv=""
  for ((k=0; k<nk; k++)); do
    python tools/refine_official.py $G/s${s}_raw_k$k.npz $G/base_s${s}_k$k.npz --hand mano >> $L/expS_ref_base_$s.log 2>&1
    python tools/refine_official.py $G/s${s}_raw_k$k.npz $G/v2_s${s}_k$k.npz --hand mano --w_struct 10 --struct_v 2 >> $L/expS_ref_v2_$s.log 2>&1
    pb="$pb $G/base_s${s}_k$k.npz"; pv="$pv $G/v2_s${s}_k$k.npz"; done
  python tools/chunk_grasps.py cat $G/base_s${s}_offref.npz $pb >> $L/run_expS.out || { log "refine failed"; exit 1; }
  python tools/chunk_grasps.py cat $G/v2_s${s}_offref.npz $pv >> $L/run_expS.out || { log "refine failed"; exit 1; }
  rm -f $pb $pv $G/s${s}_raw_k*.npz
done
log "expS gen done"
