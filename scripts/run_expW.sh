#!/bin/bash
# Experiment W ("approach 1"): torque-resisting structure written INTO Dexonomy's optimisation, with the finger joints free
# (third_party/Dexonomy dexonomy/op/init_struct.py, REPORT A8.34). Pre-registered 2026-12-14 before running (user approved).
# Arms per hand (same templates / epochs as each hand's original experiment, fresh seed 401, scene_cfg_hW: handle axis,
#   torque axis; stage-B contact metrics logged, no filtering):
#   base = original Dexonomy;  jreg = joint + pose optimisation with NO structure terms (control: the extra freedom alone);
#   jall = joint + pose optimisation with span 10, couple 10, root_w 2 (the setting chosen from the seed-99 pilot, A8.34).
# Tests as Exp V: conversion, standard refinement, static screen at 16 iterations (not MANO), at most 600 tested grasps per arm
#   (random, seed 0), torque +-x and 6-direction pushes at protocol C (pushes no squeeze; MANO with the 0.05 squeeze).
# Primary (per hand, then pooled with hand fixed effects): jall vs base at equal S_min -- regression Q ~ arm + S_min + S_min^2
#   AND 1-to-1 matching |dS| <= 1 N; "torque-specific" only if both are positive and the regression is significant.
# Secondary: jall vs jreg (same criterion: the structure terms beyond the extra freedom); raw Q; S_min; Q >= 1 grasps per init;
#   manipulation (stage-B span / couple / leaf share per arm).
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs; X=$R/third_party/Dexonomy
log() { echo "$(date +%H:%M) $*" >> $L/run_expW.out; }
source ~/miniconda3/etc/profile.d/conda.sh; export MUJOCO_GL=egl
GRIPOBJ="--object usd:$R/assets/usd/grip_r20_h120/grip_r20_h120.usd --object_friction 1.3 1.1"
C="--solver_iters 128 --copies 2"; TQ="--delta 0.05 --k_scale 0.05 --tau_max 6 --t_ramp 12"
sim() { ( cd $B/IsaacLab; conda activate rpl_isaaclab; ./isaaclab.sh -p $R/tools/torque_test.py --gravity_ramp 0.3 --squeeze_dirs v2 $GRIPOBJ "$@" > $L/expW_test.log 2>&1 ) || log "FAIL $*"
        local n=$(grep -c collisionStackSize $L/expW_test.log); [ "$n" -gt 0 ] && log "OVERFLOW ($n) in: $*"
        local c=$(grep -c "Cuda context manager error" $L/expW_test.log); [ "$c" -gt 0 ] && log "CUDA ERROR ($c) in: $*"; }
csim() { local H=$1 OUT=$2 CS=$3; shift 3; [ -f $OUT ] && return; conda activate dga; local nk=$(python $R/tools/chunk_grasps.py split $H --size $CS); local parts=""
  for ((k=0; k<nk; k++)); do [ -f ${OUT%.npz}_k$k.npz ] || sim --grasps ${H%.npz}_k$k.npz "$@" --out ${OUT%.npz}_k$k.npz; parts="$parts ${OUT%.npz}_k$k.npz"; done
  conda activate dga; python $R/tools/chunk_grasps.py merge $OUT $parts > /dev/null; rm -f $parts ${H%.npz}_k*.npz; }
HANDS=("shadow shadow official shadow 2_Small_Diameter:25,3_Medium_Wrap:25" "allegro allegro allegro allegro 1_Large_Diameter:25,6_Prismatic_4_Finger:25,10_Power_Disk:25"
       "leap leap leap leap 1_Large_Diameter:100,4_Adducted_Thumb:25,fingertip_large:25" "dex3 unitree_g1 dex3 dex3 1_Large_Diameter:100,3_Medium_Wrap:100,6_Prismatic_4_Finger:50"
       "mano mano mano mano 1_Large_Diameter:30,3_Medium_Wrap:60,4_Adducted_Thumb:15")
JS="op.matcher.joint_struct.enable=true"
armopts() { case $1 in base) echo "";; jreg) echo "$JS";; jall) echo "$JS op.matcher.joint_struct.w_span=10 op.matcher.joint_struct.w_couple=10 op.matcher.joint_struct.root_w=2";; esac; }
gen() {  # hand dexo-hand arm tmpls -> echo exp dirs
  local H=$1 DH=$2 A=$3 TS=$4; local out=""; conda activate dexonomy; cd $X; export DEXO_SEED=401
  for spec in ${TS//,/ }; do t=${spec%%:*}; ep=${spec##*:}; e=w_${A}_${H}_${t%%_*}; Cc="hand=$DH exp_name=$e n_worker=8"
    [ -d output/${e}_$DH/grasp_data ] || { timeout 7200 dexrun op=init $Cc tmpl_name=$t 'init_gpu=[0]' "op.object.cfg_path=assets/object/DGN_grip/scene_cfg_hW/**/floating/*.npy" op.epoch=$ep op.filter.general.n_final=50 $(armopts $A) > $L/expW_${e}_init.log 2>&1
      timeout 7200 dexrun op=grasp $Cc > $L/expW_${e}_grasp.log 2>&1; }
    grep -q Traceback $L/expW_${e}_init.log && echo "$(date +%H:%M) INIT ERROR $e" >> $L/run_expW.out
    echo "$(date +%H:%M) $e: init $(find output/${e}_$DH/init_data -name '*.npy' | wc -l) grasp $(find output/${e}_$DH/grasp_data -name '*.npy' 2>/dev/null | wc -l)" >> $L/run_expW.out
    out="$out $X/output/${e}_$DH"; done
  cd $R; echo $out; }
for h in "${HANDS[@]}"; do read H DH SH RH TS <<< "$h"
  for arm in base jreg jall; do A=${arm}_${H}; G=$R/grasps/w; [ -f $G/${A}_test.npz ] && continue
    EX=$(gen $H $DH $arm $TS); conda activate dexonomy
    if [ $H = shadow ]; then python tools/convert_dexonomy.py $EX --asset grip --mesh assets/cylinder/grip_r20_h120.obj --use grasp --out $G/${A}_raw0.npz > /dev/null 2>&1
      conda activate rpl_isaaclab; python tools/convert_grasps_official.py $G/${A}_raw0.npz $G/${A}_raw.npz > /dev/null
    else python tools/convert_dexonomy_hand.py --hand $RH $EX --out $G/${A}_raw.npz > /dev/null 2>&1; fi
    conda activate dga; nk=$(python tools/chunk_grasps.py split $G/${A}_raw.npz --size 256); parts=""
    for ((k=0; k<nk; k++)); do python tools/refine_official.py $G/${A}_raw_k$k.npz $G/${A}_k$k.npz --hand $RH >> $L/expW_ref_$A.log 2>&1; parts="$parts $G/${A}_k$k.npz"; done
    python tools/chunk_grasps.py cat $G/${A}_offref.npz $parts > /dev/null || { log "refine failed $A"; exit 1; }; rm -f $parts $G/${A}_raw_k*.npz
    if [ $H = mano ]; then cp $G/${A}_offref.npz $G/${A}_held.npz
    else nk=$(python tools/chunk_grasps.py split $G/${A}_offref.npz --size 200)
      for ((k=0; k<nk; k++)); do f=$R/res_w/screen_${A}_c$k.npz; [ -f $f ] || sim --hand $SH --grasps $G/${A}_offref_k$k.npz --delta 0.0 --sign 1 --out $f; done
      conda activate dga; rm -f $G/${A}_offref_k*.npz; python tools/held_from_screen.py $G/${A}_offref.npz $R/res_w/screen_${A} 200 $G/${A}_held.npz >> $L/run_expW.out; fi
    python - $G/${A}_held.npz $G/${A}_test.npz <<'PY'
import sys, numpy as np
d = dict(np.load(sys.argv[1], allow_pickle=True)); N = len(d["qpos"]); idx = np.sort(np.random.default_rng(0).choice(N, min(600, N), replace=False))
np.savez(sys.argv[2], **{k: (v[idx] if np.ndim(v) and len(v) == N and k != "joint_names" else v) for k, v in d.items()}, test_idx=idx)
PY
    log "$A: generated $(python -c "import numpy as np; print(len(np.load('$G/${A}_offref.npz')['qpos']))"), held $(python -c "import numpy as np; print(len(np.load('$G/${A}_held.npz')['qpos']))"), tested $(python -c "import numpy as np; print(len(np.load('$G/${A}_test.npz')['qpos']))")"; done; done
log "generation done"
for h in "${HANDS[@]}"; do read H DH SH RH TS <<< "$h"; for arm in base jreg jall; do A=${arm}_${H}
  for sg in 1 -1; do t=$([ $sg = 1 ] && echo pos || echo neg); csim $R/grasps/w/${A}_test.npz $R/res_w/${A}_C_unisq_torque_$t.npz 300 --hand $SH $C $TQ --sign $sg; done; log "T $A"; done; done
log "torque done"
for h in "${HANDS[@]}"; do read H DH SH RH TS <<< "$h"; for arm in base jreg jall; do A=${arm}_${H}; SQ="--delta 0.0"; [ $H = mano ] && SQ="--delta 0.05 --k_scale 0.05"
  for d in "px:1 0 0" "nx:-1 0 0" "py:0 1 0" "ny:0 -1 0" "pz:0 0 1" "nz:0 0 -1"; do
    csim $R/grasps/w/${A}_test.npz $R/res_w/${A}_C_force_${d%%:*}.npz 300 --hand $SH --solver_iters 128 --copies 1 --force_dir ${d#*:} --tau_max 40 --t_ramp 4 $SQ; done; log "P $A"; done; done
log "expW done"
