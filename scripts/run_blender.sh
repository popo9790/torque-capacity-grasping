#!/bin/bash
# Stick blender (feat/tool-config: assets/tools/stick_blender, configs/tools/stick_blender.yaml): a body of revolution about
# mesh y; the motor reaction torque is about y (the shaft = handle axis). Same pipeline as Exp Z / AB, protocol B about y.
#   0. IsaacLab USD with SDF collider (sim/convert_mesh_sdf.py), SDF cache for the refinement.
#   1. Dexonomy on the handle only (DGN_blender, scene_cfg_handle: faces with mesh y in [0, 0.19]; tools/make_dexonomy_drill.py
#      --mesh assets/tools/stick_blender/stick_blender.obj --name blender --handle_box -1 0 -1 1 0.19 1), fresh seed 801,
#      templates / epochs as Exp Z; five hands.
#   2. The SAME raw grasps (the test rows) refined twice: base (standard) and r16y (Exp AA objective, 1600 steps, capacity about y:
#      --cap_axis 0 1 0, weight 0.86 kg, moment reference = centre of mass (0, 0.0235, 0) of the uniform-density mesh).
#   3. No static screen (as Exp AB): the same random <= 500 raw grasps for both arms (paired), drops count as Q = 0.
#   4. Protocol B about y (scripts/run_sqb_axis.sh: torque 0 -> 10 N m over 20 s, both directions; six pushes 100 N).
# usage: GPU=<card> [RUN_GPU=<sandbox launcher>] [HANDS="..."] scripts/run_blender.sh   (outputs grasps/bl/, res_bl/, res_sqb_y_bl/)
R=${R:-$(cd "$(dirname "$0")/.." && pwd)}; L=${L:-$R/../logs}; X=$R/third_party/Dexonomy; G=$R/grasps/bl; RS=$R/res_bl
mkdir -p $L $G $RS; OUT=$L/run_blender.out
OBJ=assets/tools/stick_blender/stick_blender.obj; USDP=$R/assets/usd/stick_blender/stick_blender.usd; MASS=0.86; BLC="0 0.0235 0"   # not CC: conda activate (dga) sets CC to the C compiler
OBJ_ARGS="--object usd:$USDP --mass $MASS"; SEED=801
HANDS=${HANDS:-"shadow allegro leap dex3 mano"}
log() { echo "$(date '+%m-%d %H:%M') $*" >> $OUT; }
source ${CONDA_SH:-~/miniconda3/etc/profile.d/conda.sh}; export MUJOCO_GL=egl
sim() { local LG=$L/bl_test_g${GPU:-0}.log
  if [ -n "$RUN_GPU" ]; then REPO=$R GPU=$GPU $RUN_GPU $LG tools/torque_test.py --gravity_ramp 0.3 --squeeze_dirs v2 --torque_axis y $OBJ_ARGS "$@"
    grep -q "^\[run_gpu\] exit 0" $LG || log "FAIL $*"
  else ( cd ${ISAACLAB:-$R/../IsaacLab}; conda activate rpl_isaaclab; ./isaaclab.sh -p $R/tools/torque_test.py --gravity_ramp 0.3 --squeeze_dirs v2 --torque_axis y $OBJ_ARGS "$@" > $LG 2>&1 ) || log "FAIL $*"; fi
  local n=$(grep -c collisionStackSize $LG); [ "$n" -gt 0 ] && log "OVERFLOW ($n) in: $*"; true; }
cuda() { if [ -n "$GPU" ]; then CUDA_VISIBLE_DEVICES=$GPU "$@"; else "$@"; fi; }   # torch / Dexonomy GPU work on this card only
declare -A DH=([shadow]=shadow [allegro]=allegro [leap]=leap [dex3]=unitree_g1 [mano]=mano)
declare -A SH=([shadow]=official [allegro]=allegro [leap]=leap [dex3]=dex3 [mano]=mano)
declare -A W=([shadow]=100 [allegro]=100 [leap]=100 [dex3]=100 [mano]=30)
declare -A TS=([shadow]="2_Small_Diameter:25,3_Medium_Wrap:25" [allegro]="1_Large_Diameter:25,6_Prismatic_4_Finger:25,10_Power_Disk:25"
               [leap]="1_Large_Diameter:100,4_Adducted_Thumb:25,fingertip_large:25" [dex3]="1_Large_Diameter:100,3_Medium_Wrap:100,6_Prismatic_4_Finger:50"
               [mano]="1_Large_Diameter:30,3_Medium_Wrap:60,4_Adducted_Thumb:15")
cd $R
# 0. USD and SDF cache
if [ ! -f $USDP ]; then
  if [ -n "$RUN_GPU" ]; then REPO=$R GPU=$GPU $RUN_GPU $L/bl_usd.log sim/convert_mesh_sdf.py --mesh $OBJ --out assets/usd/stick_blender
  else ( cd ${ISAACLAB:-$R/../IsaacLab}; conda activate rpl_isaaclab; ./isaaclab.sh -p $R/sim/convert_mesh_sdf.py --mesh $OBJ --out assets/usd/stick_blender > $L/bl_usd.log 2>&1 ); fi
  [ -f $USDP ] || { log "USD conversion failed"; exit 1; }; log "USD $USDP"; fi
conda activate dga; cuda python -c "import sys; sys.path.insert(0, 'tools'); from sdf_grid import load_sdf; load_sdf('$R/$OBJ')" && log "SDF cache ok"
# 1. Dexonomy, hands in parallel (6 workers each)
gen() { local H=$1; [ -f $G/raw_$H.npz ] && return; conda activate dexonomy; cd $X; export DEXO_SEED=$SEED; local EX="" spec t ep e Cc
  for spec in ${TS[$H]//,/ }; do t=${spec%%:*}; ep=${spec##*:}; e=bl_${H}_${t%%_*}; Cc="hand=${DH[$H]} exp_name=$e n_worker=6"
    [ -d output/${e}_${DH[$H]}/grasp_data ] || { cuda timeout 7200 dexrun op=init $Cc tmpl_name=$t 'init_gpu=[0]' "op.object.cfg_path=assets/object/DGN_blender/scene_cfg_handle/**/floating/*.npy" \
        op.epoch=$ep op.filter.general.n_final=50 > $L/bl_${e}_init.log 2>&1; cuda timeout 7200 dexrun op=grasp $Cc > $L/bl_${e}_grasp.log 2>&1; }
    log "$e: init $(find output/${e}_${DH[$H]}/init_data -name '*.npy' 2>/dev/null | wc -l) grasp $(find output/${e}_${DH[$H]}/grasp_data -name '*.npy' 2>/dev/null | wc -l)"
    EX="$EX $X/output/${e}_${DH[$H]}"; done
  cd $R
  if [ $H = shadow ]; then python tools/convert_dexonomy.py $EX --asset blender --mesh $OBJ --use grasp --out $G/raw0_$H.npz > $L/bl_convert_$H.log 2>&1
    conda activate rpl_isaaclab; cuda python tools/convert_grasps_official.py $G/raw0_$H.npz $G/raw_$H.npz >> $L/bl_convert_$H.log 2>&1
  else python tools/convert_dexonomy_hand.py --hand $H $EX --asset blender --mesh $OBJ --out $G/raw_$H.npz > $L/bl_convert_$H.log 2>&1; fi
  [ -f $G/raw_$H.npz ] && log "raw $H: $(conda activate dga; python -c "import numpy as np; print(len(np.load('$G/raw_$H.npz')['qpos']))") grasps" || log "convert failed $H"; }
for h in $HANDS; do gen $h & done; wait
# 2. test sets, no static screen (as Exp AB): the same random <= 500 raw grasps (seed 0) for both arms, every one tested, a drop
#    counts as Q = 0. (A static screen at delta 0, i.e. no squeeze, dropped 89-99 % of the Shadow / LEAP / Dex3-1 base grasps: the
#    round, almost untapered handle is held up by friction only; first version kept in grasps/bl/_screened/.)
#    base = standard refinement, r16y = Exp AA objective, 1600 steps, capacity about y; hands in parallel (4 threads each).
conda activate dga
for H in $HANDS; do [ -f $G/src_$H.npz ] || python - $G/raw_$H.npz $G/src_$H.npz <<'PY'
import sys, numpy as np
d = dict(np.load(sys.argv[1], allow_pickle=True)); N = len(d["qpos"]); idx = np.sort(np.random.default_rng(0).choice(N, min(500, N), replace=False))
np.savez(sys.argv[2], **{k: (v[idx] if np.ndim(v) and len(v) == N and k != "joint_names" else v) for k, v in d.items()}, ab_src_raw_idx=idx)
PY
done
refine() { local H=$1 arm A OPT nk k parts; conda activate dga; [ -f $G/src_$H.npz ] || return
  for arm in base r16y; do A=${arm}_$H; [ -f $G/${A}_test.npz ] && continue
    OPT=""; [ $arm = r16y ] && OPT="--w_cap ${W[$H]} --cap_center $BLC --cap_axis 0 1 0 --cap_mass $MASS --pose_reg_scale 3 --cap_dq 0.3 --cap_reach 0.01 --w_recruit 3 --steps 1600"
    cp $G/src_$H.npz $G/src_${A}.npz; nk=$(python tools/chunk_grasps.py split $G/src_${A}.npz --size 256); parts=""
    for ((k=0; k<nk; k++)); do [ -f $G/${A}_k$k.npz ] || OMP_NUM_THREADS=4 cuda python tools/refine_official.py $G/src_${A}_k$k.npz $G/${A}_k$k.npz --hand $H $OPT >> $L/bl_ref_$A.log 2>&1; parts="$parts $G/${A}_k$k.npz"; done
    python tools/chunk_grasps.py cat $G/${A}_test.npz $parts > /dev/null || { log "refine failed $A"; return 1; }; rm -f $parts $G/src_${A}*.npz
    log "refined $A ($(python -c "import numpy as np; print(len(np.load('$G/${A}_test.npz')['qpos']))") grasps)"; done; }
for h in $HANDS; do refine $h & done; wait
for h in $HANDS; do for a in base r16y; do [ -f $G/${a}_${h}_test.npz ] || { log "missing ${a}_$h: stop"; exit 1; }; done; done
# 3. protocol B about y
log "refinement done -> protocol B"
GDIR=$G ARMS="base r16y" HANDS="$HANDS" AXIS=y TAU_MAX=10 T_RAMP=20 TAG=_bl OBJ_ARGS="$OBJ_ARGS" CAP_CENTER="$BLC" CAP_MASS=$MASS bash $R/scripts/run_sqb_axis.sh
log "blender done"
