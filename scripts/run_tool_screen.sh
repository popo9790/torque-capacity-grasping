#!/bin/bash
# Does a tool's handle hold under the static screen? Same pipeline as the stick blender (scripts/run_blender.sh) up to the
# refinement, then the Exp Z static screen instead of protocol B:
#   0. IsaacLab USD with SDF collider (sim/convert_mesh_sdf.py), SDF cache for the refinement.
#   1. Dexonomy on the handle only (tools/make_dexonomy_drill.py --handle_box), Exp Z templates / epochs, five hands.
#   2. A random <= 500 raw grasps per hand (seed 0) refined twice: base (standard) and r16y (Exp AA objective, 1600 steps,
#      capacity about the tool's y axis = the handle axis for the tools here; moment reference COM, weight MASS).
#   3. Static screen as Exp Z: torque_test.py --delta 0 --sign 1 (no squeeze; gravity ramp 0.3 s, 4 copies), held if the
#      median copy did not fail before the motor (tools/held_from_screen.py). MANO too (Exp Z skipped MANO).
# usage: NAME=<tool> OBJ=<mesh, tool frame> MASS=<kg> COM="x y z" HBOX="xlo ylo zlo xhi yhi zhi" [SEED=802] [FRIC="1.3 1.1"]
#        GPU=<card> [RUN_GPU=<sandbox launcher>] [HANDS="..."] [ARMS="base r16y"] scripts/run_tool_screen.sh
#   outputs grasps/tool_<NAME>/ (raw, src, <arm>_<hand>_test.npz, <arm>_<hand>_held.npz), res_tool_<NAME>/screen_*.
R=${R:-$(cd "$(dirname "$0")/.." && pwd)}; L=${L:-$R/../logs}; X=$R/third_party/Dexonomy
: ${NAME:?} ${OBJ:?} ${MASS:?} ${COM:?} ${HBOX:?}; SEED=${SEED:-802}; ARMS=${ARMS:-"base r16y"}
G=$R/grasps/tool_$NAME; RS=$R/res_tool_$NAME; mkdir -p $L $G $RS; OUT=$L/run_tool_$NAME.out
USDP=$R/assets/usd/$NAME/$NAME.usd; OBJ_ARGS="--object usd:$USDP --mass $MASS ${FRIC:+--object_friction $FRIC}"
HANDS=${HANDS:-"shadow allegro leap dex3 mano"}
log() { echo "$(date '+%m-%d %H:%M') $*" >> $OUT; }
source ${CONDA_SH:-~/miniconda3/etc/profile.d/conda.sh}; export MUJOCO_GL=egl
cuda() { if [ -n "$GPU" ]; then CUDA_VISIBLE_DEVICES=$GPU "$@"; else "$@"; fi; }
sim() { local LG=$L/tool_${NAME}_g${GPU:-0}.log
  if [ -n "$RUN_GPU" ]; then REPO=$R GPU=$GPU $RUN_GPU $LG tools/torque_test.py --gravity_ramp 0.3 --squeeze_dirs v2 --torque_axis y $OBJ_ARGS "$@"
    grep -q "^\[run_gpu\] exit 0" $LG || log "FAIL $*"
  else ( cd ${ISAACLAB:-$R/../IsaacLab}; conda activate rpl_isaaclab; ./isaaclab.sh -p $R/tools/torque_test.py --gravity_ramp 0.3 --squeeze_dirs v2 --torque_axis y $OBJ_ARGS "$@" > $LG 2>&1 ) || log "FAIL $*"; fi
  local n=$(grep -c collisionStackSize $LG); [ "$n" -gt 0 ] && log "OVERFLOW ($n) in: $*"; true; }
declare -A DH=([shadow]=shadow [allegro]=allegro [leap]=leap [dex3]=unitree_g1 [mano]=mano)
declare -A SH=([shadow]=official [allegro]=allegro [leap]=leap [dex3]=dex3 [mano]=mano)
declare -A W=([shadow]=100 [allegro]=100 [leap]=100 [dex3]=100 [mano]=30)
declare -A TS=([shadow]="2_Small_Diameter:25,3_Medium_Wrap:25" [allegro]="1_Large_Diameter:25,6_Prismatic_4_Finger:25,10_Power_Disk:25"
               [leap]="1_Large_Diameter:100,4_Adducted_Thumb:25,fingertip_large:25" [dex3]="1_Large_Diameter:100,3_Medium_Wrap:100,6_Prismatic_4_Finger:50"
               [mano]="1_Large_Diameter:30,3_Medium_Wrap:60,4_Adducted_Thumb:15")
cd $R
# 0. USD, SDF cache, Dexonomy object (handle only)
if [ ! -f $USDP ]; then
  if [ -n "$RUN_GPU" ]; then REPO=$R GPU=$GPU $RUN_GPU $L/tool_${NAME}_usd.log sim/convert_mesh_sdf.py --mesh $OBJ --out assets/usd/$NAME
  else ( cd ${ISAACLAB:-$R/../IsaacLab}; conda activate rpl_isaaclab; ./isaaclab.sh -p $R/sim/convert_mesh_sdf.py --mesh $OBJ --out assets/usd/$NAME > $L/tool_${NAME}_usd.log 2>&1 ); fi
  [ -f $USDP ] || { log "USD conversion failed"; exit 1; }; log "USD $USDP"; fi
conda activate dga; cuda python -c "import sys; sys.path.insert(0, 'tools'); from sdf_grid import load_sdf; load_sdf('$R/$OBJ')" && log "SDF cache ok" || { log "SDF failed"; exit 1; }
if [ ! -d $X/assets/object/DGN_$NAME/scene_cfg_handle ]; then conda activate dexonomy
  python tools/make_dexonomy_drill.py --mesh $OBJ --name $NAME --handle_box $HBOX >> $L/tool_${NAME}_dgn.log 2>&1 || { log "Dexonomy object failed"; exit 1; }; log "DGN_$NAME"; fi
# 1. Dexonomy, hands in parallel (6 workers each)
gen() { local H=$1; [ -f $G/raw_$H.npz ] && return; conda activate dexonomy; cd $X; export DEXO_SEED=$SEED; local EX="" spec t ep e Cc
  for spec in ${TS[$H]//,/ }; do t=${spec%%:*}; ep=${spec##*:}; e=${NAME}_${H}_${t%%_*}; Cc="hand=${DH[$H]} exp_name=$e n_worker=6"
    [ -d output/${e}_${DH[$H]}/grasp_data ] || { cuda timeout 7200 dexrun op=init $Cc tmpl_name=$t 'init_gpu=[0]' "op.object.cfg_path=assets/object/DGN_$NAME/scene_cfg_handle/**/floating/*.npy" \
        op.epoch=$ep op.filter.general.n_final=50 > $L/tool_${e}_init.log 2>&1; cuda timeout 7200 dexrun op=grasp $Cc > $L/tool_${e}_grasp.log 2>&1; }
    log "$e: init $(find output/${e}_${DH[$H]}/init_data -name '*.npy' 2>/dev/null | wc -l) grasp $(find output/${e}_${DH[$H]}/grasp_data -name '*.npy' 2>/dev/null | wc -l)"
    EX="$EX $X/output/${e}_${DH[$H]}"; done
  cd $R
  if [ $H = shadow ]; then python tools/convert_dexonomy.py $EX --asset $NAME --mesh $OBJ --use grasp --out $G/raw0_$H.npz > $L/tool_${NAME}_convert_$H.log 2>&1
    conda activate rpl_isaaclab; cuda python tools/convert_grasps_official.py $G/raw0_$H.npz $G/raw_$H.npz >> $L/tool_${NAME}_convert_$H.log 2>&1
  else python tools/convert_dexonomy_hand.py --hand $H $EX --asset $NAME --mesh $OBJ --out $G/raw_$H.npz > $L/tool_${NAME}_convert_$H.log 2>&1; fi
  [ -f $G/raw_$H.npz ] && log "raw $H: $(conda activate dga; python -c "import numpy as np; print(len(np.load('$G/raw_$H.npz')['qpos']))") grasps" || log "convert failed $H"; }
for h in $HANDS; do gen $h & done; wait
# 2. random <= 500 raw grasps per hand, refined per arm
conda activate dga
for H in $HANDS; do [ -f $G/raw_$H.npz ] || continue; [ -f $G/src_$H.npz ] || python - $G/raw_$H.npz $G/src_$H.npz <<'PY'
import sys, numpy as np
d = dict(np.load(sys.argv[1], allow_pickle=True)); N = len(d["qpos"]); idx = np.sort(np.random.default_rng(0).choice(N, min(500, N), replace=False))
np.savez(sys.argv[2], **{k: (v[idx] if np.ndim(v) and len(v) == N and k != "joint_names" else v) for k, v in d.items()}, ab_src_raw_idx=idx)
PY
done
refine() { local H=$1 arm A OPT nk k parts; conda activate dga; [ -f $G/src_$H.npz ] || return
  for arm in $ARMS; do A=${arm}_$H; [ -f $G/${A}_test.npz ] && continue
    OPT=""; [ $arm = r16y ] && OPT="--w_cap ${W[$H]} --cap_center $COM --cap_axis 0 1 0 --cap_mass $MASS --pose_reg_scale 3 --cap_dq 0.3 --cap_reach 0.01 --w_recruit 3 --steps 1600"
    cp $G/src_$H.npz $G/src_${A}.npz; nk=$(python tools/chunk_grasps.py split $G/src_${A}.npz --size 256); parts=""
    for ((k=0; k<nk; k++)); do [ -f $G/${A}_k$k.npz ] || OMP_NUM_THREADS=4 cuda python tools/refine_official.py $G/src_${A}_k$k.npz $G/${A}_k$k.npz --hand $H $OPT >> $L/tool_${NAME}_ref_$A.log 2>&1; parts="$parts $G/${A}_k$k.npz"; done
    python tools/chunk_grasps.py cat $G/${A}_test.npz $parts > /dev/null || { log "refine failed $A"; return 1; }; rm -f $parts $G/src_${A}*.npz
    log "refined $A ($(python -c "import numpy as np; print(len(np.load('$G/${A}_test.npz')['qpos']))") grasps)"; done; }
for h in $HANDS; do refine $h & done; wait
log "refinement done -> static screen"
# 3. static screen (Exp Z), chunks of 200
for H in $HANDS; do for arm in $ARMS; do A=${arm}_$H; [ -f $G/${A}_test.npz ] || continue; [ -f $G/${A}_held.npz ] && continue
  conda activate dga; nk=$(python tools/chunk_grasps.py split $G/${A}_test.npz --size 200)
  for ((k=0; k<nk; k++)); do f=$RS/screen_${A}_c$k.npz; [ -f $f ] || sim --hand ${SH[$H]} --grasps $G/${A}_test_k$k.npz --delta 0.0 --sign 1 --out $f; done
  conda activate dga; rm -f $G/${A}_test_k*.npz; python tools/held_from_screen.py $G/${A}_test.npz $RS/screen_${A} 200 $G/${A}_held.npz >> $OUT; done; done
log "tool $NAME done"
