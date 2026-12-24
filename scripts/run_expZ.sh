#!/bin/bash
# Experiment Z: the drill (YCB 035 power drill, Dexonomy scene_cfg_handle = the handle). Exp X (capacity as a selection
# criterion, blind) and Exp Y (capacity in the refinement) together, five hands. Pre-registered 2026-12-16 before running.
# Torque axis = drill mesh x (the chuck axis), both directions; moment reference = the drill's PhysX centre of mass in the
#   mesh frame (-0.0307, 0.0244, 0.0236) (tools/torque_capacity_hf.py --center, refine_official.py --cap_center); gravity
#   along mesh -y (upright drill), 0.895 kg.
# Data: original Dexonomy on the drill handle, fresh seed 701, templates / epochs as each hand's grip experiment. The SAME raw
#   grasps refined twice: base (standard) and cap (standard + capacity term, weights from the grip calibration, not
#   re-tuned: Shadow / Allegro / LEAP / Dex3-1 100, MANO 30). Static screen at 16 iterations on the drill (not MANO), at most
#   500 tested per arm (random, seed 0). Capacity of every tested grasp of both arms computed, and the base arm's top third
#   written to res_z/select_<hand>.npz, BEFORE any torque test. Torque +-x and pushes at protocol C (drill, default friction
#   as Exp H; pushes no squeeze, MANO with the 0.05 squeeze).
# Hypotheses (per hand; pooled with hand fixed effects + hand-specific quadratic in S_min):
#   H1 base arm: Q ~ z(capacity) + S_min + S_min^2 + template FE: capacity t > 2.
#   H2 base arm: top third vs the rest at equal S_min: regression t > 2 AND matching positive.
#   H3 cap vs base at equal S_min: regression t > 2 AND matching positive.
#   Prediction (grip results): Shadow, Allegro, LEAP, MANO yes; Dex3-1 uncertain.
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs; X=$R/third_party/Dexonomy
log() { echo "$(date +%H:%M) $*" >> $L/run_expZ.out; }
source ~/miniconda3/etc/profile.d/conda.sh; export MUJOCO_GL=egl
GRIPOBJ=""    # the drill: torque_test.py's default object
C="--solver_iters 128 --copies 2"; TQ="--delta 0.05 --k_scale 0.05 --tau_max 6 --t_ramp 12"
sim() { ( cd $B/IsaacLab; conda activate rpl_isaaclab; ./isaaclab.sh -p $R/tools/torque_test.py --gravity_ramp 0.3 --squeeze_dirs v2 $GRIPOBJ "$@" > $L/expZ_test.log 2>&1 ) || log "FAIL $*"
        local n=$(grep -c collisionStackSize $L/expZ_test.log); [ "$n" -gt 0 ] && log "OVERFLOW ($n) in: $*"
        local c=$(grep -c "Cuda context manager error" $L/expZ_test.log); [ "$c" -gt 0 ] && log "CUDA ERROR ($c) in: $*"; }
csim() { local H=$1 OUT=$2 CS=$3; shift 3; [ -f $OUT ] && return; conda activate dga; local nk=$(python $R/tools/chunk_grasps.py split $H --size $CS); local parts=""
  for ((k=0; k<nk; k++)); do [ -f ${OUT%.npz}_k$k.npz ] || sim --grasps ${H%.npz}_k$k.npz "$@" --out ${OUT%.npz}_k$k.npz; parts="$parts ${OUT%.npz}_k$k.npz"; done
  conda activate dga; python $R/tools/chunk_grasps.py merge $OUT $parts > /dev/null; rm -f $parts ${H%.npz}_k*.npz; }
HANDS=("shadow shadow official shadow 100 2_Small_Diameter:25,3_Medium_Wrap:25" "allegro allegro allegro allegro 100 1_Large_Diameter:25,6_Prismatic_4_Finger:25,10_Power_Disk:25"
       "leap leap leap leap 100 1_Large_Diameter:100,4_Adducted_Thumb:25,fingertip_large:25" "dex3 unitree_g1 dex3 dex3 100 1_Large_Diameter:100,3_Medium_Wrap:100,6_Prismatic_4_Finger:50"
       "mano mano mano mano 30 1_Large_Diameter:30,3_Medium_Wrap:60,4_Adducted_Thumb:15")
for h in "${HANDS[@]}"; do read H DH SH RH W TS <<< "$h"; G=$R/grasps/z
  if [ ! -f $G/raw_$H.npz ]; then conda activate dexonomy; cd $X; export DEXO_SEED=701; EX=""
    for spec in ${TS//,/ }; do t=${spec%%:*}; ep=${spec##*:}; e=z_${H}_${t%%_*}; Cc="hand=$DH exp_name=$e n_worker=8"
      [ -d output/${e}_$DH/grasp_data ] || { timeout 7200 dexrun op=init $Cc tmpl_name=$t 'init_gpu=[0]' "op.object.cfg_path=assets/object/DGN_drill/scene_cfg_handle/**/floating/*.npy" op.epoch=$ep op.filter.general.n_final=50 > $L/expZ_${e}_init.log 2>&1
        timeout 7200 dexrun op=grasp $Cc > $L/expZ_${e}_grasp.log 2>&1; }
      log "$e: init $(find output/${e}_$DH/init_data -name '*.npy' | wc -l) grasp $(find output/${e}_$DH/grasp_data -name '*.npy' 2>/dev/null | wc -l)"; EX="$EX $X/output/${e}_$DH"; done
    cd $R
    if [ $H = shadow ]; then python tools/convert_dexonomy.py $EX --asset drill --use grasp --out $G/raw0_$H.npz > /dev/null 2>&1
      conda activate rpl_isaaclab; python tools/convert_grasps_official.py $G/raw0_$H.npz $G/raw_$H.npz > /dev/null
    else python tools/convert_dexonomy_hand.py --hand $RH $EX --asset drill --mesh assets/ycb/035_power_drill/google_16k/textured.obj --out $G/raw_$H.npz > /dev/null 2>&1; fi
  fi
  cd $R; conda activate dga
  for arm in base cap; do A=${arm}_$H; [ -f $G/${A}_test.npz ] && continue
    OPT=""; [ $arm = cap ] && OPT="--w_cap $W --cap_center -0.0307 0.0244 0.0236"
    if [ ! -f $G/${A}_offref.npz ]; then nk=$(python tools/chunk_grasps.py split $G/raw_$H.npz --size 256); parts=""
      for ((k=0; k<nk; k++)); do python tools/refine_official.py $G/raw_${H}_k$k.npz $G/${A}_k$k.npz --hand $RH $OPT >> $L/expZ_ref_$A.log 2>&1; parts="$parts $G/${A}_k$k.npz"; done
      python tools/chunk_grasps.py cat $G/${A}_offref.npz $parts > /dev/null || { log "refine failed $A"; exit 1; }; rm -f $parts $G/raw_${H}_k*.npz; fi
    if [ $H = mano ]; then cp $G/${A}_offref.npz $G/${A}_held.npz
    else nk=$(python tools/chunk_grasps.py split $G/${A}_offref.npz --size 200)
      for ((k=0; k<nk; k++)); do f=$R/res_z/screen_${A}_c$k.npz; [ -f $f ] || sim --hand $SH --grasps $G/${A}_offref_k$k.npz --delta 0.0 --sign 1 --out $f; done
      conda activate dga; rm -f $G/${A}_offref_k*.npz; python tools/held_from_screen.py $G/${A}_offref.npz $R/res_z/screen_${A} 200 $G/${A}_held.npz >> $L/run_expZ.out; fi
    python - $G/${A}_held.npz $G/${A}_test.npz <<'PY'
import sys, numpy as np
d = dict(np.load(sys.argv[1], allow_pickle=True)); N = len(d["qpos"]); idx = np.sort(np.random.default_rng(0).choice(N, min(500, N), replace=False))
np.savez(sys.argv[2], **{k: (v[idx] if np.ndim(v) and len(v) == N and k != "joint_names" else v) for k, v in d.items()}, test_idx=idx)
PY
    python tools/torque_capacity_hf.py $G/${A}_test.npz $R/res_z/capHF_${A}.npz --center -0.0307 0.0244 0.0236 >> $L/run_expZ.out 2>&1
    if [ $arm = base ]; then python - $R/res_z/capHF_${A}.npz $R/res_z/select_$H.npz <<'PY'
import sys, numpy as np
c = np.load(sys.argv[1])["cap"]; k = len(c) // 3; top = np.zeros(len(c), bool); top[np.argsort(-c, kind="stable")[:k]] = True
np.savez(sys.argv[2], top=top, cap=c)
PY
    fi
    log "$A: generated $(python -c "import numpy as np; print(len(np.load('$G/${A}_offref.npz')['qpos']))"), held $(python -c "import numpy as np; print(len(np.load('$G/${A}_held.npz')['qpos']))"), tested $(python -c "import numpy as np; print(len(np.load('$G/${A}_test.npz')['qpos']))")"; done; done
log "generation + refinement done"
for h in "${HANDS[@]}"; do read H DH SH RH W TS <<< "$h"; for arm in base cap; do A=${arm}_$H
  for sg in 1 -1; do t=$([ $sg = 1 ] && echo pos || echo neg); csim $R/grasps/z/${A}_test.npz $R/res_z/${A}_C_unisq_torque_$t.npz 300 --hand $SH $C $TQ --sign $sg; done; log "T $A"; done; done
log "torque done"
for h in "${HANDS[@]}"; do read H DH SH RH W TS <<< "$h"; for arm in base cap; do A=${arm}_$H; SQ="--delta 0.0"; [ $H = mano ] && SQ="--delta 0.05 --k_scale 0.05"
  for d in "px:1 0 0" "nx:-1 0 0" "py:0 1 0" "ny:0 -1 0" "pz:0 0 1" "nz:0 0 -1"; do
    csim $R/grasps/z/${A}_test.npz $R/res_z/${A}_C_force_${d%%:*}.npz 300 --hand $SH --solver_iters 128 --copies 1 --force_dir ${d#*:} --tau_max 40 --t_ramp 4 $SQ; done; log "P $A"; done; done
log "expZ done"
