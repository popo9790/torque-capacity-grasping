#!/bin/bash
# Experiment X: prospective test of the mechanical torque capacity (A8.36, tools/torque_capacity_hf.py) on NEW data.
# Pre-registered 2026-12-15 before running (user approved: "do 1 first, then 2 if it works").
# Data: original Dexonomy (no structure terms, no filter), fresh seed 501, templates / epochs as each hand's original
#   experiment, scene_cfg_hW (stage-B contact metrics logged only). Standard conversion / refinement / static screen at 16
#   iterations (not MANO). At most 900 tested grasps per hand (random, seed 0).
# BLIND selection: the capacity of every tested grasp is computed and the top third written to res_x/select_<hand>.npz
#   BEFORE any torque / push test of that hand.
# Tests: torque +-x and 6-direction pushes at protocol C (pushes no squeeze; MANO with the 0.05 squeeze).
# Hypotheses (per hand, then pooled with hand fixed effects + hand-specific quadratic in S_min):
#   H1  Q ~ z(capacity) + S_min + S_min^2 + template FE: capacity coefficient positive with t > 2 (prediction: Shadow,
#       Allegro, LEAP, MANO yes; Dex3-1 uncertain).
#   H2  selection: top third by capacity vs the other two thirds at equal S_min -- regression (indicator + S_min + S_min^2 +
#       template FE) positive with t > 2 AND 1-to-1 matching (|dS| <= 1 N) positive.
#   H3  raw Q of the top third > that of all tested grasps.
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs; X=$R/third_party/Dexonomy
log() { echo "$(date +%H:%M) $*" >> $L/run_expX.out; }
source ~/miniconda3/etc/profile.d/conda.sh; export MUJOCO_GL=egl
GRIPOBJ="--object usd:$R/assets/usd/grip_r20_h120/grip_r20_h120.usd --object_friction 1.3 1.1"
C="--solver_iters 128 --copies 2"; TQ="--delta 0.05 --k_scale 0.05 --tau_max 6 --t_ramp 12"
sim() { ( cd $B/IsaacLab; conda activate rpl_isaaclab; ./isaaclab.sh -p $R/tools/torque_test.py --gravity_ramp 0.3 --squeeze_dirs v2 $GRIPOBJ "$@" > $L/expX_test.log 2>&1 ) || log "FAIL $*"
        local n=$(grep -c collisionStackSize $L/expX_test.log); [ "$n" -gt 0 ] && log "OVERFLOW ($n) in: $*"
        local c=$(grep -c "Cuda context manager error" $L/expX_test.log); [ "$c" -gt 0 ] && log "CUDA ERROR ($c) in: $*"; }
csim() { local H=$1 OUT=$2 CS=$3; shift 3; [ -f $OUT ] && return; conda activate dga; local nk=$(python $R/tools/chunk_grasps.py split $H --size $CS); local parts=""
  for ((k=0; k<nk; k++)); do [ -f ${OUT%.npz}_k$k.npz ] || sim --grasps ${H%.npz}_k$k.npz "$@" --out ${OUT%.npz}_k$k.npz; parts="$parts ${OUT%.npz}_k$k.npz"; done
  conda activate dga; python $R/tools/chunk_grasps.py merge $OUT $parts > /dev/null; rm -f $parts ${H%.npz}_k*.npz; }
HANDS=("shadow shadow official shadow 2_Small_Diameter:25,3_Medium_Wrap:25" "allegro allegro allegro allegro 1_Large_Diameter:25,6_Prismatic_4_Finger:25,10_Power_Disk:25"
       "leap leap leap leap 1_Large_Diameter:100,4_Adducted_Thumb:25,fingertip_large:25" "dex3 unitree_g1 dex3 dex3 1_Large_Diameter:100,3_Medium_Wrap:100,6_Prismatic_4_Finger:50"
       "mano mano mano mano 1_Large_Diameter:30,3_Medium_Wrap:60,4_Adducted_Thumb:15")
for h in "${HANDS[@]}"; do read H DH SH RH TS <<< "$h"; G=$R/grasps/x; A=gen_$H
  if [ ! -f $G/${A}_test.npz ]; then conda activate dexonomy; cd $X; export DEXO_SEED=501; EX=""
    for spec in ${TS//,/ }; do t=${spec%%:*}; ep=${spec##*:}; e=x_${H}_${t%%_*}; Cc="hand=$DH exp_name=$e n_worker=8"
      [ -d output/${e}_$DH/grasp_data ] || { timeout 7200 dexrun op=init $Cc tmpl_name=$t 'init_gpu=[0]' "op.object.cfg_path=assets/object/DGN_grip/scene_cfg_hW/**/floating/*.npy" op.epoch=$ep op.filter.general.n_final=50 > $L/expX_${e}_init.log 2>&1
        timeout 7200 dexrun op=grasp $Cc > $L/expX_${e}_grasp.log 2>&1; }
      log "$e: init $(find output/${e}_$DH/init_data -name '*.npy' | wc -l) grasp $(find output/${e}_$DH/grasp_data -name '*.npy' 2>/dev/null | wc -l)"; EX="$EX $X/output/${e}_$DH"; done
    cd $R
    if [ $H = shadow ]; then python tools/convert_dexonomy.py $EX --asset grip --mesh assets/cylinder/grip_r20_h120.obj --use grasp --out $G/${A}_raw0.npz > /dev/null 2>&1
      conda activate rpl_isaaclab; python tools/convert_grasps_official.py $G/${A}_raw0.npz $G/${A}_raw.npz > /dev/null
    else python tools/convert_dexonomy_hand.py --hand $RH $EX --out $G/${A}_raw.npz > /dev/null 2>&1; fi
    conda activate dga; nk=$(python tools/chunk_grasps.py split $G/${A}_raw.npz --size 256); parts=""
    for ((k=0; k<nk; k++)); do python tools/refine_official.py $G/${A}_raw_k$k.npz $G/${A}_k$k.npz --hand $RH >> $L/expX_ref_$A.log 2>&1; parts="$parts $G/${A}_k$k.npz"; done
    python tools/chunk_grasps.py cat $G/${A}_offref.npz $parts > /dev/null || { log "refine failed $A"; exit 1; }; rm -f $parts $G/${A}_raw_k*.npz
    if [ $H = mano ]; then cp $G/${A}_offref.npz $G/${A}_held.npz
    else nk=$(python tools/chunk_grasps.py split $G/${A}_offref.npz --size 200)
      for ((k=0; k<nk; k++)); do f=$R/res_x/screen_${A}_c$k.npz; [ -f $f ] || sim --hand $SH --grasps $G/${A}_offref_k$k.npz --delta 0.0 --sign 1 --out $f; done
      conda activate dga; rm -f $G/${A}_offref_k*.npz; python tools/held_from_screen.py $G/${A}_offref.npz $R/res_x/screen_${A} 200 $G/${A}_held.npz >> $L/run_expX.out; fi
    python - $G/${A}_held.npz $G/${A}_test.npz <<'PY'
import sys, numpy as np
d = dict(np.load(sys.argv[1], allow_pickle=True)); N = len(d["qpos"]); idx = np.sort(np.random.default_rng(0).choice(N, min(900, N), replace=False))
np.savez(sys.argv[2], **{k: (v[idx] if np.ndim(v) and len(v) == N and k != "joint_names" else v) for k, v in d.items()}, test_idx=idx)
PY
  fi
  # blind selection: capacity before any torque test
  conda activate dga; [ -f $R/res_x/capHF_${A}.npz ] || python tools/torque_capacity_hf.py $G/${A}_test.npz $R/res_x/capHF_${A}.npz >> $L/run_expX.out 2>&1
  python - $R/res_x/capHF_${A}.npz $R/res_x/select_$H.npz <<'PY'
import sys, numpy as np
c = np.load(sys.argv[1])["cap"]; k = len(c) // 3; top = np.zeros(len(c), bool); top[np.argsort(-c, kind="stable")[:k]] = True
np.savez(sys.argv[2], top=top, cap=c); print(f"selection written: top third {k} of {len(c)}, capacity threshold {np.sort(c)[::-1][k - 1]:.2f} N m")
PY
  log "$A: tested $(python -c "import numpy as np; print(len(np.load('$G/${A}_test.npz')['qpos']))"), selection fixed"
done
log "generation + blind selection done"
for h in "${HANDS[@]}"; do read H DH SH RH TS <<< "$h"; A=gen_$H
  for sg in 1 -1; do t=$([ $sg = 1 ] && echo pos || echo neg); csim $R/grasps/x/${A}_test.npz $R/res_x/${A}_C_unisq_torque_$t.npz 300 --hand $SH $C $TQ --sign $sg; done; log "T $A"; done
log "torque done"
for h in "${HANDS[@]}"; do read H DH SH RH TS <<< "$h"; A=gen_$H; SQ="--delta 0.0"; [ $H = mano ] && SQ="--delta 0.05 --k_scale 0.05"
  for d in "px:1 0 0" "nx:-1 0 0" "py:0 1 0" "ny:0 -1 0" "pz:0 0 1" "nz:0 0 -1"; do
    csim $R/grasps/x/${A}_test.npz $R/res_x/${A}_C_force_${d%%:*}.npz 300 --hand $SH --solver_iters 128 --copies 1 --force_dir ${d#*:} --tau_max 40 --t_ramp 4 $SQ; done; log "P $A"; done
log "expX done"
