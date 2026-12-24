#!/bin/bash
# Experiment V: a hand-agnostic torque-resisting structure applied at the GENERATION stage (Dexonomy), on five hands. Is it
# torque-SPECIFIC (shifts the torque-vs-stability frontier up), not just firmer? Pre-registered 2026-12-14 ~00:50 before running
# (user approved). Motivation (A8.30-A8.31 + the converged re-check of Exp D): only the structure rule applied in the generator
# shifted the frontier (Shadow Exp D: Q 1.80 -> 3.25 at S_min 11 -> 13.5; equal S_min matching 1.36x, regression +1.33, t 10.5);
# refinement-level objectives and the torque-in-QP load (tqb) did not; the axial spread cannot be changed by local refinement.
# Filter (third_party/Dexonomy dexonomy/op/gen_grasp.py _structure_hf_filter, on Dexonomy's own contacts, no hand-specific
#   names): chains = subtrees of the palm's children; keep a grasp if the axial spread of its finger-chain contacts along the
#   handle >= span_min AND the share of finger-chain contacts on last links <= leaf_max (spread + root wrap; no opposition).
# Thresholds per hand = the MEDIANS of that hand's own generated grasps in a calibration run (scene_cfg_hfcal: metrics logged,
#   no filtering; seed 98; geometry only, no torque data) -> scene_cfg_hfV_<hand> (tools/make_dexonomy_hf_tasks.py).
# Arms per hand (fresh seed 301; templates / epochs as each hand's original experiment): fc = unfiltered; hfV = filtered with
#   3x the epochs (expected pass rate ~25-50 %). Conversion as before (Shadow: convert_dexonomy + convert_grasps_official;
#   others: convert_dexonomy_hand), standard refinement (no structure objective), static screen at 16 iterations (not MANO),
#   at most 600 tested grasps per arm (random, seed 0), torque +-x and 6-direction pushes at protocol C (pushes: no squeeze;
#   MANO with the 0.05 squeeze).
# Primary (per hand, then pooled over hands with hand fixed effects): hfV vs fc at equal S_min -- regression
#   Q ~ arm + S_min + S_min^2 over tested grasps AND 1-to-1 matching |dS| <= 1 N; "torque-specific" only if both are positive
#   and the regression is significant. Secondary: raw Q of tested grasps, S_min, usable grasps per initialisation.
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs; X=$R/third_party/Dexonomy
log() { echo "$(date +%H:%M) $*" >> $L/run_expV.out; }
source ~/miniconda3/etc/profile.d/conda.sh; export MUJOCO_GL=egl
log "waiting for Exp U2"; while pgrep -f "^/bin/bash scripts/run_expU2.sh" > /dev/null; do sleep 60; done
GRIPOBJ="--object usd:$R/assets/usd/grip_r20_h120/grip_r20_h120.usd --object_friction 1.3 1.1"
C="--solver_iters 128 --copies 2"; TQ="--delta 0.05 --k_scale 0.05 --tau_max 6 --t_ramp 12"
sim() { ( cd $B/IsaacLab; conda activate rpl_isaaclab; ./isaaclab.sh -p $R/tools/torque_test.py --gravity_ramp 0.3 --squeeze_dirs v2 $GRIPOBJ "$@" > $L/expV_test.log 2>&1 ) || log "FAIL $*"
        local n=$(grep -c collisionStackSize $L/expV_test.log); [ "$n" -gt 0 ] && log "OVERFLOW ($n) in: $*"
        local c=$(grep -c "Cuda context manager error" $L/expV_test.log); [ "$c" -gt 0 ] && log "CUDA ERROR ($c) in: $*"; }
csim() { local H=$1 OUT=$2 CS=$3; shift 3; [ -f $OUT ] && return; conda activate dga; local nk=$(python $R/tools/chunk_grasps.py split $H --size $CS); local parts=""
  for ((k=0; k<nk; k++)); do [ -f ${OUT%.npz}_k$k.npz ] || sim --grasps ${H%.npz}_k$k.npz "$@" --out ${OUT%.npz}_k$k.npz; parts="$parts ${OUT%.npz}_k$k.npz"; done
  conda activate dga; python $R/tools/chunk_grasps.py merge $OUT $parts > /dev/null; rm -f $parts ${H%.npz}_k*.npz; }
# name dexonomy-hand sim-hand refine-hand templates:epochs
HANDS=("shadow shadow official shadow 2_Small_Diameter:25,3_Medium_Wrap:25" "allegro allegro allegro allegro 1_Large_Diameter:25,6_Prismatic_4_Finger:25,10_Power_Disk:25"
       "leap leap leap leap 1_Large_Diameter:100,4_Adducted_Thumb:25,fingertip_large:25" "dex3 unitree_g1 dex3 dex3 1_Large_Diameter:100,3_Medium_Wrap:100,6_Prismatic_4_Finger:50"
       "mano mano mano mano 1_Large_Diameter:30,3_Medium_Wrap:60,4_Adducted_Thumb:15")
gen() {  # hand dexo-hand seed cfg-name epoch-mult tmpls exp-prefix -> echo exp dirs
  local H=$1 DH=$2 S=$3 CF=$4 M=$5 TS=$6 P=$7; local out=""; conda activate dexonomy; cd $X; export DEXO_SEED=$S
  for spec in ${TS//,/ }; do t=${spec%%:*}; ep=$(( ${spec##*:} * M )); e=${P}_${t%%_*}; Cc="hand=$DH exp_name=$e n_worker=8"
    [ -d output/${e}_$DH/grasp_data ] || { timeout 7200 dexrun op=init $Cc tmpl_name=$t 'init_gpu=[0]' "op.object.cfg_path=assets/object/DGN_grip/$CF/**/floating/*.npy" op.epoch=$ep op.filter.general.n_final=50 > $L/expV_${e}_init.log 2>&1
      timeout 7200 dexrun op=grasp $Cc > $L/expV_${e}_grasp.log 2>&1; }
    log "$e: init $(find output/${e}_$DH/init_data -name '*.npy' | wc -l) grasp $(find output/${e}_$DH/grasp_data -name '*.npy' 2>/dev/null | wc -l)"; out="$out $X/output/${e}_$DH"; done
  cd $R; echo $out; }
# phase 0: calibration (seed 98, epochs / 4 rounded up, no filtering) -> thresholds
for h in "${HANDS[@]}"; do read H DH SH RH TS <<< "$h"; [ -f $L/expV_thr_$H.txt ] && continue
  TQ4=$(echo $TS | tr ',' '\n' | awk -F: '{printf "%s:%d,", $1, ($2+3)/4}' | sed 's/,$//')
  EX=$(gen $H $DH 98 scene_cfg_hfcal 1 $TQ4 vcal_$H)
  conda activate dexonomy; python - $H $L $EX <<'PY' > $L/expV_thr_$H.txt
import sys, glob, re, numpy as np
H, L = sys.argv[1], sys.argv[2]; sp, lf = [], []
for f in glob.glob(f"{L}/expV_vcal_{H}_*_grasp.log"):
    for m in re.finditer(r"HFMETRIC span ([0-9.]+) leaf ([0-9.]+)", open(f).read()):
        sp.append(float(m.group(1))); lf.append(float(m.group(2)))
sp, lf = np.array(sp), np.array(lf); print(f"{np.median(sp):.5f} {np.median(lf):.3f} n {len(sp)} pass-both {np.mean((sp >= np.median(sp)) & (lf <= np.median(lf))):.2f}")
PY
  python tools/make_dexonomy_hf_tasks.py hand $H $(cut -d' ' -f1 $L/expV_thr_$H.txt) $(cut -d' ' -f2 $L/expV_thr_$H.txt) > /dev/null
  log "thresholds $H: $(cat $L/expV_thr_$H.txt)"; done
# phase 1: generation + conversion + refinement + screen
for h in "${HANDS[@]}"; do read H DH SH RH TS <<< "$h"
  for arm in fc hfV; do A=${arm}_${H}; G=$R/grasps/v; [ -f $G/${A}_test.npz ] && continue
    CF=scene_cfg; M=1; [ $arm = hfV ] && { CF=scene_cfg_hfV_$H; M=3; }
    EX=$(gen $H $DH 301 $CF $M $TS v_${A}); conda activate dexonomy
    if [ $H = shadow ]; then python tools/convert_dexonomy.py $EX --asset grip --mesh assets/cylinder/grip_r20_h120.obj --use grasp --out $G/${A}_raw0.npz > /dev/null 2>&1
      conda activate rpl_isaaclab; python tools/convert_grasps_official.py $G/${A}_raw0.npz $G/${A}_raw.npz > /dev/null
    else python tools/convert_dexonomy_hand.py --hand $RH $EX --out $G/${A}_raw.npz > /dev/null 2>&1; fi
    conda activate dga; nk=$(python tools/chunk_grasps.py split $G/${A}_raw.npz --size 256); parts=""
    for ((k=0; k<nk; k++)); do python tools/refine_official.py $G/${A}_raw_k$k.npz $G/${A}_k$k.npz --hand $RH >> $L/expV_ref_$A.log 2>&1; parts="$parts $G/${A}_k$k.npz"; done
    python tools/chunk_grasps.py cat $G/${A}_offref.npz $parts > /dev/null || { log "refine failed $A"; exit 1; }; rm -f $parts $G/${A}_raw_k*.npz
    if [ $H = mano ]; then cp $G/${A}_offref.npz $G/${A}_held.npz
    else nk=$(python tools/chunk_grasps.py split $G/${A}_offref.npz --size 200)
      for ((k=0; k<nk; k++)); do f=$R/res_v/screen_${A}_c$k.npz; [ -f $f ] || sim --hand $SH --grasps $G/${A}_offref_k$k.npz --delta 0.0 --sign 1 --out $f; done
      conda activate dga; rm -f $G/${A}_offref_k*.npz; python tools/held_from_screen.py $G/${A}_offref.npz $R/res_v/screen_${A} 200 $G/${A}_held.npz >> $L/run_expV.out; fi
    python - $G/${A}_held.npz $G/${A}_test.npz <<'PY'
import sys, numpy as np
d = dict(np.load(sys.argv[1], allow_pickle=True)); N = len(d["qpos"]); idx = np.sort(np.random.default_rng(0).choice(N, min(600, N), replace=False))
np.savez(sys.argv[2], **{k: (v[idx] if np.ndim(v) and len(v) == N and k != "joint_names" else v) for k, v in d.items()}, test_idx=idx)
PY
    log "$A: generated $(python -c "import numpy as np; print(len(np.load('$G/${A}_offref.npz')['qpos']))"), held $(python -c "import numpy as np; print(len(np.load('$G/${A}_held.npz')['qpos']))"), tested $(python -c "import numpy as np; print(len(np.load('$G/${A}_test.npz')['qpos']))")"; done; done
log "generation done"
# phase 2: torque, then pushes
for h in "${HANDS[@]}"; do read H DH SH RH TS <<< "$h"; for arm in fc hfV; do A=${arm}_${H}
  for sg in 1 -1; do t=$([ $sg = 1 ] && echo pos || echo neg); csim $R/grasps/v/${A}_test.npz $R/res_v/${A}_C_unisq_torque_$t.npz 300 --hand $SH $C $TQ --sign $sg; done; log "T $A"; done; done
log "torque done"
for h in "${HANDS[@]}"; do read H DH SH RH TS <<< "$h"; for arm in fc hfV; do A=${arm}_${H}; SQ="--delta 0.0"; [ $H = mano ] && SQ="--delta 0.05 --k_scale 0.05"
  for d in "px:1 0 0" "nx:-1 0 0" "py:0 1 0" "ny:0 -1 0" "pz:0 0 1" "nz:0 0 -1"; do
    csim $R/grasps/v/${A}_test.npz $R/res_v/${A}_C_force_${d%%:*}.npz 300 --hand $SH --solver_iters 128 --copies 1 --force_dir ${d#*:} --tau_max 40 --t_ramp 4 $SQ; done; log "P $A"; done; done
log "expV done"
