#!/bin/bash
# Experiment AA: a stronger capacity objective in the refinement, on the drill. Pre-registered 2026-12-17 before running.
# Why (A8.41): the Exp Y / Z capacity term moved the mean capacity only 0.1-0.35 SD on most hands (the blind top third is
#   ~+1.1 SD), and the Q gain matched what that small shift predicts; not gaming. Calibration (scripts/run_capcal2.sh,
#   run_capcal3.sh; Exp W grip grasps, 128 per hand, geometry only, A8.42) chose ONE setting for all hands ("rec"):
#   --w_cap W (as Exp Z) --pose_reg_scale 3 --cap_dq 0.3 --cap_reach 0.01 --w_recruit 3 --steps 800
#   = looser hand-pose / joint regulariser + recruitment of the links (within 10 mm) that a prospective capacity LP loads
#   (the capacity, its gradient and the iterate selection still use only contacts within 1.5 mm) + 800 steps.
#   Calibration shift of the mean capacity vs the standard refinement: Shadow +0.83, Allegro +0.57, LEAP +0.96,
#   Dex3-1 +3.69, MANO +2.69 SD; penetration > 1 mm <= 1 %; hand motion median 6-17 mm.
# Design: the SAME raw drill grasps as Exp Z (grasps/z/raw_<hand>.npz, seed 701), refined a third time with "rec"; static
#   screen at 16 iterations (not MANO), at most 500 tested (random, seed 0), protocol C torque +-x and six pushes, exactly as
#   the Exp Z arms. Capacity of the tested grasps of all three arms (tools/torque_capacity_hf.py, Shadow 1000 points,
#   error 17) written to res_z/capD_<arm>_<hand>.npz BEFORE any torque test of the rec arm.
# Hypotheses (per hand; pooled with hand-specific intercept + quadratic in S_min, as Exp Y / Z):
#   M  manipulation: mean capacity of the tested rec grasps >= base + 0.5 SD (base-arm SD).
#   H4 (primary) rec vs base at equal S_min: regression Q ~ arm + S_min + S_min^2, t > 2 AND 1-to-1 matching (|dS| <= 1 N)
#      positive. Prediction: Shadow, Allegro, LEAP, MANO, Dex3-1 yes (capacity predicts Q on the drill for all five, Exp Z H1).
#   H5 rec vs cap (the Exp Z capacity arm) at equal S_min: same test. Prediction: yes where M holds and H4 holds.
#   Consistency: observed H4 effect vs slope (Exp Z base arm, Q on capacity at equal S_min) x capacity shift.
#   Secondary: held share after the screen (rec vs base), raw Q, S_min.
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs; G=$R/grasps/z
log() { echo "$(date +%H:%M) $*" >> $L/run_expAA.out; }
source ~/miniconda3/etc/profile.d/conda.sh; export MUJOCO_GL=egl
C="--solver_iters 128 --copies 2"; TQ="--delta 0.05 --k_scale 0.05 --tau_max 6 --t_ramp 12"
sim() { ( cd $B/IsaacLab; conda activate rpl_isaaclab; ./isaaclab.sh -p $R/tools/torque_test.py --gravity_ramp 0.3 --squeeze_dirs v2 "$@" > $L/expAA_test.log 2>&1 ) || log "FAIL $*"
        local n=$(grep -c collisionStackSize $L/expAA_test.log); [ "$n" -gt 0 ] && log "OVERFLOW ($n) in: $*"
        local c=$(grep -c "Cuda context manager error" $L/expAA_test.log); [ "$c" -gt 0 ] && log "CUDA ERROR ($c) in: $*"; }
csim() { local H=$1 OUT=$2 CS=$3; shift 3; [ -f $OUT ] && return; conda activate dga; local nk=$(python $R/tools/chunk_grasps.py split $H --size $CS); local parts=""
  for ((k=0; k<nk; k++)); do [ -f ${OUT%.npz}_k$k.npz ] || sim --grasps ${H%.npz}_k$k.npz "$@" --out ${OUT%.npz}_k$k.npz; parts="$parts ${OUT%.npz}_k$k.npz"; done
  conda activate dga; python $R/tools/chunk_grasps.py merge $OUT $parts > /dev/null; rm -f $parts ${H%.npz}_k*.npz; }
HANDS=("shadow official shadow 100" "allegro allegro allegro 100" "leap leap leap 100" "dex3 dex3 dex3 100" "mano mano mano 30")
cd $R
for h in "${HANDS[@]}"; do read H SH RH W <<< "$h"; A=rec_$H; conda activate dga
  if [ ! -f $G/${A}_test.npz ]; then
    if [ ! -f $G/${A}_offref.npz ]; then nk=$(python tools/chunk_grasps.py split $G/raw_$H.npz --size 256); parts=""
      for ((k=0; k<nk; k++)); do [ -f $G/${A}_k$k.npz ] || python tools/refine_official.py $G/raw_${H}_k$k.npz $G/${A}_k$k.npz --hand $RH --w_cap $W \
          --cap_center -0.0307 0.0244 0.0236 --pose_reg_scale 3 --cap_dq 0.3 --cap_reach 0.01 --w_recruit 3 --steps 800 >> $L/expAA_ref_$A.log 2>&1; parts="$parts $G/${A}_k$k.npz"; done
      python tools/chunk_grasps.py cat $G/${A}_offref.npz $parts > /dev/null || { log "refine failed $A"; exit 1; }; rm -f $parts $G/raw_${H}_k*.npz; fi
    if [ $H = mano ]; then cp $G/${A}_offref.npz $G/${A}_held.npz
    else nk=$(python tools/chunk_grasps.py split $G/${A}_offref.npz --size 200)
      for ((k=0; k<nk; k++)); do f=$R/res_z/screen_${A}_c$k.npz; [ -f $f ] || sim --hand $SH --grasps $G/${A}_offref_k$k.npz --delta 0.0 --sign 1 --out $f; done
      conda activate dga; rm -f $G/${A}_offref_k*.npz; python tools/held_from_screen.py $G/${A}_offref.npz $R/res_z/screen_${A} 200 $G/${A}_held.npz >> $L/run_expAA.out; fi
    python - $G/${A}_held.npz $G/${A}_test.npz <<'PY'
import sys, numpy as np
d = dict(np.load(sys.argv[1], allow_pickle=True)); N = len(d["qpos"]); idx = np.sort(np.random.default_rng(0).choice(N, min(500, N), replace=False))
np.savez(sys.argv[2], **{k: (v[idx] if np.ndim(v) and len(v) == N and k != "joint_names" else v) for k, v in d.items()}, test_idx=idx)
PY
  fi
  for a in base cap rec; do [ -f $R/res_z/capD_${a}_$H.npz ] || python tools/torque_capacity_hf.py $G/${a}_${H}_test.npz $R/res_z/capD_${a}_$H.npz --center -0.0307 0.0244 0.0236 2>&1 | grep -v Warn >> $L/run_expAA.out; done
  log "$A: generated $(python -c "import numpy as np; print(len(np.load('$G/${A}_offref.npz')['qpos']))"), held $(python -c "import numpy as np; print(len(np.load('$G/${A}_held.npz')['qpos']))"), tested $(python -c "import numpy as np; print(len(np.load('$G/${A}_test.npz')['qpos']))")"; done
log "refinement + capacity done"
for h in "${HANDS[@]}"; do read H SH RH W <<< "$h"; A=rec_$H
  for sg in 1 -1; do t=$([ $sg = 1 ] && echo pos || echo neg); csim $G/${A}_test.npz $R/res_z/${A}_C_unisq_torque_$t.npz 300 --hand $SH $C $TQ --sign $sg; done; log "T $A"
  SQ="--delta 0.0"; [ $H = mano ] && SQ="--delta 0.05 --k_scale 0.05"
  for d in "px:1 0 0" "nx:-1 0 0" "py:0 1 0" "ny:0 -1 0" "pz:0 0 1" "nz:0 0 -1"; do
    csim $G/${A}_test.npz $R/res_z/${A}_C_force_${d%%:*}.npz 300 --hand $SH --solver_iters 128 --copies 1 --force_dir ${d#*:} --tau_max 40 --t_ramp 4 $SQ; done; log "P $A"; done
log "expAA done"
