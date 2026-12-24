#!/bin/bash
# Experiment P2 (pre-registered 2026-12-11 14:36, after P refuted the thumb-strength hypothesis: neither a stronger thumb nor
# stronger joints changed LEAP's Q, and LEAP's failures are mostly translations >= 2 cm, not >= 10 deg rotations).
# Hypothesis: LEAP's fingers are laterally compliant -- its ab/adduction joints (if/mf/rf_rot) sit MID-chain (after mcp) and,
# like the thumb's cmc / axl, are outside the squeeze, held only by the compliant PD (K 20) -- so the tilting tool pushes the
# fingers sideways. Condition C: those joints at stiffness 400 (others unchanged), same held grasps (base, seeds 151/152).
# Prediction: Q rises and translation failures drop; if structure then matters as on Shadow / Allegro, the opposition /
# proximal-contact effects turn positive / negative respectively.
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs; G=$R/grasps/lp; RES=$R/res_lp
log() { echo "$(date +%H:%M) $*" >> $L/run_expP.out; }
source ~/miniconda3/etc/profile.d/conda.sh
GRIPOBJ="--object usd:$R/assets/usd/grip_r20_h120/grip_r20_h120.usd --object_friction 1.3 1.1"
sim() { ( cd $B/IsaacLab; conda activate rpl_isaaclab; ./isaaclab.sh -p $R/tools/torque_test.py --hand leap --gravity_ramp 0.3 --squeeze_dirs v2 $GRIPOBJ "$@" > $L/expP_test.log 2>&1 ) || log "FAIL $*"
        local n=$(grep -c collisionStackSize $L/expP_test.log); [ "$n" -gt 0 ] && log "OVERFLOW ($n) in: $*"
        local c=$(grep -c "Cuda context manager error" $L/expP_test.log); [ "$c" -gt 0 ] && log "CUDA ERROR ($c) in: $*"; }
csim() { local H=$1 OUT=$2; shift 2; [ -f $OUT ] && return; conda activate dga; local nk=$(python $R/tools/chunk_grasps.py split $H --size 200); local parts=""
  for ((k=0; k<nk; k++)); do [ -f ${OUT%.npz}_k$k.npz ] || sim --grasps ${H%.npz}_k$k.npz "$@" --out ${OUT%.npz}_k$k.npz; parts="$parts ${OUT%.npz}_k$k.npz"; done
  conda activate dga; python $R/tools/chunk_grasps.py merge $OUT $parts > /dev/null; rm -f $parts ${H%.npz}_k*.npz; }
for a in base_s151 base_s152; do for sg in 1 -1; do t=$([ $sg = 1 ] && echo pos || echo neg)
  csim $G/${a}_held.npz $RES/${a}_pC_unisq_torque_$t.npz --nonflex_stiffness 400 --delta 0.05 --k_scale 0.05 --sign $sg --tau_max 3 --t_ramp 6; done; log "C done $a"; done
log "expP2 done"
