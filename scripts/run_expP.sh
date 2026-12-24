#!/bin/bash
# Experiment P: why is LEAP the exception? Hypothesis (pre-registered 2026-12-11 before running): opposition works through
# the thumb acting as an anchor (Exp M), and LEAP's thumb is as weak as its fingers (0.6 N m; Shadow's thumb joints are
# 0.81-2.37 N m, its strongest digit). Same LEAP held grasps as Exp L (base, seeds 151/152), torque test only (v2 squeeze):
#   A: thumb joints 1.5 N m, fingers unchanged (0.6)   B: all joints 1.5 N m (overall strength control)
# Prediction if the hypothesis holds: the opposition effect (opp t value, Q ~ opp + S_min + arm) turns positive under A;
# under B it need not. Also: per-link contact forces under the default and under A (--log_forces, +x).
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
for a in base_s151 base_s152; do
  for sg in 1 -1; do t=$([ $sg = 1 ] && echo pos || echo neg)
    csim $G/${a}_held.npz $RES/${a}_pA_unisq_torque_$t.npz --thumb_effort 1.5 --delta 0.05 --k_scale 0.05 --sign $sg --tau_max 3 --t_ramp 6
    csim $G/${a}_held.npz $RES/${a}_pB_unisq_torque_$t.npz --effort 1.5 --delta 0.05 --k_scale 0.05 --sign $sg --tau_max 3 --t_ramp 6; done
  csim $G/${a}_held.npz $RES/${a}_p0_forces.npz --delta 0.05 --k_scale 0.05 --sign 1 --tau_max 3 --t_ramp 6 --copies 2 --log_forces
  csim $G/${a}_held.npz $RES/${a}_pA_forces.npz --thumb_effort 1.5 --delta 0.05 --k_scale 0.05 --sign 1 --tau_max 3 --t_ramp 6 --copies 2 --log_forces
  log "done $a"; done
log "expP done"
