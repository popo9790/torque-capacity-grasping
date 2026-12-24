#!/bin/bash
# Experiment P3 (pre-registered 2026-12-11 ~14:45): LEAP's squeeze produces ~17 N total contact force at torque onset vs ~250 N
# on Shadow, and raising the torque limits changed nothing -> the joints do not reach their limits. Hypothesis: the uniform
# squeeze is a uniform ANGLE (+0.05 rad, K 20), and LEAP grasps (generator and evaluator share the geometry, so Dexonomy's ~1 mm
# gap stays) spend most of it closing the gap, so they are barely squeezed; Shadow grasps (converted from another hand model)
# start pressed in. Condition D: delta 0.15 (same K 20, torque limit 0.6 unchanged), same held grasps (base, seeds 151/152),
# plus contact forces. Prediction: much larger grip force and Q; if then the structure effects match Shadow / Allegro, the
# LEAP exception was a protocol artefact (squeeze angle vs squeeze force).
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
while pgrep -f "^/bin/bash scripts/run_expP2.sh" > /dev/null; do sleep 30; done
for a in base_s151 base_s152; do for sg in 1 -1; do t=$([ $sg = 1 ] && echo pos || echo neg)
  csim $G/${a}_held.npz $RES/${a}_pD_unisq_torque_$t.npz --delta 0.15 --k_scale 0.05 --sign $sg --tau_max 3 --t_ramp 6; done
  csim $G/${a}_held.npz $RES/${a}_pD_forces.npz --delta 0.15 --k_scale 0.05 --sign 1 --tau_max 3 --t_ramp 6 --copies 2 --log_forces; log "D done $a"; done
log "expP3 done"
