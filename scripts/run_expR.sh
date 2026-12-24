#!/bin/bash
# Experiment R: full-strength squeeze. Pre-registered 2026-12-11 ~15:40, before running.
# Observation: the structure descriptors predict torque capacity when the generator's hand model differs from the evaluated
# one (Shadow Exp C/D, Allegro: refinement leaves the fingers pressed in) and fail when they are the same (Shadow Exp E, LEAP,
# Dex3-1 preliminary: Dexonomy's ~1 mm gap stays). The uniform squeeze is a uniform ANGLE (+0.05 rad, K 20), so with gaps the
# grip force depends on each grasp's gap (LEAP: 17 N vs Shadow 250 N), which may mask the structure.
# Condition R: delta 0.3 rad (K 20 -> 6 N m demanded, capped by each joint's torque limit): every flexion joint squeezes at its
# own torque limit, independent of the gap. Torque test only (static screens and pushes reused), squeeze directions v2.
# Data: Shadow Exp D (8 arms, s81/82), Shadow Exp E (same-hand generator, 8 arms), Allegro K base, LEAP L base, Dex3-1 Q base.
# Hypotheses: under R the pre-registered HF score and the descriptors (prox, prox_rest, opp, span) predict Q with the same signs
# on every data set, including Exp E, LEAP and Dex3-1.
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs
log() { echo "$(date +%H:%M) $*" >> $L/run_expR.out; }
source ~/miniconda3/etc/profile.d/conda.sh
GRIPOBJ="--object usd:$R/assets/usd/grip_r20_h120/grip_r20_h120.usd --object_friction 1.3 1.1"
sim() { ( cd $B/IsaacLab; conda activate rpl_isaaclab; ./isaaclab.sh -p $R/tools/torque_test.py --gravity_ramp 0.3 --squeeze_dirs v2 $GRIPOBJ "$@" > $L/expR_test.log 2>&1 ) || log "FAIL $*"
        local n=$(grep -c collisionStackSize $L/expR_test.log); [ "$n" -gt 0 ] && log "OVERFLOW ($n) in: $*"
        local c=$(grep -c "Cuda context manager error" $L/expR_test.log); [ "$c" -gt 0 ] && log "CUDA ERROR ($c) in: $*"; }
csim() { local H=$1 OUT=$2; shift 2; [ -f $OUT ] && return; conda activate dga; local nk=$(python $R/tools/chunk_grasps.py split $H --size 200); local parts=""
  for ((k=0; k<nk; k++)); do [ -f ${OUT%.npz}_k$k.npz ] || sim --grasps ${H%.npz}_k$k.npz "$@" --out ${OUT%.npz}_k$k.npz; parts="$parts ${OUT%.npz}_k$k.npz"; done
  conda activate dga; python $R/tools/chunk_grasps.py merge $OUT $parts > /dev/null; rm -f $parts ${H%.npz}_k*.npz; }
full() {  # dir sfx hand arms...
  local D=$1 SFX=$2 HAND=$3; shift 3
  for a in "$@"; do for sg in 1 -1; do t=$([ $sg = 1 ] && echo pos || echo neg)
    csim $R/grasps/$D/${a}_held.npz $R/res_$D/${a}_${SFX}R_unisq_torque_$t.npz --hand $HAND --delta 0.3 --k_scale 0.05 --sign $sg --tau_max 3 --t_ramp 6; done; log "R $D $a"; done; }
log "waiting for Exp Q"; while pgrep -f "^/bin/bash scripts/run_expQ.sh" > /dev/null; do sleep 60; done
full lp l leap base_s151 base_s152
full d3 q dex3 base_s191 base_s192
full dtqo e official fc_s81 fc_s82 tqb_s81 tqb_s82 fcst_s81 fcst_s82 tqbst_s81 tqbst_s82
full al k allegro base_s141 base_s142
full dtq d official fc_s81 fc_s82 tqb_s81 tqb_s82 fcst_s81 fcst_s82 tqbst_s81 tqbst_s82
log "expR done"
