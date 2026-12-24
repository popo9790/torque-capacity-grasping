#!/bin/bash
# Re-run the uniform-squeeze torque tests with the corrected squeeze closing directions (v2, rl/common.py: Shadow THJ3,
# Allegro thumb_joint_1 close in -; LEAP th_axl excluded) on the held sets of the experiments behind the candidate claims.
# Static screens and 6-direction pushes use no squeeze and are reused. Outputs res_<dir>/<arm>_<sfx>v2_unisq_torque_{pos,neg}.npz.
# Order: Allegro (Exp K), then Shadow Exp D, I (fc arms), G, then drill Exp H. Waits for Exp L.
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs
log() { echo "$(date +%H:%M) $*" >> $L/run_rerun_v2.out; }
source ~/miniconda3/etc/profile.d/conda.sh
GRIPOBJ="--object usd:$R/assets/usd/grip_r20_h120/grip_r20_h120.usd --object_friction 1.3 1.1"
sim() { ( cd $B/IsaacLab; conda activate rpl_isaaclab; ./isaaclab.sh -p $R/tools/torque_test.py --gravity_ramp 0.3 --squeeze_dirs v2 "$@" > $L/rerun_test.log 2>&1 ) || log "FAIL $*"
        local n=$(grep -c collisionStackSize $L/rerun_test.log); [ "$n" -gt 0 ] && log "OVERFLOW ($n) in: $*"
        local c=$(grep -c "Cuda context manager error" $L/rerun_test.log); [ "$c" -gt 0 ] && log "CUDA ERROR ($c) in: $*"; }
csim() { local H=$1 OUT=$2; shift 2; [ -f $OUT ] && return; conda activate dga; local nk=$(python $R/tools/chunk_grasps.py split $H --size 200); local parts=""
  for ((k=0; k<nk; k++)); do [ -f ${OUT%.npz}_k$k.npz ] || sim --grasps ${H%.npz}_k$k.npz "$@" --out ${OUT%.npz}_k$k.npz; parts="$parts ${OUT%.npz}_k$k.npz"; done
  conda activate dga; python $R/tools/chunk_grasps.py merge $OUT $parts > /dev/null; rm -f $parts ${H%.npz}_k*.npz; }
torque2() {  # dir sfx hand objargs arms...
  local D=$1 SFX=$2 HAND=$3 OBJ=$4; shift 4
  for a in "$@"; do for sg in 1 -1; do t=$([ $sg = 1 ] && echo pos || echo neg)
      csim $R/grasps/$D/${a}_held.npz $R/res_$D/${a}_${SFX}v2_unisq_torque_$t.npz --hand $HAND $OBJ --delta 0.05 --k_scale 0.05 --sign $sg --tau_max 3 --t_ramp 6; done
    log "v2 $D $a"; done; }
log "waiting for Exp L"; while pgrep -f "^/bin/bash scripts/run_expL.sh" > /dev/null; do sleep 60; done
torque2 al k allegro "$GRIPOBJ" base_s141 base_s142 struct_s141 struct_s142
torque2 dtq d official "$GRIPOBJ" fc_s81 fc_s82 tqb_s81 tqb_s82 fcst_s81 fcst_s82 tqbst_s81 tqbst_s82
torque2 dtq i official "$GRIPOBJ" fcbase_s121 fcstruct_s121 fcbase_s122 fcstruct_s122
torque2 dtq g official "$GRIPOBJ" fc_s101 fc_s102 tws_s101 tws_s102
torque2 dtqd h official "" fc_s111 fc_s112 fcst_s111 fcst_s112 tws_s111 tws_s112 dgaorig dgaall
log "rerun v2 done"
